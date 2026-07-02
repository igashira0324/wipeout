"""High-quality transparency (background removal) pipeline for Wipeout.

2026年時点の透過処理ベストプラクティスを実装:
- 品質プリセット (standard / high / ultra)
- デフリンジ: pymatting の前景色推定で境界の色にじみ(ハロー)を除去
- アルファマッティング: 髪・毛などの半透明境界を精密化 (ultra)
- 時間的スムージング: 動画フレーム間のアルファちらつきを動き適応で低減
  (MatAnyone 等のメモリベース動画マッティングの知見を軽量に応用)
"""

import numpy as np
from io import BytesIO
from PIL import Image

try:
    from rembg import remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False


# rembg remove() へ渡す引数と後処理フラグのプリセット。
# - standard: 従来同等（マスクをそのまま適用・最速）
# - high:     独自アルファリファイン(ソフトエッジ保持) + 前景色推定による色にじみ除去
#             ※ rembg の post_process_mask はマスクを2値化して半透明境界を潰すため使わない
# - ultra:    トライマップ生成 + アルファマッティング（前景色推定込み）
QUALITY_PRESETS = {
    'standard': {
        'label': '標準',
        'remove_kwargs': {},
        'refine': False,
        'defringe': False,
    },
    'high': {
        'label': '高品質',
        'remove_kwargs': {},
        'refine': True,
        'defringe': True,
    },
    'ultra': {
        'label': '最高品質',
        'remove_kwargs': {
            'alpha_matting': True,
            'alpha_matting_foreground_threshold': 240,
            'alpha_matting_background_threshold': 10,
            'alpha_matting_erode_size': 15,
        },
        'refine': False,
        'defringe': False,  # alpha_matting が内部で前景色推定を行うため不要
    },
}

# WebM (VP9) 出力の品質。固定ビットレートをやめ CRF (固定品質) モードを使用。
WEBM_CRF = {'standard': 28, 'high': 24, 'ultra': 20}


def normalize_quality(quality):
    """Validate quality name from the request; fall back to 'standard'."""
    return quality if quality in QUALITY_PRESETS else 'standard'


def refine_alpha(img_rgba):
    """Clean up the alpha channel without destroying soft edges.

    浮遊ノイズ(スペックル)をモルフォロジーで除去し、境界のジャギーを
    弱いガウシアンで平滑化する。2値化は行わず、髪などの半透明階調を保持する。
    """
    try:
        import cv2
    except ImportError:
        return img_rgba

    arr = np.asarray(img_rgba.convert('RGBA')).copy()
    alpha = arr[..., 3]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.0)
    arr[..., 3] = alpha
    return Image.fromarray(arr, 'RGBA')


def defringe(img_rgba):
    """Replace edge colors with estimated foreground colors (halo removal).

    rembg の標準カットアウトは元画像の RGB を残すため、半透明の境界に
    背景色がにじむ。pymatting の多段前景色推定で純粋な前景色に置換する。
    """
    img_rgba = img_rgba.convert('RGBA')
    arr = np.asarray(img_rgba)
    alpha = arr[..., 3]

    # 半透明ピクセルが無ければ(2値マスク等)推定は不要
    semi = (alpha > 0) & (alpha < 255)
    if not semi.any():
        return img_rgba

    try:
        from pymatting import estimate_foreground_ml
    except ImportError:
        return img_rgba

    rgb = arr[..., :3].astype(np.float64) / 255.0
    a = alpha.astype(np.float64) / 255.0
    try:
        fg = estimate_foreground_ml(rgb, a)
    except Exception as e:
        print(f"[quality] defringe skipped: {e}")
        return img_rgba

    out = arr.copy()
    out[..., :3] = np.clip(fg * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, 'RGBA')


def remove_with_quality(image, session, quality='standard'):
    """Run rembg removal with the given quality preset.

    Args:
        image: PIL.Image または画像バイト列
        session: rembg セッション
        quality: QUALITY_PRESETS のキー

    Returns:
        RGBA の PIL.Image カットアウト
    """
    if not REMBG_AVAILABLE:
        raise RuntimeError("rembg is not installed.")

    if isinstance(image, (bytes, bytearray)):
        image = Image.open(BytesIO(image))

    preset = QUALITY_PRESETS[normalize_quality(quality)]

    try:
        cutout = remove(image, session=session, **preset['remove_kwargs'])
    except Exception as e:
        if preset['remove_kwargs'].get('alpha_matting'):
            # トライマップが縮退するとマッティングが失敗し得るため high 相当へフォールバック
            print(f"[quality] alpha matting failed, falling back to refine+defringe: {e}")
            cutout = remove(image, session=session)
            return defringe(refine_alpha(cutout.convert('RGBA')))
        raise

    cutout = cutout.convert('RGBA')
    if preset['refine']:
        cutout = refine_alpha(cutout)
    if preset['defringe']:
        cutout = defringe(cutout)
    return cutout


class TemporalAlphaSmoother:
    """Motion-adaptive temporal smoothing of alpha across video frames.

    静止している画素ほど前フレームのアルファを強くブレンドしてちらつきを抑え、
    動いている画素は現フレームの値を優先してゴーストを防ぐ。
    動き量は元フレームの RGB 差分から求める(カットアウトの RGB は
    マッティングにより変化するため使わない)。
    """

    def __init__(self, strength=0.65, motion_sigma=12.0):
        self.strength = float(strength)
        self.motion_sigma = float(motion_sigma)
        self.prev_rgb = None
        self.prev_alpha = None

    def apply(self, frame_img, cutout):
        """Blend the cutout's alpha with history. Returns a new RGBA image."""
        rgb = np.asarray(frame_img.convert('RGB'), dtype=np.float32)
        out = np.asarray(cutout.convert('RGBA')).copy()
        alpha = out[..., 3].astype(np.float32)

        if self.prev_rgb is not None and self.prev_rgb.shape == rgb.shape:
            diff = np.abs(rgb - self.prev_rgb).mean(axis=2)
            weight = self.strength * np.exp(-np.square(diff / self.motion_sigma))
            alpha = weight * self.prev_alpha + (1.0 - weight) * alpha

        self.prev_rgb = rgb
        self.prev_alpha = alpha
        out[..., 3] = np.clip(alpha + 0.5, 0, 255).astype(np.uint8)
        return Image.fromarray(out, 'RGBA')
