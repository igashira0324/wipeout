import io
import pytest
from pathlib import Path
from PIL import Image
from werkzeug.datastructures import FileStorage

# テスト対象の関数をインポート
# Flaskアプリの構成やパス解決のため、パス調整やモックを行うことがあります
import sys
sys.path.append(str(Path(__file__).parent.parent))

from app import allowed_file, is_image_file, validate_uploaded_file, is_animated_gif, apply_background_color
from quality import QUALITY_PRESETS, normalize_quality, defringe, refine_alpha, TemporalAlphaSmoother

def test_allowed_file():
    assert allowed_file("test.mp4") is True
    assert allowed_file("test.png") is True
    assert allowed_file("test.JPG") is True
    assert allowed_file("test.txt") is False
    assert allowed_file("no_extension") is False

def test_is_image_file():
    assert is_image_file("test.png") is True
    assert is_image_file("test.jpg") is True
    assert is_image_file("test.mp4") is False

def test_is_animated_gif(tmp_path):
    # 静止画GIFの作成
    static_gif_path = tmp_path / "static.gif"
    img = Image.new("RGB", (10, 10), color="red")
    img.save(static_gif_path, save_all=True)
    assert is_animated_gif(static_gif_path) is False

    # アニメーションGIFの作成
    animated_gif_path = tmp_path / "animated.gif"
    img1 = Image.new("RGB", (10, 10), color="red")
    img2 = Image.new("RGB", (10, 10), color="blue")
    img1.save(animated_gif_path, save_all=True, append_images=[img2], duration=100, loop=0)
    assert is_animated_gif(animated_gif_path) is True

def test_apply_background_color():
    # アルファチャンネル付きRGBA画像の作成
    img = Image.new("RGBA", (10, 10), color=(255, 0, 0, 128))
    
    # 透過維持
    res_trans = apply_background_color(img, "transparent")
    assert res_trans.mode == "RGBA"
    assert res_trans.getpixel((0, 0))[3] == 128

    # 白背景適用
    res_white = apply_background_color(img, "#ffffff")
    assert res_white.mode == "RGBA"
    # 背景がブレンドされアルファは255（不透明）になる
    assert res_white.getpixel((0, 0))[3] == 255
    # 赤 (255, 0, 0) と 白 (255, 255, 255) が半々でブレンドされる
    # (128/255 アルファなので、ほぼ半々)
    pixel = res_white.getpixel((0, 0))
    assert pixel[0] == 255
    assert pixel[1] > 100
    assert pixel[2] > 100

def test_validate_uploaded_file_valid_image():
    # 正常なPNG画像の作成
    img_data = io.BytesIO()
    img = Image.new("RGB", (10, 10), color="blue")
    img.save(img_data, format="PNG")
    img_data.seek(0)

    file = FileStorage(
        stream=img_data,
        filename="test.png",
        content_type="image/png"
    )
    
    is_valid, msg = validate_uploaded_file(file)
    assert is_valid is True
    assert msg == ""

def test_validate_uploaded_file_invalid_extension():
    file = FileStorage(
        stream=io.BytesIO(b"dummy data"),
        filename="test.txt",
        content_type="text/plain"
    )
    is_valid, msg = validate_uploaded_file(file)
    assert is_valid is False
    assert "未サポートのファイル形式" in msg

def test_validate_uploaded_file_invalid_mime():
    file = FileStorage(
        stream=io.BytesIO(b"dummy data"),
        filename="test.png",
        content_type="text/plain"
    )
    is_valid, msg = validate_uploaded_file(file)
    assert is_valid is False
    assert "無効な画像MIMEタイプ" in msg

def test_normalize_quality():
    assert normalize_quality("standard") == "standard"
    assert normalize_quality("high") == "high"
    assert normalize_quality("ultra") == "ultra"
    # 不正値・未指定は standard へフォールバック
    assert normalize_quality("nonsense") == "standard"
    assert normalize_quality(None) == "standard"

def test_quality_presets_structure():
    for name, preset in QUALITY_PRESETS.items():
        assert 'label' in preset
        assert 'remove_kwargs' in preset
        assert 'refine' in preset
        assert 'defringe' in preset

def test_refine_alpha_removes_speckle_keeps_soft_edges():
    import numpy as np
    # 大きな前景ブロック(ソフトエッジ付き) + 孤立した1pxノイズ
    arr = np.zeros((32, 32, 4), dtype=np.uint8)
    arr[..., :3] = 200
    arr[8:24, 8:24, 3] = 255   # 前景ブロック
    arr[8:24, 24, 3] = 128     # ソフトエッジ列
    arr[2, 2, 3] = 255         # 孤立ノイズ
    out = refine_alpha(Image.fromarray(arr, 'RGBA'))
    out_a = np.asarray(out)[..., 3]
    assert out_a[2, 2] < 64          # ノイズは除去される
    assert out_a[16, 16] == 255      # 前景中心は不透明のまま
    semi = ((out_a > 0) & (out_a < 255)).sum()
    assert semi > 0                  # ソフトエッジ(半透明)は保持される(2値化しない)

def test_defringe_skips_binary_alpha():
    # 半透明ピクセルが無い場合は元画像をそのまま返す
    img = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    out = defringe(img)
    assert out.mode == "RGBA"
    assert out.getpixel((4, 4)) == (255, 0, 0, 255)

def test_defringe_removes_color_bleed():
    # 左半分: 不透明な赤前景 / 右半分: 透明な緑背景
    # 境界列: 背景の緑がにじんだ半透明ピクセル
    w, h = 32, 32
    img = Image.new("RGBA", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if x < w // 2 - 1:
                px[x, y] = (255, 0, 0, 255)      # 前景(赤)
            elif x == w // 2 - 1:
                px[x, y] = (128, 128, 0, 128)    # にじみ境界(赤+緑の混色)
            else:
                px[x, y] = (0, 255, 0, 0)        # 背景(緑)
    out = defringe(img)
    r, g, b, a = out.getpixel((w // 2 - 1, h // 2))
    assert a == 128  # アルファは変更されない
    # 前景色推定により境界色は赤に近づく（緑成分が減る）
    assert r > 128
    assert g < 128

def test_temporal_smoother_stabilizes_static_pixels():
    # 同一フレームでアルファだけが 255→0 とちらつくケース
    frame = Image.new("RGB", (8, 8), (100, 100, 100))
    cut_opaque = Image.new("RGBA", (8, 8), (100, 100, 100, 255))
    cut_flicker = Image.new("RGBA", (8, 8), (100, 100, 100, 0))
    smoother = TemporalAlphaSmoother(strength=0.65)
    out1 = smoother.apply(frame, cut_opaque)
    assert out1.getpixel((4, 4))[3] == 255
    out2 = smoother.apply(frame, cut_flicker)
    # 静止画素では前フレームのアルファが強く保持される
    assert out2.getpixel((4, 4))[3] >= 150

def test_temporal_smoother_respects_motion():
    # 大きく動いた画素は現フレームのアルファに従う（ゴースト防止）
    frame1 = Image.new("RGB", (8, 8), (0, 0, 0))
    frame2 = Image.new("RGB", (8, 8), (255, 255, 255))
    cut1 = Image.new("RGBA", (8, 8), (0, 0, 0, 255))
    cut2 = Image.new("RGBA", (8, 8), (255, 255, 255, 0))
    smoother = TemporalAlphaSmoother()
    smoother.apply(frame1, cut1)
    out2 = smoother.apply(frame2, cut2)
    assert out2.getpixel((4, 4))[3] <= 5

def test_validate_uploaded_file_corrupt_signature():
    # 拡張子はPNG、MIMEも image/png だが中身が壊れている（画像シグネチャ不一致）
    file = FileStorage(
        stream=io.BytesIO(b"not an image file content"),
        filename="test.png",
        content_type="image/png"
    )
    is_valid, msg = validate_uploaded_file(file)
    assert is_valid is False
    assert "破損しているか、無効な画像ファイル" in msg
