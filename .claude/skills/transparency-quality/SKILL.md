---
name: transparency-quality
description: Wipeoutの背景透過(透過処理)品質パイプラインの専門知識。モデル選択の指針、品質プリセット(standard/high/ultra)の内部動作、デフリンジ・アルファマッティング・時間的スムージングの調整方法。透過品質の改善・デバッグ・チューニング・新モデル追加を行うときに使用する。
---

# Wipeout 透過処理品質ガイド

## アーキテクチャ

透過品質パイプラインは `quality.py` に集約されている。`app.py` は
`remove_with_quality()` / `TemporalAlphaSmoother` / `WEBM_CRF` を利用するだけで、
品質ロジック自体は持たない。品質改善は原則 `quality.py` 側で行うこと。

- 画像(同期): `/upload` → `remove_with_quality()` → `apply_background_color()`
- 動画(非同期): `/process` → `run_processing_task()` → `remove_background()`
  (フレーム毎に `remove_with_quality()` → `TemporalAlphaSmoother.apply()`)

## 品質プリセット (QUALITY_PRESETS)

| preset | 処理 | 用途 |
| --- | --- | --- |
| standard | rembg 素通し | 最速。プレビュー・低品質許容時 |
| high | refine_alpha + defringe | 既定のおすすめ。ノイズ除去+色にじみ除去 |
| ultra | rembg alpha_matting (trimap) | 髪・毛・半透明物。最も重い |

### 重要な設計判断(変更時は理由を理解してから)

1. **rembg の `post_process_mask` は使わない**。実装が最後にマスクを
   `np.where(mask < 127, 0, 255)` で2値化するため、髪などの半透明階調が
   全て失われる。代わりに `refine_alpha()`(モルフォロジーopen + 弱いGaussian、
   2値化なし)を使う。
2. **defringe は `estimate_foreground_ml`(pymatting) による前景色推定**。
   rembg の標準カットアウトは元画像のRGBを残すため、半透明エッジに背景色が
   にじむ(ハロー)。前景色に置換すると任意の背景への合成品質が上がる。
   半透明ピクセルが1つも無い場合はスキップされる。
3. **ultra は defringe 不要**。rembg の alpha_matting パスが内部で
   `estimate_foreground_ml` を実行済み。二重適用は無駄なだけでなく境界色を
   さらに動かす。
4. **alpha_matting はトライマップ縮退で失敗し得る**(全画素が既知になる等)。
   `remove_with_quality()` は自動で refine+defringe にフォールバックする。

## 時間的スムージング (TemporalAlphaSmoother)

フレーム単位のセグメンテーションは境界がフレーム毎に揺れて「ちらつき」になる
(MatAnyone 等のメモリベース動画マッティングが解決しようとしている問題の軽量版対策)。

- 動き検出は**元フレームのRGB差分**で行う。カットアウトのRGBはマッティングで
  変化するため使ってはいけない。
- `strength=0.65`: 静止画素での前フレーム保持率。上げるとちらつき減・残像増。
- `motion_sigma=12.0`: この輝度差(0-255)を超える動きは「動いている」とみなし
  スムージングを打ち切る。下げると残像が減るがちらつき抑制も弱まる。
- 適用は動画のみ(`total > 1`)。UI の `temporal_smooth` チェックボックスで無効化可。

## モデル選択の指針 (2026年時点)

- `bria-rmbg` (RMBG-1.4): 複雑背景に最も頑健。**非商用ライセンス**注意。
- `birefnet-general`: 汎用の最高精度オープンモデル。VRAM消費大。
- `birefnet-hrsod`: 高解像度入力・髪や細部に強い。
- `birefnet-portrait` / `u2net_human_seg`: 人物特化(前者が高精度、後者が高速)。
- `isnet-anime`: アニメ・イラスト。
- 新モデル追加時: `rembg.sessions.sessions_names` で対応名を確認し、
  `templates/index.html` のモデルカードに追加するだけでよい
  (バックエンドはモデル名をそのまま `new_session()` に渡す)。

## 出力エンコード

- 透過WebM: VP9 + `yuva420p`。固定ビットレートではなく CRF 固定品質モード
  (`-crf {WEBM_CRF[preset]} -b:v 0 -row-mt 1`)。CRF: standard=28 / high=24 / ultra=20。
- 透過GIF: `palettegen=reserve_transparent=1` + `paletteuse=alpha_threshold=128`。

## 検証方法

- ユニットテスト: `venv/Scripts/python.exe -m pytest tests/test_wipeout.py`
- E2E: u2net / u2net_human_seg / birefnet-general / birefnet-portrait は
  `~/.u2net/` にダウンロード済み。他モデルは初回使用時にDLされる(数百MB)。
- 品質評価の観点: ①半透明ピクセル数(`(a>0)&(a<255)`)が保持されているか、
  ②エッジの色にじみ、③動画のちらつき(連続フレームのアルファ差分)。
