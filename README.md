# Wipeout - AI Background Remover & Upscaler

AIを活用して動画・画像の**背景を自動透過**、または最大4倍の**超解像高画質化**を行うオールインワンローカルWebアプリケーションです。  
**BiRefNet** / **u2net** による最高精度の背景除去と **Real-ESRGAN** / **GFPGAN** による高画質化、さらに **左右並列 Before/After プレビュー** を搭載しています。

![Demo](demo.gif)

*実行例: BiRefNetモデルを使用し、複雑な動作をする被写体でも高精度に背景のみを透過処理しています。*

---

## 🌟 主な機能

### 1. 背景透過処理 (Background Removal)
- **高精度モデル選択**: `u2net_human_seg` / `birefnet-general` / `birefnet-portrait` / `bria-rmbg` (BRIA RMBG・非商用) / `birefnet-hrsod` (高解像度・髪特化) / `isnet-anime` (アニメ特化) から用途に合わせて選択可能。
- **品質プリセット** <span style="font-weight:bold;">NEW</span>: 標準（最速）/ 高品質（エッジ整形＋デフリンジ）/ 最高品質（アルファマッティング）の3段階。
- **デフリンジ（色にじみ除去）**: `pymatting` の前景色推定により、半透明エッジに残る背景色のハローを除去。合成先を選ばないクリーンな透過素材を生成。
- **動画ちらつき低減**: 動き適応型の時間的アルファスムージングで、フレーム間の境界の揺れ（フリッカー）を抑制。
- **柔軟な背景指定**: 透明・黒・白・カスタム（クロマキー）色を自由に設定。
- **フル透過出力**: アルファチャンネル付き WebM（VP9 CRF 固定品質モード）および透過 GIF を生成。

### 2. 高画質化 (Super Resolution)
- **AI超解像**: 画像・動画を2〜4倍に美しく拡大する `Real-ESRGAN` 搭載。
- **顔修復機能**: `GFPGAN` と連携し、人物の顔を鮮明に復元。
- **アニメ特化モデル**: アニメ動画・イラストに最適化された専用モデルも選択可能。

### 3. 高度な GIF サポート
- **透過の完全維持**: 透明度を持つ GIF の高画質化に完全対応。
- **リアルタイム進捗**: フレーム単位での進捗表示とキャンセル機能。

### 4. Before/After プレビュー比較
- **画像**: スライダーを左右にドラッグして処理前後を即座に比較。
- **動画**: 左側 Before（元動画）/ 右側 After（処理済み動画）を**同時ループ再生**で同期比較。
  - `timeupdate` イベントによるミリ秒単位の再生同期。

### 5. 🛡️ セキュリティ・堅牢性向上 <span class="badge badge-secure" style="background: rgba(255, 82, 82, 0.25); color: #ff7676; border: 1px solid rgba(255, 82, 82, 0.4); padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: bold;">SECURE</span>
- **インプットバリデーションの二重検証**: アップロードファイルの拡張子検証に加えて、MIMEタイプ検証と Pillow による2KB画像シグネチャ（バイナリ構造）検証を実行し、不正ファイルによるサーバー障害を防止。
- **OSコマンドインジェクション対策**: FFmpeg や OpenCV などの外部プロセス実行時に `shell=False` を明示し、引数を安全な配列で引き渡し。
- **ジョブの同時実行セマフォ制御**: `BoundedSemaphore` による同時ジョブ制限。リソースの過負荷や VRAM 枯渇 (OOM) を防ぎ、上限を超えるジョブはキューイングして順次実行。
- **安全なバインド制限**: Webサーバーをデフォルトで `127.0.0.1` (localhost) にバインドし、意図しない外部ネットワークからのアクセスを防止。

---

## 🛠 技術スタック

| カテゴリ | 技術 / ライブラリ |
| :--- | :--- |
| **Backend** | Python 3.11〜3.13 (推奨: 3.11.9), Flask 3.1.3 |
| **BG Removal** | rembg (BiRefNet, BRIA RMBG, u2net, ISNet), ONNXRuntime-GPU |
| **Quality Pipeline** | pymatting（前景色推定・アルファマッティング）, 動き適応時間的スムージング |
| **Upscale** | Real-ESRGAN (x4plus, x4plus_anime), GFPGAN |
| **Media Engine** | FFmpeg, OpenCV, Pillow |
| **Frontend** | Vanilla JavaScript (ES6+), CSS3 (Glassmorphism) |
| **Acceleration** | NVIDIA CUDA 12.x, cuDNN 9.x |
| **Streaming** | Server-Sent Events (SSE) によるリアルタイム進捗配信 |
| **Environment** | python-dotenv (`.env`), pyproject.toml |

---

## 📊 システムフロー / アーキテクチャ図解

### 処理プロセス（フローチャート）

```mermaid
graph TD
    A[動画 / 画像アップロード] --> B{処理モード選択}
    B -->|背景透過| C[FFmpeg: フレーム分解]
    B -->|超解像| G2[Real-ESRGAN / GFPGAN]
    C --> D{AI背景除去}
    D -->|GPU加速| E["rembg: BiRefNet / u2net"]
    E --> F[FFmpeg: 透過WebM生成]
    F --> G[FFmpeg: 透過GIF生成]
    G --> H[ダウンロード準備完了]
    G2 --> H

    subgraph セキュリティ層
        A -.- S1["MIME + 画像シグネチャ検証"]
        A -.- S2[BoundedSemaphore: 同時実行制限]
    end

    subgraph リアルタイム進捗
        E -.-> P1[SSE: フレーム進捗通知]
        G2 -.-> P2[SSE: 超解像進捗通知]
    end
```

### シーケンス図

```mermaid
sequenceDiagram
    participant User as ユーザー (Browser)
    participant Flask as サーバー (Flask)
    participant AI as AI Engine (rembg / Real-ESRGAN)
    participant FF as FFmpeg

    User->>Flask: 動画 / 画像アップロード & モデル選択
    Flask->>Flask: MIME + シグネチャ検証 / セマフォ取得
    Flask->>User: ジョブID発行

    rect rgb(240, 240, 240)
    Note over Flask, FF: 非同期処理開始
    Flask->>FF: 動画から連番画像を抽出
    loop 全フレーム
        Flask->>AI: 背景除去 / 超解像リクエスト (GPU)
        AI-->>Flask: 処理済み画像ファイル
        Flask->>User: SSE進捗通知 (ETA計算)
    end
    Flask->>FF: 透過WebM / 高画質動画をエンコード
    Flask->>FF: 透過GIFをエンコード
    end

    Flask-->>User: 完了通知 & ダウンロードリンク
    User->>Flask: ファイルダウンロード
```

---

## 🚀 セットアップと実行

Wipeout の実行には、システムに **FFmpeg** がインストールされ、環境変数 `PATH` に追加されている必要があります。

### 📋 推奨 Python バージョン
- **Python 3.11.x 〜 3.13.x (推奨: 3.11.9)**

---

### A.  Windows ユーザー向け (ワンクリック起動)

Windows環境では、ハードウェアの自動検出と依存パッケージの適応的切り替えインストールに対応した専用バッチファイルを利用できます。

1. **バッチファイルの起動**:
   リポジトリルートにある `start_wipeout.bat` をダブルクリックまたはコマンドプロンプト/PowerShellから起動します。
   ```cmd
   start_wipeout.bat
   ```
2. **自動セットアップ**:
   - 初回起動時、`.env` ファイルが自動生成されます。
   - 推奨 Python バージョンが確認されます。
   - `nvidia-smi` の有無を自動判定し、**NVIDIA GPU (CUDA環境)** が検出された場合は GPU 高速化版 (`requirements.txt`) を、検出されない場合は CPU 動作版 (`requirements-cpu.txt`) を適応的にインストールします。
   - `venv` 仮想環境の構築から Flask サーバーの起動、ブラウザの自動展開まで一括で自動実行されます。

---

### B. macOS / Linux / Windows 手動セットアップ

1. **仮想環境の作成と有効化**:
   ```bash
   # 仮想環境作成
   python -m venv venv
   
   # 有効化 (Windows)
   venv\Scripts\activate
   # 有効化 (macOS / Linux)
   source venv/bin/activate
   ```

2. **環境設定ファイルのコピー**:
   ```bash
   cp .env.example .env
   ```
   設定（ポート、同時実行制限、ディレクトリなど）を変更したい場合は `.env` をエディタで編集します。

3. **依存関係のインストール**:
   - **GPU (CUDA 12.1以上搭載) を使用する場合**:
     ```bash
     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
     pip install -r requirements.txt
     ```
   - **CPU のみで使用する場合**:
     ```bash
     pip install -r requirements-cpu.txt
     ```

4. **アプリケーションの起動**:
   ```bash
   python app.py
   ```
   ブラウザで [http://127.0.0.1:5000](http://127.0.0.1:5000) にアクセスします。

---

## 📝 更新履歴

### v3.2 (2026-07-03) <span class="badge badge-secure" style="background: rgba(82, 196, 255, 0.25); color: #76c7ff; border: 1px solid rgba(82, 196, 255, 0.4); padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: bold;">LATEST</span>
- **品質プリセット導入**: 標準 / 高品質 / 最高品質 の3段階（`quality.py` に品質パイプラインを新設）。
- **デフリンジ（色にじみ除去）**: pymatting の多段前景色推定 (`estimate_foreground_ml`) で半透明エッジのハローを除去。
- **アルファマッティング**: 最高品質モードでトライマップ＋マッティングにより髪・毛先まで精密に透過（失敗時は自動フォールバック）。
- **動画ちらつき低減**: 動き適応型の時間的アルファスムージングを実装（MatAnyone 等のメモリベース動画マッティングの知見を軽量適用）。ON/OFF 切替可能。
- **新モデル追加**: `bria-rmbg`（BRIA RMBG・複雑背景に強い / 非商用）、`birefnet-hrsod`（高解像度・髪特化）、`isnet-anime`（アニメ特化）。
- **WebM 品質改善**: 固定ビットレート (2M) を廃止し、VP9 CRF 固定品質モード（プリセット連動 CRF 20〜28、`-row-mt 1` 併用）へ移行。
- **Claude Agent Skills 対応**: 透過品質のドメイン知識を `.claude/skills/transparency-quality/SKILL.md` としてプロジェクトに同梱。

### v3.1 (2026-05-23)
- **MIME & 画像シグネチャ二重検証**: 不正ファイルによるサーバーサイド攻撃やバグを防御。
- **コマンドインジェクションの完全防御**: 外部プロセス呼び出し時に `shell=False` を明示し、安全に引数を処理。
- **同時実行数制御 (BoundedSemaphore)**: 同時に実行可能なジョブ数を制限し、過負荷や VRAM 枯渇 (OOM) を防止。
- **.env 環境設定**: 設定値を環境変数から注入可能とし、起動時にデフォルトでローカルホスト（`127.0.0.1`）に安全にバインド。
- **高機能起動バッチの刷新**: CUDA自動判定、.env自動作成、Pythonバージョン検査を完備。

### v3.0 (2026-03-01)
- **動画 Before/After 左右並列プレビュー**: ボタン切替方式を廃止し、左右に元動画・処理済み動画を同時表示。
- **再生同期**: `timeupdate` イベントでミリ秒単位の再生位置を常時同期し、ループ時のズレを解消。
- **SSE レースコンディション修正**: `video_url` / `image_url` 等の結果 URL を `status='完了'` セットより**前**に設定するよう修正。プレビューが壊れていた根本原因を解消。

### v2.5
- **高画質化 Before/After スライダー**: 高画質化結果にも画像スライダー比較プレビューを追加。
- **動的アスペクト比**: 画像の実寸から JS でアスペクト比を計算しスライダーに適用。
- **タブ切替後の結果保持**: タブ切替後も処理結果・プレビュー・ダウンロードリンクが保持されるよう改善。

### v2.0
- **透過 GIF 完全対応**: 透過情報を持つ GIF の高画質化に対応。
- **自動クリーンアップ**: 処理完了後に一時フレーム・ファイルを自動削除しディスクを節約。
