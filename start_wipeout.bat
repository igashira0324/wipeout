@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title Wipeout - Video ^& Image Processor
color 0b

echo ===================================================
echo     Wipeout Application Starter
echo ===================================================
echo.

cd /d "%~dp0"

:: 1. .envの自動生成
if not exist ".env" (
    echo [INFO] .env ファイルが見つからないため、.env.example から自動作成します。
    copy .env.example .env >nul
    echo [INFO] .env ファイルを作成しました。設定を変更する場合は直接編集してください。
    echo.
)

:: 2. Pythonのインストール確認とバージョン検証
echo [INFO] Pythonのバージョンをチェックしています...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python がインストールされていないか、PATHが通っていません。
    echo         Python 3.11 - 3.13 をインストールしてください。
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"') do (
    set PYTHON_VER=%%i
)

echo [INFO] 検出されたPythonバージョン: !PYTHON_VER!
if "!PYTHON_VER!"=="3.11" (
    echo [INFO] 推奨バージョン (3.11) です。
) else if "!PYTHON_VER!"=="3.12" (
    echo [INFO] 推奨バージョン (3.12) です。
) else if "!PYTHON_VER!"=="3.13" (
    echo [INFO] 推奨バージョン (3.13) です。
) else (
    echo [WARNING] Wipeout は Python 3.11 - 3.13 で動作検証されています。
    echo           現在のバージョン (!PYTHON_VER!) では正常に動作しない可能性があります。
    echo.
    set /p PROMPT_CONTINUE="処理を続行しますか？ [Y/N] (デフォルト: Y): "
    if /i "!PROMPT_CONTINUE!"=="N" (
        exit /b 1
    )
)
echo.

:: 3. 仮想環境の確認と作成
if not exist "venv" (
    echo [INFO] Pythonの仮想環境 (venv) を作成しています...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] 仮想環境の作成に失敗しました。
        pause
        exit /b 1
    )
)

echo [INFO] 仮想環境をアクティベートしています...
call venv\Scripts\activate.bat

:: 4. ハードウェア (NVIDIA GPU / CUDA) 判定
echo [INFO] ハードウェアアクセラレーション (CUDA) の確認中...
set HAS_GPU=0
where nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    set HAS_GPU=1
    echo [INFO] NVIDIA GPU (CUDA環境) が検出されました。
) else (
    echo [INFO] NVIDIA GPU が検出されませんでした。CPUモードで動作します。
)
echo.

:: 5. 依存関係のチェックとインストール
:: すでにインストールされているか簡易チェック
python -c "import torch, rembg; exit(0)" >nul 2>&1
set ALREADY_INSTALLED=%errorlevel%

if !ALREADY_INSTALLED! equ 0 (
    echo [INFO] 必要なライブラリはすでにインストールされているようです。
    set /p REINSTALL="パッケージを再インストール/更新しますか？ [Y/N] (デフォルト: N): "
    if /i "!REINSTALL!"=="Y" (
        goto :install_deps
    )
    goto :start_app
)

:install_deps
echo [INFO] パッケージのインストールを開始します。
if !HAS_GPU! equ 1 (
    echo.
    echo [INFO] GPU高速化対応版 (requirements.txt) をインストールします...
    echo [INFO] PyTorchのGPU版パッケージは容量が大きいため、時間がかかる場合があります。
    echo.
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
) else (
    echo.
    echo [INFO] CPU動作版 (requirements-cpu.txt) をインストールします...
    echo.
    pip install -r requirements-cpu.txt
)

if errorlevel 1 (
    echo.
    echo [WARNING] 一部のパッケージのインストールに失敗しました。
    echo           問題がある場合は手動でインストールしてください。
    echo.
) else (
    echo.
    echo [INFO] 依存パッケージのセットアップが完了しました。
    echo.
)

:start_app
:: .env からホストとポートを読み込む (簡易的なバッチパース)
set APP_HOST=127.0.0.1
set APP_PORT=5000

if exist ".env" (
    for /f "tokens=1,2 delims==" %%A in (.env) do (
        if "%%A"=="WIPEOUT_HOST" set APP_HOST=%%B
        if "%%A"=="WIPEOUT_PORT" set APP_PORT=%%B
    )
)

echo.
echo [INFO] Flask サーバーを起動しています...
echo.
echo ===================================================
echo  アクセスURL: http://!APP_HOST!:!APP_PORT!
echo  終了するには: このウィンドウを閉じるか Ctrl+C
echo ===================================================
echo.

:: ブラウザを少し遅れて開く処理 (バックグラウンド)
start /b cmd /c "timeout /t 3 >nul & start http://!APP_HOST!:!APP_PORT!"

:: アプリケーション起動
python app.py
pause
