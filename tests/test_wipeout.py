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
