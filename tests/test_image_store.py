import io
import os
import stat

import numpy as np
import pytest
from PIL import Image

from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.image_store import ImageStore


def _image_with_exif() -> Image.Image:
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMaker"  # Make
    exif[0x8825] = {2: (1, 2, 3)}  # GPS IFD
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    return Image.open(buf)


def test_save_writes_exif_free_png_with_uuid_key(tmp_path):
    store = ImageStore(tmp_path / "imgs")
    src = _image_with_exif()
    assert src.getexif()  # precondition: source carries EXIF

    key = store.save(src)
    assert len(key) == 36 and key.endswith(".png")
    int(key[:-4], 16)  # hex UUID

    path = tmp_path / "imgs" / key
    raw = path.read_bytes()
    assert raw.startswith(b"\x89PNG")
    assert b"SecretCameraMaker" not in raw
    with Image.open(path) as stored:
        assert stored.format == "PNG"
        assert stored.mode == "RGB"
        assert not stored.getexif()
        assert not stored.info.get("exif")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert not list((tmp_path / "imgs").glob("*.tmp"))


def test_keys_are_unique(tmp_path):
    store = ImageStore(tmp_path)
    img = Image.new("RGB", (8, 8))
    assert len({store.save(img) for _ in range(20)}) == 20


def test_load_round_trip_pixels(tmp_path):
    store = ImageStore(tmp_path)
    arr = np.random.default_rng(1).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    key = store.save(Image.fromarray(arr))
    assert np.array_equal(np.array(store.load(key)), arr)


def test_delete(tmp_path):
    store = ImageStore(tmp_path)
    key = store.save(Image.new("RGB", (8, 8)))
    assert store.exists(key)
    assert store.delete(key) is True
    assert not store.exists(key)
    assert store.delete(key) is False


@pytest.mark.parametrize("bad_key", ["../etc/passwd", "abc.png", "/tmp/x.png", "0" * 32 + ".jpg", ""])
def test_rejects_keys_outside_store(tmp_path, bad_key):
    store = ImageStore(tmp_path)
    with pytest.raises(PersistenceError):
        store.delete(bad_key)
    with pytest.raises(PersistenceError):
        store.load(bad_key)


def test_list_keys_ignores_foreign_files(tmp_path):
    store = ImageStore(tmp_path)
    key = store.save(Image.new("RGB", (8, 8)))
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / ".gitkeep").write_text("")
    assert store.list_keys() == {key}


def test_rejects_non_image(tmp_path):
    with pytest.raises(PersistenceError):
        ImageStore(tmp_path).save(b"not an image")
