from pathlib import Path

from PIL import Image

from steamgen.data.manifest import build_manifest


def _img(path: Path, color=(255, 0, 0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)


def test_build_manifest(tmp_path):
    raw = tmp_path / "raw"
    _img(raw / "orlov" / "truck" / "a.jpg", (255, 0, 0))
    _img(raw / "drandule" / "dataset" / "bus" / "b.jpg", (0, 255, 0))
    _img(raw / "inefficacy" / "datasets/hcaptcha/binary/dog/true" / "c.png", (0, 0, 255))
    _img(raw / "inefficacy" / "datasets/hcaptcha/binary/dog/false" / "d.png", (9, 9, 9))
    _img(raw / "itsuki" / "apple" / "e.jpg", (50, 50, 50))
    # duplicate of truck under a different source must be dropped
    _img(raw / "itsuki" / "truck" / "a.jpg", (255, 0, 0))

    out = tmp_path / "manifest.parquet"
    df = build_manifest(raw, out)
    assert len(df) == 5
    assert set(df["label"]) == {"truck", "bus", "dog", "apple"}
    dog = df[df["label"] == "dog"].set_index("positive")
    assert len(dog) == 2
    assert set(df["split"]) <= {"train", "val", "test"}
    assert out.exists()
