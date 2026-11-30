import pytest
from PIL import Image

from auditmate.ocr_engines import (
    EasyOCRLineRecognizer,
    TesseractLineRecognizer,
    build_recognizers,
)


def test_build_recognizers_names_and_language_suffix():
    recs = build_recognizers(["tesseract:ara", "tesseract", "easyocr"])
    assert [r.name for r in recs] == ["tesseract:ara", "tesseract:ara+eng", "easyocr"]
    assert isinstance(recs[0], TesseractLineRecognizer) and recs[0].lang == "ara"
    assert isinstance(recs[2], EasyOCRLineRecognizer)


def test_build_recognizers_rejects_unknown_engine():
    with pytest.raises(ValueError, match="unknown engine"):
        build_recognizers(["paddleocr"])


def test_easyocr_reader_is_lazy_and_cached(monkeypatch):
    calls = []

    class FakeReader:
        def recognize(self, gray, horizontal_list, free_list, detail):
            calls.append((gray.shape, horizontal_list, free_list, detail))
            return ["فاتورة", "٤٥٢١"]

    rec = EasyOCRLineRecognizer()
    rec._reader = FakeReader()  # bypass the real model load
    out = rec.recognize(Image.new("RGB", (120, 30), "white"))
    assert out == "فاتورة ٤٥٢١"
    assert calls == [((30, 120), [[0, 120, 0, 30]], [], 0)]


def test_tesseract_scale_suffix_sets_scale_and_name():
    rec = build_recognizers(["tesseract:ara+eng@2"])[0]
    assert rec.scale == 2.0 and rec.lang == "ara+eng"
    assert rec.name == "tesseract:ara+eng@2"
