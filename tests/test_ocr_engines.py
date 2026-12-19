from types import SimpleNamespace

import pytest
from PIL import Image

from auditmate.ocr_engines import (
    EasyOCRLineRecognizer,
    PaddleOCRLineRecognizer,
    SuryaLineRecognizer,
    TesseractLineRecognizer,
    build_recognizers,
    html_to_text,
)


def test_build_recognizers_names_and_language_suffix():
    recs = build_recognizers(["tesseract:ara", "tesseract", "easyocr"])
    assert [r.name for r in recs] == ["tesseract:ara", "tesseract:ara+eng", "easyocr"]
    assert isinstance(recs[0], TesseractLineRecognizer) and recs[0].lang == "ara"
    assert isinstance(recs[2], EasyOCRLineRecognizer)


def test_build_recognizers_rejects_unknown_engine():
    with pytest.raises(ValueError, match="unknown engine"):
        build_recognizers(["doctr"])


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


def test_build_recognizers_paddleocr_default_and_model_suffix():
    default, custom = build_recognizers(["paddleocr", "paddleocr:en_PP-OCRv5_mobile_rec"])
    assert isinstance(default, PaddleOCRLineRecognizer)
    assert default.model_name == "arabic_PP-OCRv5_mobile_rec"
    assert default.name == "paddleocr:arabic_PP-OCRv5_mobile_rec"
    assert custom.model_name == "en_PP-OCRv5_mobile_rec"
    assert custom.name == "paddleocr:en_PP-OCRv5_mobile_rec"


def test_paddleocr_recognize_passes_three_channel_array_and_joins_text():
    calls = []

    class FakeModel:
        def predict(self, input, batch_size):
            calls.append((input.shape, input.dtype.name, batch_size))
            return [{"rec_text": "فاتورة", "rec_score": 0.9}, {"rec_text": " 4521 "}]

    rec = PaddleOCRLineRecognizer()
    rec._model = FakeModel()  # bypass the real model download
    out = rec.recognize(Image.new("RGB", (120, 30), "white"))
    assert out == "فاتورة 4521"
    assert calls == [((30, 120, 3), "uint8", 1)]


def test_build_recognizers_surya():
    (rec,) = build_recognizers(["surya"])
    assert isinstance(rec, SuryaLineRecognizer) and rec.name == "surya" and rec.max_tokens == 256


@pytest.mark.parametrize(
    ("html", "text"),
    [
        ("<p>SI-2026-00011</p>", "SI-2026-00011"),
        ("<p>Total &amp; VAT<br/>١٨٫٠٠</p>", "Total & VAT ١٨٫٠٠"),
        ("<table><tr><td>a</td><td>b</td></tr></table>", "a b"),
        ("<div><p>مؤسسة</p><p>النسر</p></div>", "مؤسسة النسر"),
        ("plain text", "plain text"),
        ("", ""),
    ],
)
def test_html_to_text(html, text):
    assert html_to_text(html) == text


class _FakeManager:
    def __init__(self, **out):
        self.out, self.calls, self.stopped = out, [], 0

    def generate(self, batch):
        self.calls.append(batch)
        return [SimpleNamespace(**self.out)]

    def stop(self):
        self.stopped += 1


def _surya(manager):
    rec = SuryaLineRecognizer()
    rec._manager = manager
    rec._item = lambda image: SimpleNamespace(image=image)  # no surya install needed
    rec._clean = lambda raw: raw
    return rec


def test_surya_recognize_returns_text_and_confidence():
    manager = _FakeManager(raw="<p>١٨٬٠٢٢٫٨٣</p>", error=False, mean_token_prob=0.93)
    rec = _surya(manager)
    assert rec.recognize(Image.new("L", (40, 20), 255)) == "١٨٬٠٢٢٫٨٣"
    assert rec.last_confidence == 0.93 and len(manager.calls) == 1


def test_surya_errors_and_token_cap_are_raised_not_hidden():
    with pytest.raises(RuntimeError, match="generation failed"):
        _surya(_FakeManager(raw="", error=True)).recognize(Image.new("L", (4, 4)))
    capped = _FakeManager(raw="<p>12</p>", error=False, mean_token_prob=0.5, finish_reason="length")
    with pytest.raises(RuntimeError, match="token cap"):
        _surya(capped).recognize(Image.new("L", (4, 4)))


def test_surya_close_stops_the_server_once():
    manager = _FakeManager(raw="", error=False)
    rec = _surya(manager)
    rec.close()
    rec.close()
    assert manager.stopped == 1 and rec._manager is None


def test_surya_item_uses_the_real_block_prompt_when_surya_is_installed():
    pytest.importorskip("surya.inference.schema")
    item = SuryaLineRecognizer(max_tokens=64)._item(Image.new("L", (30, 10), 255))
    assert item.prompt_type == "block" and item.max_tokens == 64
    assert item.request_logprobs is True and item.image.mode == "RGB"
