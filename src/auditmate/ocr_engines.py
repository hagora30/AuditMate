from __future__ import annotations

import atexit
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Protocol

from PIL import Image


class LineRecognizer(Protocol):
    name: str

    def recognize(self, image: Image.Image) -> str: ...


def _pad(image: Image.Image, pixels: int) -> Image.Image:
    """White border; Tesseract's line model is sensitive to tight crops."""
    gray = image.convert("L")
    out = Image.new("L", (gray.width + 2 * pixels, gray.height + 2 * pixels), 255)
    out.paste(gray, (pixels, pixels))
    return out


@dataclass
class TesseractLineRecognizer:
    """Tesseract LSTM engine in single-line mode (``--psm 7``)."""

    lang: str = "ara+eng"
    psm: int = 7
    pad: int = 10
    scale: float = 1.0  # >1 upsamples small crops (LANCZOS) before recognition
    name: str = "tesseract"

    def recognize(self, image: Image.Image) -> str:
        import pytesseract

        config = f"--oem 1 --psm {self.psm}"
        img = _pad(image, self.pad)
        if self.scale != 1.0:
            size = (round(img.width * self.scale), round(img.height * self.scale))
            img = img.resize(size, Image.Resampling.LANCZOS)
        text = pytesseract.image_to_string(img, lang=self.lang, config=config)
        return " ".join(text.split())

    def version(self) -> str:
        import pytesseract

        return str(pytesseract.get_tesseract_version())


@dataclass
class EasyOCRLineRecognizer:
    """EasyOCR recogniser applied to the whole crop (no CRAFT detection)."""

    langs: tuple[str, ...] = ("ar", "en")
    gpu: bool = False
    model_dir: str | None = None
    download_enabled: bool = True
    name: str = "easyocr"
    _reader: object | None = None

    def _get_reader(self):
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(
                list(self.langs),
                gpu=self.gpu,
                model_storage_directory=self.model_dir,
                download_enabled=self.download_enabled,
                verbose=False,
            )
        return self._reader

    def recognize(self, image: Image.Image) -> str:
        import numpy as np

        reader = self._get_reader()
        gray = np.array(image.convert("L"))
        h, w = gray.shape
        # horizontal_list/free_list bypass detection: one box covering the crop.
        results = reader.recognize(gray, horizontal_list=[[0, w, 0, h]], free_list=[], detail=0)
        return " ".join(" ".join(results).split())


@dataclass
class PaddleOCRLineRecognizer:
    """PaddleOCR recognition-only model applied to the whole crop.

    Uses ``paddleocr.TextRecognition`` (PaddleOCR >= 3), so no text detection
    runs. The default model is the official Arabic PP-OCRv5 mobile recogniser
    (Arabic, Persian, Uyghur, Urdu, Pashto, Kurdish, Sindhi, Balochi, English);
    PP-OCRv6's unified model does not cover Arabic. Model weights download on
    first use, so the first call needs network access. The model's own output
    order is not assumed: it is scored as returned.
    """

    model_name: str = "arabic_PP-OCRv5_mobile_rec"
    device: str = "cpu"
    name: str = "paddleocr"
    _model: object | None = None

    def _get_model(self):
        if self._model is None:
            from paddleocr import TextRecognition

            self._model = TextRecognition(model_name=self.model_name, device=self.device)
        return self._model

    def recognize(self, image: Image.Image) -> str:
        import numpy as np

        gray = np.array(image.convert("L"))
        bgr = np.stack([gray, gray, gray], axis=-1)  # 3-channel; channel order moot
        results = list(self._get_model().predict(input=bgr, batch_size=1))
        return " ".join(" ".join(str(r["rec_text"]) for r in results).split())


class _TextOnly(HTMLParser):
    """Collect the text of an HTML fragment; block-level tags become single spaces."""

    _BREAKS = {"br", "p", "div", "tr", "td", "th", "li", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._BREAKS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self._BREAKS:
            self.parts.append(" ")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    """Plain text of Surya's block HTML, whitespace collapsed (math keeps its LaTeX)."""
    parser = _TextOnly()
    parser.feed(html)
    parser.close()
    return " ".join("".join(parser.parts).split())


@dataclass
class SuryaLineRecognizer:
    """Surya 2.5 block-mode OCR applied to one crop (prompt ``OCR this block image to HTML``).

    Needs ``pip install surya-ocr`` (best in its own environment) and an inference
    backend: ``llama-server`` on PATH for CPU, or vllm on an NVIDIA GPU. The manager
    starts the server on first use and stops it at interpreter exit; set
    ``SURYA_INFERENCE_URL`` to attach to a server you started yourself. The model is
    generative, so its output is scored as returned and never assumed digit-exact.
    ``last_confidence`` holds the mean token probability of the latest call.
    """

    max_tokens: int = 256
    name: str = "surya"
    last_confidence: float | None = None
    _manager: object | None = None

    def _get_manager(self):
        if self._manager is None:
            from surya.inference import SuryaInferenceManager

            self._manager = SuryaInferenceManager()
            atexit.register(self.close)
        return self._manager

    def _item(self, image: Image.Image):
        from surya.inference.schema import PROMPT_TYPE_BLOCK, BatchInputItem

        return BatchInputItem(
            image=image.convert("RGB"),
            prompt_type=PROMPT_TYPE_BLOCK,
            max_tokens=self.max_tokens,
            request_logprobs=True,
        )

    def _clean(self, raw: str) -> str:
        from surya.inference.parsers import clean_block_html

        return clean_block_html(raw)

    def recognize(self, image: Image.Image) -> str:
        out = self._get_manager().generate([self._item(image)])[0]
        if out.error:
            raise RuntimeError("surya generation failed")
        self.last_confidence = out.mean_token_prob
        if getattr(out, "finish_reason", None) == "length":
            raise RuntimeError(f"surya output cut by the {self.max_tokens}-token cap")
        return html_to_text(self._clean(out.raw))

    def close(self) -> None:
        """Stop the inference server this recogniser started (safe to call twice)."""
        manager, self._manager = self._manager, None
        if manager is not None:
            manager.stop()


def build_recognizers(names: list[str], **kwargs) -> list[LineRecognizer]:
    """Build engines from names such as ``easyocr``, ``tesseract`` or ``tesseract:ara``.

    The optional ``:lang`` suffix sets the Tesseract language string, so the
    ``ara`` and ``ara+eng`` models can be compared in one run; ``@2`` after it
    upsamples the crop 2x first (e.g. ``tesseract:ara+eng@2``). For ``paddleocr`` the
    suffix is the PaddleOCR recognition model name.
    """
    out: list[LineRecognizer] = []
    for spec in names:
        base, _, lang = spec.partition(":")
        if base == "tesseract":
            opts = dict(kwargs.get("tesseract", {}))
            lang, _, scale = lang.partition("@")
            if lang:
                opts["lang"] = lang
            if scale:
                opts["scale"] = float(scale)
            rec = TesseractLineRecognizer(**opts)
            rec.name = f"tesseract:{rec.lang}" + (f"@{rec.scale:g}" if rec.scale != 1.0 else "")
            out.append(rec)
        elif base == "easyocr":
            out.append(EasyOCRLineRecognizer(**kwargs.get("easyocr", {})))
        elif base == "surya":
            out.append(SuryaLineRecognizer(**kwargs.get("surya", {})))
        elif base == "paddleocr":
            opts = dict(kwargs.get("paddleocr", {}))
            if lang:  # for paddleocr the suffix is the recognition model name
                opts["model_name"] = lang
            rec = PaddleOCRLineRecognizer(**opts)
            rec.name = f"paddleocr:{rec.model_name}"
            out.append(rec)
        else:
            raise ValueError(
                f"unknown engine {spec!r}; "
                "use tesseract[:lang], easyocr, paddleocr[:model] or surya"
            )
    return out
