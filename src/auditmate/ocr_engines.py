from __future__ import annotations

from dataclasses import dataclass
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
    runs. The default is the official Arabic PP-OCRv5 mobile recogniser;
    PP-OCRv6's unified model does not cover Arabic. Weights download on first
    use. The model's own output order is not assumed: it is scored as returned.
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
    
    
def build_recognizers(names: list[str], **kwargs) -> list[LineRecognizer]:
    """Build engines from names such as ``easyocr``, ``tesseract`` or ``tesseract:ara``.

    The optional ``:lang`` suffix sets the Tesseract language string, so the
    ``ara`` and ``ara+eng`` models can be compared in one run; ``@2`` after it
    upsamples the crop 2x first (e.g. ``tesseract:ara+eng@2``).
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
                "use tesseract[:lang], easyocr or paddleocr[:model]"
            )

    return out
