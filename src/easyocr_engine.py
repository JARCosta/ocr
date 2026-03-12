"""EasyOCR engine for fallback/comparison OCR."""

import logging

import easyocr

logger = logging.getLogger(__name__)


class EasyOCREngine:
    def __init__(self, languages: list[str] | None = None, use_gpu: bool = True):
        langs = languages or ["pt", "en"]
        actual_gpu = use_gpu and _torch_cuda_available()
        logger.info(
            "Initializing EasyOCR (languages=%s, gpu=%s)...", langs, actual_gpu
        )
        self.reader = easyocr.Reader(langs, gpu=actual_gpu)
        logger.info("EasyOCR ready.")

    def process(self, image_path: str) -> list[tuple]:
        """Process a single image.

        Returns list of (bbox, text, confidence) tuples sorted top-to-bottom.
        """
        results = self.reader.readtext(image_path)
        results.sort(key=lambda r: r[0][0][1])
        return results


def _torch_cuda_available() -> bool:
    """Return True if torch+CUDA is available (without hard dependency)."""
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False
