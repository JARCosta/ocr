"""Tesseract OCR engine (traditional OCR)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytesseract  # type: ignore

logger = logging.getLogger(__name__)


class TesseractEngine:
    def __init__(self, lang: str = "por"):
        self.lang = lang

    def process(self, image_path: str) -> str:
        """Return raw OCR text for the image."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(image_path)

        # psm 6: assume a single uniform block of text
        config = "--oem 1 --psm 6"
        return pytesseract.image_to_string(str(path), lang=self.lang, config=config)

