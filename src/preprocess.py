"""Image preprocessing to improve OCR on low-contrast scans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


@dataclass(frozen=True)
class PreprocessConfig:
    mode: str = "basic"  # none | basic | aggressive
    max_width: int = 1800  # downscale huge images for speed/stability


def preprocess_to_file(
    input_path: str | Path,
    output_path: str | Path,
    config: PreprocessConfig,
) -> Path:
    """Preprocess an image and write it to output_path (PNG recommended)."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(in_path)
    img = ImageOps.exif_transpose(img)

    if config.mode == "none":
        img.save(out_path)
        return out_path

    # Convert to grayscale
    img = img.convert("L")

    # Downscale if extremely large (helps Ollama and OCR speed)
    if config.max_width and img.width > config.max_width:
        new_h = int(img.height * (config.max_width / img.width))
        img = img.resize((config.max_width, new_h), Image.Resampling.LANCZOS)

    # Basic contrast normalization
    img = ImageOps.autocontrast(img, cutoff=1)
    img = ImageEnhance.Contrast(img).enhance(1.6)
    img = ImageEnhance.Sharpness(img).enhance(1.4)

    if config.mode == "aggressive":
        # Light denoise then binarize
        img = img.filter(ImageFilter.MedianFilter(size=3))
        img = ImageOps.autocontrast(img, cutoff=2)
        img = _binarize_otsu_like(img)
        img = img.filter(ImageFilter.SHARPEN)

    img.save(out_path)
    return out_path


def _binarize_otsu_like(img: Image.Image) -> Image.Image:
    """Simple histogram-based threshold (approx Otsu) without extra deps."""
    hist = img.histogram()
    total = sum(hist)
    sum_total = sum(i * h for i, h in enumerate(hist))

    sum_b = 0
    w_b = 0
    max_var = 0.0
    threshold = 128

    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t

    return img.point(lambda p: 255 if p > threshold else 0, mode="1").convert("L")

