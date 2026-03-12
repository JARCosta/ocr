"""Main OCR pipeline: discover images, process them, write CSV output."""

import csv
import json
import logging
from pathlib import Path

from tqdm import tqdm

from .ollama_ocr import OllamaOCR
from .easyocr_engine import EasyOCREngine
from .tesseract_engine import TesseractEngine
from .preprocess import PreprocessConfig, preprocess_to_file
from .parser import parse_ollama_output, parse_easyocr_output

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}
CSV_FIELDS = ["filename", "number", "name", "institution", "annotation"]


def find_images(input_dir: str) -> list[Path]:
    """Find image files in the root of the input directory (non-recursive)."""
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    images = sorted(
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )
    return images


def _load_done_set(output_dir: Path) -> set[str]:
    """Load filenames already processed (for --resume)."""
    results_file = output_dir / "results.csv"
    done = set()
    if results_file.exists():
        with open(results_file, encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                done.add(row.get("filename", ""))
    return done


def _save_raw_output(raw_dir: Path, filename: str, engine: str, text: str):
    """Persist raw OCR output for debugging / auditing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    out_path = raw_dir / f"{stem}_{engine}.txt"
    out_path.write_text(text, encoding="utf-8")


def run_pipeline(
    input_dir: str,
    output_dir: str,
    engine: str,
    model: str,
    ollama_host: str,
    resume: bool = False,
    save_raw: bool = False,
    easyocr_gpu: bool = False,
    preprocess: str = "basic",
):
    """Run the full OCR pipeline.

    Parameters
    ----------
    input_dir : path to folder with JPG images
    output_dir : path for CSV results
    engine : "ollama", "easyocr", or "both"
    model : Ollama model name (e.g. "minicpm-v", "qwen2.5-vl")
    ollama_host : Ollama server URL
    resume : skip already-processed files
    save_raw : persist raw OCR text per image for debugging
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    images = find_images(input_dir)
    if not images:
        logger.error("No images found in %s", input_dir)
        return

    logger.info("Found %d image(s) in %s", len(images), input_dir)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    done = _load_done_set(output_path) if resume else set()
    if done:
        logger.info("Resuming: %d file(s) already processed, skipping them.", len(done))

    ollama_engine = None
    easyocr_engine = None
    tesseract_engine = None

    if engine in ("ollama", "both"):
        ollama_engine = OllamaOCR(model=model, host=ollama_host)
    if engine in ("easyocr", "both"):
        easyocr_engine = EasyOCREngine(use_gpu=easyocr_gpu)
    if engine in ("tesseract", "both"):
        tesseract_engine = TesseractEngine()

    raw_dir = output_path / "raw" if save_raw else None
    pre_dir = output_path / "preprocessed"
    pre_cfg = PreprocessConfig(mode=preprocess)

    all_rows: list[dict] = []
    errors: list[dict] = []

    for image_path in tqdm(images, desc="OCR processing"):
        if image_path.name in done:
            continue

        try:
            rows = _process_single(
                image_path, ollama_engine, easyocr_engine, tesseract_engine, engine, raw_dir, pre_dir, pre_cfg
            )
            all_rows.extend(rows)
        except (RuntimeError, ValueError, OSError) as e:
            logger.error("Failed on %s: %s", image_path.name, e)
            errors.append({"filename": image_path.name, "error": str(e)})

    _write_csv(all_rows, output_path / "results.csv", append=resume)
    logger.info(
        "Wrote %d entries to %s",
        len(all_rows),
        output_path / "results.csv",
    )

    if errors:
        _write_errors(errors, output_path / "errors.csv")
        logger.warning(
            "%d image(s) failed — see %s", len(errors), output_path / "errors.csv"
        )


def _process_single(
    image_path: Path,
    ollama_engine: OllamaOCR | None,
    easyocr_engine: EasyOCREngine | None,
    tesseract_engine: TesseractEngine | None,
    mode: str,
    raw_dir: Path | None,
    pre_dir: Path,
    pre_cfg: PreprocessConfig,
) -> list[dict]:
    """Process one image with the selected engine(s)."""
    rows = []

    # Always preprocess to a deterministic PNG for stability.
    pre_path = preprocess_to_file(
        image_path,
        pre_dir / f"{image_path.stem}_pre.png",
        pre_cfg,
    )

    if ollama_engine:
        raw = ollama_engine.process(str(pre_path))
        if raw_dir:
            _save_raw_output(raw_dir, image_path.name, "ollama", raw)
        rows.extend(parse_ollama_output(raw, image_path.name))

    if easyocr_engine:
        results = easyocr_engine.process(str(pre_path))
        if raw_dir:
            raw_text = json.dumps(
                [(text, round(conf, 3)) for _, text, conf in results],
                ensure_ascii=False,
                indent=2,
            )
            _save_raw_output(raw_dir, image_path.name, "easyocr", raw_text)
        easyocr_rows = parse_easyocr_output(results, image_path.name)
        if mode == "easyocr":
            rows.extend(easyocr_rows)
        else:
            _write_csv(
                easyocr_rows,
                raw_dir.parent / "results_easyocr.csv" if raw_dir else Path("output/results_easyocr.csv"),
                append=True,
            )

    if tesseract_engine:
        raw = tesseract_engine.process(str(pre_path))
        if raw_dir:
            _save_raw_output(raw_dir, image_path.name, "tesseract", raw)
        # reuse the simple line parser: treat as fallback pipe-less extraction
        # (we'll keep it conservative: each line becomes a candidate name)
        tesseract_rows = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            tesseract_rows.append(
                {
                    "filename": image_path.name,
                    "number": "",
                    "name": line,
                    "institution": "",
                    "annotation": "[tesseract]",
                }
            )
        if mode == "tesseract":
            rows.extend(tesseract_rows)
        else:
            _write_csv(
                tesseract_rows,
                raw_dir.parent / "results_tesseract.csv" if raw_dir else Path("output/results_tesseract.csv"),
                append=True,
            )

    return rows


# ── CSV I/O ──────────────────────────────────────────────────────────────────


def _write_csv(rows: list[dict], path: Path, append: bool = False):
    """Write (or append) structured rows to a semicolon-delimited CSV."""
    mode = "a" if append and path.exists() else "w"
    write_header = mode == "w" or not path.exists()

    with open(path, mode, newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, delimiter=";")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def _write_errors(errors: list[dict], path: Path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "error"], delimiter=";")
        writer.writeheader()
        writer.writerows(errors)
