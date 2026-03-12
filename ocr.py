#!/usr/bin/env python3
"""CLI entry point for the OCR pipeline."""

import argparse
import os

from dotenv import load_dotenv


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Extract names from scanned document images using OCR.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  python ocr.py                          # defaults from .env
  python ocr.py -e ollama -m minicpm-v   # use minicpm-v via Ollama
  python ocr.py -e easyocr               # use EasyOCR only (no Ollama needed)
  python ocr.py --resume --raw           # resume interrupted run, save raw output
""",
    )

    parser.add_argument(
        "-i", "--input",
        default=os.getenv("INPUT_DIR", "./input"),
        help="Input directory containing JPG images (default: ./input)",
    )
    parser.add_argument(
        "-o", "--output",
        default=os.getenv("OUTPUT_DIR", "./output"),
        help="Output directory for CSV results (default: ./output)",
    )
    parser.add_argument(
        "-e", "--engine",
        default=os.getenv("OCR_ENGINE", "ollama"),
        choices=["ollama", "easyocr", "tesseract", "both"],
        help="OCR engine to use (default: ollama)",
    )
    parser.add_argument(
        "--easyocr-gpu",
        action="store_true",
        default=os.getenv("EASYOCR_GPU", "").lower() in ("1", "true", "yes", "on"),
        help="Force EasyOCR to use GPU (requires torch with CUDA)",
    )
    parser.add_argument(
        "--easyocr-cpu",
        action="store_true",
        help="Force EasyOCR to use CPU (overrides --easyocr-gpu)",
    )
    parser.add_argument(
        "-m", "--model",
        default=os.getenv("OLLAMA_MODEL", "minicpm-v"),
        help="Ollama vision model name (default: minicpm-v)",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama server URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip images already present in the output CSV",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Save raw OCR output per image into output/raw/",
    )
    parser.add_argument(
        "--preprocess",
        default=os.getenv("PREPROCESS", "basic"),
        choices=["none", "basic", "aggressive"],
        help="Preprocess images to improve OCR (default: basic)",
    )

    args = parser.parse_args()

    from src.pipeline import run_pipeline

    run_pipeline(
        input_dir=args.input,
        output_dir=args.output,
        engine=args.engine,
        model=args.model,
        ollama_host=args.host,
        resume=args.resume,
        save_raw=args.raw,
        easyocr_gpu=(False if args.easyocr_cpu else args.easyocr_gpu),
        preprocess=args.preprocess,
    )


if __name__ == "__main__":
    main()
