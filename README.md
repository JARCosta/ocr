# OCR Pipeline for Scanned Documents

Extract names and metadata from scanned Portuguese administrative documents.
Handles both **machine-printed** and **handwritten** text (annotations, corrections) using a hybrid OCR approach.

## Features

- **Ollama Vision LLM** (primary) — uses models like `minicpm-v` or `qwen2.5-vl` for high-quality extraction of both printed and handwritten text
- **EasyOCR** (fallback) — traditional OCR as a comparison or standalone option
- **Structured CSV output** — semicolon-delimited, UTF-8 with BOM for direct Excel compatibility
- **Resume** — interrupted runs can be continued without re-processing already-finished images
- **Raw output** — optionally save per-image raw OCR text for auditing

## Quick start

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com/) running locally (if using the `ollama` engine)

### (Windows) Enable CUDA for EasyOCR (RTX 3080)

EasyOCR uses PyTorch. To run it on your GPU, you must install a **CUDA-enabled** PyTorch build.

From inside your virtualenv:

```bash
pip uninstall -y torch torchvision torchaudio
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision torchaudio
```

Then run:

```bash
python ocr.py --engine easyocr --easyocr-gpu --raw
```

### Setup

```bash
# Clone and enter the project
git clone <repo-url> && cd ocr

# Create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy and edit configuration
cp .env.example .env
```

### Pull an Ollama vision model

```bash
ollama pull minicpm-v       # lightweight, good at OCR
# or
ollama pull qwen2.5-vl      # larger, potentially better for handwriting
```

### Run

```bash
# Default: process ./input with Ollama
python ocr.py

# Use EasyOCR only (no Ollama needed)
python ocr.py -e easyocr

# Use Tesseract only (requires Tesseract installed)
python ocr.py -e tesseract

# Use both engines, save raw output, resume if interrupted
python ocr.py -e both --raw --resume

# Custom paths and model
python ocr.py -i ./my_scans -o ./my_results -m qwen2.5-vl
```

### Preprocessing (recommended)

Preprocessing usually improves OCR a lot on low-contrast scans.

```bash
# default is basic
python ocr.py --preprocess basic

# more aggressive binarization (can help faded text, can hurt handwriting)
python ocr.py --preprocess aggressive

# disable preprocessing
python ocr.py --preprocess none
```

### Output

Results are written to `output/results.csv`:

| filename | number | name | institution | annotation |
|----------|--------|------|-------------|------------|
| 60-2.JPG | 44 | Luís Herculano Rodrigues Palmeiro | | |
| 60-2.JPG | 67 | José Ferreira de Almeida | | [handwritten addition] |

## CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --input` | `./input` | Input directory with images |
| `-o, --output` | `./output` | Output directory for CSVs |
| `-e, --engine` | `ollama` | Engine: `ollama`, `easyocr`, `tesseract`, or `both` |
| `-m, --model` | `minicpm-v` | Ollama model name |
| `--host` | `http://localhost:11434` | Ollama server URL |
| `--resume` | off | Skip already-processed files |
| `--raw` | off | Save raw OCR output per image |
| `--preprocess` | `basic` | Preprocess images: `none`, `basic`, `aggressive` |

All defaults can be overridden via `.env` (see `.env.example`).

## Docker

The Docker setup ensures output files are owned by your host user (not root).

```bash
# Build (pass your UID/GID to avoid permission issues)
# Windows users can skip UID/GID — defaults to 1000
docker compose build

# Run
docker compose run ocr

# Run with custom flags
docker compose run ocr --engine easyocr --raw
```

> **Note**: The container reaches Ollama on the host via `host.docker.internal`.
> On Linux, uncomment the `extra_hosts` block in `docker-compose.yml`.

## Project structure

```
ocr/
├── ocr.py                  # CLI entry point
├── src/
│   ├── pipeline.py         # Orchestration: find images, process, write CSV
│   ├── ollama_ocr.py       # Ollama Vision engine
│   ├── easyocr_engine.py   # EasyOCR engine
│   └── parser.py           # Parse engine output into structured rows
├── input/                  # Place your JPG images here (gitignored)
├── output/                 # CSV results land here (gitignored)
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Tips

- **Model choice**: `minicpm-v` is the recommended starting point — it is small, fast, and good at document OCR. If results on handwritten annotations are poor, try `qwen2.5-vl` (larger but more capable).
- **Use `--raw`** on first runs so you can inspect what the model actually sees and tune the prompt if needed.
- **Resume safely**: if processing 200+ images and something fails mid-run, just re-run with `--resume`.
