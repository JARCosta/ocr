"""Ollama Vision OCR engine for extracting text from document images."""

import logging

import ollama

logger = logging.getLogger(__name__)

PROMPT = """\
You are an OCR assistant specialized in reading Portuguese administrative documents.

Analyze this scanned document image carefully. It contains a list of numbered entries
with people's names, often followed by an institution or course in parentheses.
Some entries may have handwritten annotations, corrections, or additions in different
ink colors (blue, red, black).

Task: Extract ALL entries on the page (not just the first one).

For each entry you can clearly identify, extract:
1. NUMBER - the entry number (if present)
2. NAME - the full name of the person
3. INFO - any institution, course, or faculty in parentheses (e.g., Medicina, Direito, I.S.T.)
4. ANNOTATION - any handwritten corrections or additions (describe what changed)

You MUST output ONLY valid JSON.

Output a JSON array. Each element must be an object with exactly these keys:
- number (string)
- name (string)
- institution (string)
- annotation (string)

Rules:
- If a typed name was crossed out and replaced with handwriting, put the NEW name \
in NAME and note "Originally: <old name>" in ANNOTATION
- If a number is missing, set number to ""
- If no institution/info, leave blank
- If no annotation, leave blank
- If the text is unreadable or you are unsure, leave the field BLANK instead of guessing
- Include ALL visible entries you can read with high confidence: typed, handwritten, and corrections
- Do NOT output headers, explanations, markdown, code fences, or any text other than the JSON array

Sanity check before output:
- Ensure the JSON top-level is an ARRAY: [ {...}, {...} ]
- If you only found 0-2 entries, double-check the page again before answering.
"""


class OllamaOCR:
    def __init__(self, model: str = "minicpm-v", host: str = "http://localhost:11434"):
        self.model = model
        self.client = ollama.Client(host=host)
        self._verify_connection()

    def _verify_connection(self):
        """Check that Ollama is reachable and the model is available."""
        try:
            models = self.client.list()
            # Ollama client typing varies by version; keep this defensive.
            available = [getattr(m, "model", str(m)) for m in getattr(models, "models", [])]
            if not any(self.model in m for m in available):
                logger.warning(
                    "Model '%s' not found in Ollama. Available: %s. "
                    "Pull it with: ollama pull %s",
                    self.model,
                    available,
                    self.model,
                )
            else:
                logger.info("Ollama ready: model=%s", self.model)
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.client}. Is Ollama running? Error: {e}"
            ) from e

    def process(self, image_path: str) -> str:
        """Send an image to the Ollama vision model and return raw text output."""
        base_kwargs = dict(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": PROMPT,
                    "images": [image_path],
                }
            ],
            options={
                "temperature": 0.0,
                "top_p": 0.1,
                "num_predict": 2500,
                "num_ctx": 8192,
                "stop": ["```", "\n\nLet me know", "\n\nThis will", "\n\nIf you want", "\n\nHere is", "\n\nHere's"],
            },
        )

        # Some models support forcing JSON output. If unsupported, fall back.
        try:
            response = self.client.chat(**base_kwargs, format="json")
        except TypeError:
            response = self.client.chat(**base_kwargs)

        return response["message"]["content"]
