"""Parse OCR engine outputs into structured row dicts."""

import json
import re
import logging

logger = logging.getLogger(__name__)


def parse_ollama_output(text: str, filename: str) -> list[dict]:
    """Parse Ollama output into structured rows.

    Preferred format: JSON array of objects with keys:
      number, name, institution, annotation

    Fallback format: pipe-separated lines:
      NUMBER | NAME | INFO | ANNOTATION
    """
    text = (text or "").strip()
    if not text:
        return []

    rows: list[dict] = []

    # 1) Try JSON (best)
    if text.startswith("[") or text.startswith("{"):
        parsed = _try_parse_json(text)
        if parsed is not None:
            for obj in parsed:
                number = _clean_number(str(obj.get("number", "") or ""))
                name = _clean_name(str(obj.get("name", "") or ""))
                institution = str(obj.get("institution", "") or "").strip()
                annotation = str(obj.get("annotation", "") or "").strip()
                if name:
                    rows.append(
                        {
                            "filename": filename,
                            "number": number,
                            "name": name,
                            "institution": institution,
                            "annotation": annotation,
                        }
                    )
            return rows

    # 2) Fallback: pipe-separated lines (with heavy filtering)
    for line in text.splitlines():
        line = line.strip()
        if not line or _is_header_or_decoration(line):
            continue

        if "|" not in line:
            continue

        parts = [p.strip() for p in line.split("|")]
        parts += ["", "", "", ""]

        number = _clean_number(parts[0])
        name = _clean_name(parts[1])
        institution = parts[2].strip()
        annotation = parts[3].strip()

        # Heuristic fix: sometimes models shift columns like "1.;1;Gila Moura"
        if _looks_like_number(name) and _looks_like_name(institution) and not _looks_like_name(name):
            name, institution = institution, ""

        name = _clean_name(name)
        if not name:
            continue

        rows.append(
            {
                "filename": filename,
                "number": number,
                "name": name,
                "institution": institution,
                "annotation": annotation,
            }
        )

    if not rows:
        logger.warning("No entries parsed from Ollama output for %s.", filename)

    return rows


def parse_easyocr_output(results: list[tuple], filename: str) -> list[dict]:
    """Parse EasyOCR bounding-box results into structured rows.

    Groups nearby text boxes into logical lines, then attempts to extract
    number + name patterns from each line.
    """
    if not results:
        return []

    lines = _group_into_lines(results)
    rows = []

    for line_text, avg_confidence in lines:
        line_text = line_text.strip()
        if not line_text or avg_confidence < 0.2:
            continue

        number, name = _extract_number_name(line_text)
        if not name:
            continue

        rows.append(
            {
                "filename": filename,
                "number": number,
                "name": name,
                "institution": "",
                "annotation": f"[easyocr conf={avg_confidence:.2f}]",
            }
        )

    return rows


def _is_header_or_decoration(line: str) -> bool:
    """Filter out markdown-style headers, separators, and column headers."""
    if line.startswith(("#", "---", "===")):
        return True
    lower = line.lower()
    if any(kw in lower for kw in ("number", "name", "info", "institution", "annotation", "---")):
        if "|" in line:
            return True
    return False


def _try_parse_json(text: str) -> list[dict] | None:
    """Best-effort parse JSON from model output.

    Returns a list of dicts if successful, otherwise None.
    """
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None

    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return None

    out: list[dict] = []
    for item in data:
        if isinstance(item, dict):
            out.append(item)
    return out


def _looks_like_number(s: str) -> bool:
    s = (s or "").strip()
    return bool(re.fullmatch(r"\d+\.?", s))


def _looks_like_name(s: str) -> bool:
    s = (s or "").strip()
    if len(s) < 3:
        return False
    # must contain at least one letter
    return any(ch.isalpha() for ch in s)


def _clean_number(s: str) -> str:
    s = (s or "").strip()
    s = s.replace(",", ".")
    s = re.sub(r"[^\d.]", "", s)
    return s.strip(".")


def _clean_name(s: str) -> str:
    s = (s or "").strip()
    # drop obvious assistant-y garbage
    if "let me know" in s.lower():
        return ""
    # avoid names that are purely numeric
    if _looks_like_number(s):
        return ""
    # collapse whitespace
    s = re.sub(r"\s+", " ", s)
    # strip leading numbering like "1." or "1 -"
    s = re.sub(r"^[PpFf]?\s*\d+\s*[-–—.\s]+", "", s).strip()
    return s


def _group_into_lines(
    results: list[tuple], y_threshold: float = 20.0
) -> list[tuple[str, float]]:
    """Group EasyOCR text boxes into lines by vertical proximity.

    Returns list of (combined_text, average_confidence).
    """
    if not results:
        return []

    sorted_results = sorted(results, key=lambda r: r[0][0][1])

    lines: list[list[tuple]] = []
    current_line: list[tuple] = [sorted_results[0]]

    for item in sorted_results[1:]:
        prev_y = current_line[-1][0][0][1]
        curr_y = item[0][0][1]
        if abs(curr_y - prev_y) <= y_threshold:
            current_line.append(item)
        else:
            lines.append(current_line)
            current_line = [item]
    lines.append(current_line)

    result = []
    for line_items in lines:
        line_items.sort(key=lambda r: r[0][0][0])
        text = " ".join(item[1] for item in line_items)
        avg_conf = sum(item[2] for item in line_items) / len(line_items)
        result.append((text, avg_conf))

    return result


def _extract_number_name(text: str) -> tuple[str, str]:
    """Try to split 'NUMBER --- NAME (INFO)' or similar patterns."""
    match = re.match(r"^[PpFf]?\s*(\d+)\s*[-–—.\s]+(.+)", text)
    if match:
        return match.group(1), match.group(2).strip()
    return "", text
