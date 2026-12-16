"""Smart ingestion of messy instrument exports (CSV / TXT / Excel).

``sniff_text`` inspects the raw bytes and suggests read parameters
(delimiter, number of metadata lines to skip, decimal separator, comment
character). The suggestions are only defaults: the UI lets the user
override every one, and whatever is finally used is recorded as the
first step of the reproducible pipeline.
"""

import csv
import io
import re
from collections import Counter

import numpy as np
import pandas as pd

DELIMITER_LABELS = {
    ",": "Comma (,)",
    ";": "Semicolon (;)",
    "\t": "Tab",
    r"\s+": "Whitespace (any)",
    "|": "Pipe (|)",
}
ENCODINGS = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]


def decode_bytes(raw):
    """Decode bytes trying common encodings. Returns (text, encoding)."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            return text, ("utf-8" if enc == "utf-8-sig" else enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1"


def _split(line, delim):
    if delim == r"\s+":
        return line.split()
    return next(csv.reader([line], delimiter=delim))


def _is_number(token):
    token = token.strip().replace(",", ".")
    if not token:
        return False
    try:
        float(token)
        return True
    except ValueError:
        return False


def sniff_text(raw, max_lines=400):
    """Suggest ``read_csv`` parameters for a text export.

    Returns a dict with keys sep, skiprows, header, decimal, comment,
    encoding and a human-readable ``notes`` list explaining the guesses.
    """
    text, encoding = decode_bytes(raw)
    lines = text.splitlines()[:max_lines]
    notes = []

    comment = None  # leading '#' metadata blocks are handled by skiprows instead

    # Score candidate delimiters by how consistently they split the tail of the file.
    tail = [ln for ln in lines[len(lines) // 3:] if ln.strip()] or [ln for ln in lines if ln.strip()]
    # Tabs, semicolons and pipes rarely appear by accident, while commas may be
    # decimal separators, so a consistent "rare" delimiter wins outright.
    best, best_score = ",", -1.0
    consistent = {}
    for delim in ["\t", ";", "|", ",", r"\s+"]:
        counts = [len(_split(ln, delim)) for ln in tail[:200]]
        if not counts:
            continue
        mode, freq = Counter(counts).most_common(1)[0]
        if mode < 2:
            continue
        consistency = freq / len(counts)
        consistent[delim] = consistency >= 0.9
        score = consistency * min(mode, 12)
        if delim == r"\s+":
            score *= 0.9  # prefer explicit delimiters on ties
        if score > best_score:
            best, best_score = delim, score
    rare = [d for d in ("\t", ";", "|") if consistent.get(d)]
    sep = rare[0] if rare else best
    notes.append("Delimiter looks like %s." % DELIMITER_LABELS.get(sep, repr(sep)))

    # Expected number of fields = mode over the data tail.
    counts = [len(_split(ln, sep)) for ln in tail[:200]]
    n_fields = Counter(counts).most_common(1)[0][0] if counts else 1

    # First line that has the expected field count and is followed by such lines
    # marks the header (or the data if it is numeric).
    # The table starts at the first line with that field count that is followed
    # by three more non-blank lines with the same count (tables are contiguous).
    start = 0
    for i, ln in enumerate(lines):
        if not ln.strip() or len(_split(ln, sep)) != n_fields:
            continue
        nxt = lines[i + 1:i + 4]
        if all(x.strip() and len(_split(x, sep)) == n_fields for x in nxt):
            start = i
            break
    if start:
        notes.append("Skipping %d metadata line(s) before the table." % start)

    first = _split(lines[start], sep) if lines else []
    numeric_first = sum(_is_number(t) for t in first)
    header = None if first and numeric_first == len(first) else 0
    skiprows = start
    if header is None:
        notes.append("No header row found; columns will be numbered.")
    elif start + 2 < len(lines):
        # A units row ("V  A  degC") between a text header and numeric data.
        second = _split(lines[start + 1], sep)
        third = _split(lines[start + 2], sep)
        if (sum(_is_number(t) for t in second) == 0
                and sum(_is_number(t) for t in third) >= max(1, len(third) - 1)):
            skiprows = list(range(start)) + [start + 1]
            notes.append("Line %d looks like a units row; skipping it." % (start + 2))

    # Decimal comma: semicolon/tab files whose numbers use ',' as decimal.
    decimal = "."
    if sep in (";", "\t", r"\s+", "|"):
        tokens = [t.strip() for ln in lines[start + 1:start + 60] for t in _split(ln, sep)]
        comma = sum(1 for t in tokens if re.fullmatch(r"[-+]?\d+,\d+([eE][-+]?\d+)?", t))
        dot = sum(1 for t in tokens if re.fullmatch(r"[-+]?\d*\.\d+([eE][-+]?\d+)?", t))
        if comma > dot:
            decimal = ","
            notes.append("Numbers use a decimal comma.")

    return {
        "sep": sep, "skiprows": skiprows, "header": header, "decimal": decimal,
        "comment": comment, "encoding": encoding, "notes": notes,
    }


def read_text_table(source, sep=",", skiprows=0, header=0, decimal=".",
                    comment=None, encoding="utf-8"):
    """Read a delimited text table with the same call the generated script uses."""
    return pd.read_csv(source, sep=sep, skiprows=skiprows, header=header,
                       decimal=decimal, comment=comment, encoding=encoding,
                       engine="python", skipinitialspace=True)


def preview_lines(raw, n=25):
    text, _ = decode_bytes(raw)
    return "\n".join(text.splitlines()[:n])


def profile(df):
    """One-row-per-column profile: dtype, missing, unique and basic stats."""
    rows = []
    for col in df.columns:
        s = df[col]
        row = {
            "column": str(col),
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_%": round(100 * s.isna().mean(), 2) if len(s) else 0.0,
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            row.update({"min": s.min(), "mean": s.mean(), "max": s.max(), "std": s.std()})
        elif pd.api.types.is_datetime64_any_dtype(s):
            row.update({"min": s.min(), "max": s.max()})
        rows.append(row)
    return pd.DataFrame(rows)


def numeric_columns(df):
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def datetime_columns(df):
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def looks_numeric(series, threshold=0.8):
    """True if most non-null values of an object column parse as numbers."""
    s = series.dropna().astype(str).head(500)
    if s.empty:
        return False
    return np.mean([_is_number(v) for v in s]) >= threshold


def looks_datetime(series, threshold=0.8):
    if pd.api.types.is_datetime64_any_dtype(series):
        return False
    s = series.dropna().astype(str).head(200)
    if s.empty or looks_numeric(series):
        return False
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return parsed.notna().mean() >= threshold


DATETIME_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d",
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y",
    "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y",
    "%d.%m.%Y %H:%M", "%d-%m-%Y %H:%M", "%Y/%m/%d %H:%M",
]


def guess_datetime_format(series):
    """First format in DATETIME_FORMATS that parses every sampled value, else None.

    Day-first formats are tried before month-first, so ambiguous dates such as
    03/04/2026 resolve to 3 April; the user can override the guess in the UI.
    """
    sample = series.dropna().astype(str).str.strip()
    sample = pd.concat([sample.head(200), sample.tail(200)])
    if sample.empty:
        return None
    for fmt in DATETIME_FORMATS:
        parsed = pd.to_datetime(sample, format=fmt, errors="coerce")
        if parsed.notna().all():
            return fmt
    return None


def find_metadata_value(raw, pattern):
    """Search the raw header text for e.g. 'Area (cm2): 4.0'. Returns float or None."""
    text, _ = decode_bytes(raw[:5000])
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", "."))
    except ValueError:
        return None


def text_source(raw):
    """A fresh file-like object for re-reading uploaded bytes."""
    return io.BytesIO(raw)
