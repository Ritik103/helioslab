# Contributing to HeliosLab

Thanks for helping! Bug reports with a sample file (anonymised if needed) are especially useful:
most parsing bugs come from instrument formats nobody has seen yet.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest && ruff check .
streamlit run app.py
```

## Adding a new data-cleaning operation

Every operation lives in the `OPS` registry in `modules/code_gen.py`:

```python
"my_op": {
    "kind": "transform",
    "label": lambda p: "Human-readable description of %s" % p["column"],
    "code": lambda p: "df[%r] = some_helper(df[%r], k=%s)" % (p["new_column"], p["column"], lit(p["k"])),
},
```

Rules that keep the "glass-box" promise intact:

1. **The code string is the implementation.** The app runs it with `exec`; don't add a separate
   in-app implementation.
2. Render every parameter with `lit(...)` or `%r` so it becomes a valid Python literal.
3. If the code calls a helper, define it as a **top-level function** in one of the
   `HELPER_MODULES` (`safe_expr`, `timeseries`, `physics_fit`, `sensitivity`, `plotter`). It is
   copied verbatim into exported scripts, so it may only use `np`, `pd`, the `scipy` submodules
   imported in `code_gen.py`, `plt`, `ast`, `re`, `warnings`, and other helpers.
4. Add the operation to an end-to-end pipeline in `tests/test_code_gen.py`; the test runs the
   exported script and compares its output with the app byte-for-byte.
5. Wire a small form on the relevant page in `app.py` that calls `add_step("my_op", ...)`.

Analysis operations (fits, figures, reports) go in `ANALYSES` and render code that writes
tables and figures into `OUT_DIR`.

## Style

- `ruff check .` must pass (line length 110).
- Keep functions pure and return plain dicts / DataFrames; the UI decides how to show them.
- User-typed formulas must go through `modules.safe_expr`, never `eval`.
