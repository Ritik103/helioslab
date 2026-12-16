"""Glass-box pipeline: every UI action becomes a step that renders to Python.

A step is a plain dict ``{"op": ..., "params": {...}}``. Each operation
knows how to render itself as code. The app *applies* data steps by
executing that exact code, so the exported script cannot drift from what
the user saw. Analysis steps (fits, I-V, figures) call the same helper
functions the app calls; those helpers are copied verbatim from the
HeliosLab modules into the script, so it runs with no HeliosLab install.
"""

import ast
import datetime as _dt
import inspect
import io
import json
import math
import pprint
import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, interpolate, optimize, signal, sparse, special, stats
from scipy.sparse.linalg import spsolve

from modules import __version__, physics_fit, plotter, safe_expr, sensitivity, timeseries

HELPER_MODULES = [safe_expr, timeseries, physics_fit, sensitivity, plotter]
# Names the app uses but that must never be copied into scripts.
APP_ONLY = re.compile(r"plotly|^figure_bytes$|^_layout$|^spec_for_columns$|^is_datetime$")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def native(obj):
    """Convert numpy / pandas scalars inside ``obj`` to plain Python types."""
    if isinstance(obj, dict):
        return {str(k): native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [native(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, (pd.Timestamp, _dt.datetime, _dt.date)):
        return str(obj)
    return obj


def lit(value):
    """Python literal for ``value`` (params are always native types)."""
    value = native(value)
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return "float(%r)" % str(value)
    if isinstance(value, dict) and len(repr(value)) > 70:
        return pprint.pformat(value, width=88, sort_dicts=False)
    return repr(value)


def _col(name):
    return "df[%r]" % name


def _cols(names):
    return repr(list(names))


# ----------------------------------------------------------------------------
# Operation registry: label + code renderer
# ----------------------------------------------------------------------------

def _load_text(p):
    lines = [
        "df = pd.read_csv(DATA_FILE, sep=%s, skiprows=%s, header=%s, decimal=%s,"
        % (lit(p["sep"]), lit(p["skiprows"]), lit(p["header"]), lit(p["decimal"])),
        "                 comment=%s, encoding=%s, engine=\"python\", skipinitialspace=True)"
        % (lit(p.get("comment")), lit(p.get("encoding", "utf-8"))),
        "df = df.dropna(axis=1, how=\"all\")  # drop empty columns from trailing delimiters",
    ]
    if p["header"] is None:
        lines.append("df.columns = [\"col_%d\" % k for k in range(df.shape[1])]")
    else:
        lines.append("df.columns = [str(c).strip() for c in df.columns]")
    return "\n".join(lines)


def _load_excel(p):
    return "\n".join([
        "df = pd.read_excel(DATA_FILE, sheet_name=%s, skiprows=%s, header=%s)"
        % (lit(p.get("sheet", 0)), lit(p.get("skiprows", 0)), lit(p.get("header", 0))),
        "df = df.dropna(axis=1, how=\"all\")",
        "df.columns = [str(c).strip() for c in df.columns]",
    ])


def _filter_range(p):
    lines = []
    if p.get("min") is not None:
        lines.append("df = df[%s >= %s]" % (_col(p["column"]), lit(p["min"])))
    if p.get("max") is not None:
        lines.append("df = df[%s <= %s]" % (_col(p["column"]), lit(p["max"])))
    lines.append("df = df.reset_index(drop=True)")
    return "\n".join(lines)


def _filter_time(p):
    lines = []
    if p.get("start"):
        lines.append("df = df[%s >= pd.Timestamp(%s)]" % (_col(p["column"]), lit(p["start"])))
    if p.get("end"):
        lines.append("df = df[%s <= pd.Timestamp(%s)]" % (_col(p["column"]), lit(p["end"])))
    lines.append("df = df.reset_index(drop=True)")
    return "\n".join(lines)


def _interpolate(p):
    cols = _cols(p["columns"])
    if p["method"] == "time":
        return ("df[%s] = df.set_index(%r)[%s].interpolate(method=\"time\", "
                "limit_direction=\"both\").to_numpy()" % (cols, p["time_column"], cols))
    return "df[%s] = df[%s].interpolate(method=%r, limit_direction=\"both\")" % (
        cols, cols, p["method"])


def _normalize(p):
    c, new = _col(p["column"]), _col(p["new_column"])
    expr = {
        "max": "%s / %s.abs().max()" % (c, c),
        "minmax": "(%s - %s.min()) / (%s.max() - %s.min())" % (c, c, c, c),
        "zscore": "(%s - %s.mean()) / %s.std()" % (c, c, c),
    }[p["method"]]
    return "%s = %s" % (new, expr)


OPS = {
    # ---- loading -----------------------------------------------------------
    "load_text": {
        "kind": "load",
        "label": lambda p: "Load %s (sep=%r, skip rows %s)" % (
            p["filename"], p["sep"], p["skiprows"]),
        "code": _load_text,
    },
    "load_excel": {
        "kind": "load",
        "label": lambda p: "Load %s (sheet %s, skip rows %s)" % (
            p["filename"], p.get("sheet", 0), p.get("skiprows", 0)),
        "code": _load_excel,
    },
    # ---- columns -----------------------------------------------------------
    "coerce_numeric": {
        "kind": "transform",
        "label": lambda p: "Convert to numbers: %s" % ", ".join(p["columns"]),
        "code": lambda p: "for col in %s:\n    df[col] = pd.to_numeric(df[col], errors=\"coerce\")"
                          % _cols(p["columns"]),
    },
    "drop_columns": {
        "kind": "transform",
        "label": lambda p: "Drop columns: %s" % ", ".join(p["columns"]),
        "code": lambda p: "df = df.drop(columns=%s)" % _cols(p["columns"]),
    },
    "rename_columns": {
        "kind": "transform",
        "label": lambda p: "Rename: %s" % ", ".join("%s→%s" % kv for kv in p["mapping"].items()),
        "code": lambda p: "df = df.rename(columns=%s)" % lit(p["mapping"]),
    },
    "add_formula": {
        "kind": "transform",
        "label": lambda p: "New column %s = %s" % (p["new_column"], p["expression"]),
        "code": lambda p: "df[%r] = eval_column_expression(df, %r)" % (
            p["new_column"], p["expression"]),
    },
    # ---- missing values ----------------------------------------------------
    "drop_na": {
        "kind": "transform",
        "label": lambda p: "Drop rows with missing values (%s)" % (
            ", ".join(p["columns"]) if p.get("columns") else "any column"),
        "code": lambda p: "df = df.dropna(subset=%s, how=%r).reset_index(drop=True)" % (
            _cols(p["columns"]) if p.get("columns") else "None", p.get("how", "any")),
    },
    "fill_na": {
        "kind": "transform",
        "label": lambda p: "Fill missing in %s with %s" % (", ".join(p["columns"]), p["value"]),
        "code": lambda p: "df[%s] = df[%s].fillna(%s)" % (
            _cols(p["columns"]), _cols(p["columns"]), lit(p["value"])),
    },
    "interpolate_na": {
        "kind": "transform",
        "label": lambda p: "Interpolate gaps (%s) in %s" % (p["method"], ", ".join(p["columns"])),
        "code": _interpolate,
    },
    "drop_duplicates": {
        "kind": "transform",
        "label": lambda p: "Drop duplicate rows (%s)" % (
            ", ".join(p["columns"]) if p.get("columns") else "all columns"),
        "code": lambda p: "df = df.drop_duplicates(subset=%s).reset_index(drop=True)" % (
            _cols(p["columns"]) if p.get("columns") else "None"),
    },
    # ---- time --------------------------------------------------------------
    "parse_datetime": {
        "kind": "transform",
        "label": lambda p: "Parse %s as datetime%s" % (
            p["column"], " (%s)" % p["format"] if p.get("format") else ""),
        "code": lambda p: "%s = pd.to_datetime(%s, format=%s, dayfirst=%s, errors=\"coerce\")" % (
            _col(p["column"]), _col(p["column"]), lit(p.get("format") or None),
            lit(bool(p.get("dayfirst")))),
    },
    "filter_time": {
        "kind": "transform",
        "label": lambda p: "Keep %s between %s and %s" % (
            p["column"], p.get("start") or "start", p.get("end") or "end"),
        "code": _filter_time,
    },
    "resample": {
        "kind": "transform",
        "label": lambda p: "Resample on %s to %s (%s)" % (p["time_column"], p["rule"], p["agg"]),
        "code": lambda p: ("df = (df.set_index(%r).select_dtypes(\"number\")\n"
                           "        .resample(%r).%s().reset_index())" % (
                               p["time_column"], p["rule"], p["agg"])),
    },
    # ---- rows --------------------------------------------------------------
    "sort": {
        "kind": "transform",
        "label": lambda p: "Sort by %s (%s)" % (p["column"], "asc" if p.get("ascending", True)
                                                else "desc"),
        "code": lambda p: "df = df.sort_values(%r, ascending=%s).reset_index(drop=True)" % (
            p["column"], lit(bool(p.get("ascending", True)))),
    },
    "filter_range": {
        "kind": "transform",
        "label": lambda p: "Keep %s in [%s, %s]" % (
            p["column"], "-∞" if p.get("min") is None else p["min"],
            "∞" if p.get("max") is None else p["max"]),
        "code": _filter_range,
    },
    "query_rows": {
        "kind": "transform",
        "label": lambda p: "Keep rows where %s" % p["expression"],
        "code": lambda p: "df = df[eval_column_expression(df, %r) != 0].reset_index(drop=True)"
                          % p["expression"],
    },
    # ---- signal processing -------------------------------------------------
    "savgol": {
        "kind": "transform",
        "label": lambda p: "Savitzky-Golay smooth %s (window %d, order %d) → %s" % (
            p["column"], p["window"], p["polyorder"], p["new_column"]),
        "code": lambda p: "%s = signal.savgol_filter(%s.to_numpy(dtype=float), window_length=%d, "
                          "polyorder=%d)" % (_col(p["new_column"]), _col(p["column"]),
                                             p["window"], p["polyorder"]),
        "needs_complete": "column",
    },
    "rolling": {
        "kind": "transform",
        "label": lambda p: "Rolling %s of %s (window %d) → %s" % (
            p["stat"], p["column"], p["window"], p["new_column"]),
        "code": lambda p: "%s = %s.rolling(%d, center=%s, min_periods=1).%s()" % (
            _col(p["new_column"]), _col(p["column"]), p["window"], lit(bool(p.get("center"))),
            p["stat"]),
    },
    "normalize": {
        "kind": "transform",
        "label": lambda p: "Normalise %s (%s) → %s" % (p["column"], p["method"], p["new_column"]),
        "code": _normalize,
    },
    "baseline_subtract": {
        "kind": "transform",
        "label": lambda p: "ALS baseline-subtract %s (λ=%g, p=%g) → %s" % (
            p["column"], p["lam"], p["p"], p["new_column"]),
        "code": lambda p: "%s = %s - als_baseline(%s.to_numpy(dtype=float), lam=%s, p=%s)" % (
            _col(p["new_column"]), _col(p["column"]), _col(p["column"]), lit(p["lam"]),
            lit(p["p"])),
        "needs_complete": "column",
    },
    # ---- anomalies ---------------------------------------------------------
    "flag_outliers": {
        "kind": "transform",
        "label": lambda p: "Flag outliers in %s (%s, threshold %g) → %s" % (
            p["column"], p["method"], p["threshold"], p["new_column"]),
        "code": lambda p: "%s = flag_outliers(%s, method=%r, threshold=%s, window=%d)" % (
            _col(p["new_column"]), _col(p["column"]), p["method"], lit(p["threshold"]),
            p.get("window", 25)),
    },
    "remove_flagged": {
        "kind": "transform",
        "label": lambda p: "Remove rows flagged in %s" % p["flag_column"],
        "code": lambda p: "df = df[~%s.astype(bool)].reset_index(drop=True)" % _col(
            p["flag_column"]),
    },
}


def _figure_save(var, stem, p):
    return "save_figure(%s, str(OUT_DIR / %r), formats=%s, dpi=%d)" % (
        var, stem, repr(tuple(p.get("formats", ["png", "svg"]))), p.get("dpi", 300))


def _iv_code(p, stem):
    return "\n".join([
        "iv = analyze_iv(%s, %s, current_unit=%r, area_cm2=%s," % (
            _col(p["v_column"]), _col(p["i_column"]), p["current_unit"], lit(p.get("area_cm2"))),
        "                irradiance_w_m2=%s, temperature_c=%s, n_cells=%d, fit_diode=%s)" % (
            lit(p["irradiance_w_m2"]), lit(p["temperature_c"]), p["n_cells"],
            lit(bool(p["fit_diode"]))),
        "iv_table = iv_summary_table(iv)",
        "print(iv_table.to_string(index=False))",
        "iv_table.to_csv(OUT_DIR / %r, index=False)" % (stem + "_metrics.csv"),
        "fig = plot_iv_mpl(iv, preset_name=%r, palette_name=%r, current_scale=%s," % (
            p["preset"], p["palette"], lit(p["current_scale"])),
        "                  current_label=%r, power_label=%r)" % (
            p["current_label"], p["power_label"]),
        _figure_save("fig", stem, p),
    ])


def _fit_code(p, stem):
    return "\n".join([
        "fit = fit_curve(%s, %s, model=%r, degree=%d, x_min=%s, x_max=%s," % (
            _col(p["x_column"]), _col(p["y_column"]), p["model"], p.get("degree", 2),
            lit(p.get("x_min")), lit(p.get("x_max"))),
        "                expression=%s, initial=%s)" % (lit(p.get("expression")),
                                                       lit(p.get("initial") or {})),
        "print(fit[\"equation\"], \"->\", fit[\"message\"])",
        "fit_table = fit_params_table(fit)",
        "print(fit_table.to_string(index=False))",
        "fit_table.to_csv(OUT_DIR / %r, index=False)" % (stem + "_params.csv"),
        "fig = plot_fit_mpl(fit, x_label=%r, y_label=%r, preset_name=%r, palette_name=%r, "
        "logy=%s)" % (p.get("x_label") or p["x_column"], p.get("y_label") or p["y_column"],
                      p["preset"], p["palette"], lit(bool(p.get("logy")))),
        _figure_save("fig", stem, p),
    ])


def _peaks_code(p, stem):
    return "\n".join([
        "spectrum = peak_pipeline(df, %r, %r, baseline=%s, lam=%s, p=%s, smooth_window=%d," % (
            p["x_column"], p["y_column"], lit(bool(p["baseline"])), lit(p["lam"]), lit(p["p"]),
            p.get("smooth_window", 0)),
        "                         prominence=%s, distance=%s)" % (
            lit(p.get("prominence")), lit(p.get("distance"))),
        "peaks = spectrum[\"peaks\"]",
        "print(peaks.to_string(index=False))",
        "peaks.to_csv(OUT_DIR / %r, index=False)" % (stem + "_peaks.csv"),
        "fig = plot_peaks_mpl(spectrum[\"x\"], spectrum[\"signal\"], peaks, x_label=%r, "
        "y_label=%r," % (p.get("x_label") or p["x_column"], p.get("y_label") or p["y_column"]),
        "                     preset_name=%r, palette_name=%r)" % (p["preset"], p["palette"]),
        _figure_save("fig", stem, p),
    ])


def _anomaly_code(p, stem):
    return "\n".join([
        "flags = flag_outliers(%s, method=%r, threshold=%s, window=%d)" % (
            _col(p["column"]), p["method"], lit(p["threshold"]), p.get("window", 25)),
        "flagged = flagged_table(df, flags, %s, %r)" % (lit(p.get("time_column")), p["column"]),
        "print(\"%d of %d points flagged\" % (flags.sum(), len(flags)))",
        "flagged.to_csv(OUT_DIR / %r, index=False)" % (stem + "_flagged.csv"),
        "x_axis = %s" % (("df[%r]" % p["time_column"]) if p.get("time_column") else "df.index"),
        "fig = plot_anomaly_mpl(x_axis, %s, flags, x_label=%r, y_label=%r," % (
            _col(p["column"]), p.get("time_column") or "index", p["column"]),
        "                       preset_name=%r, palette_name=%r)" % (p["preset"], p["palette"]),
        _figure_save("fig", stem, p),
    ])


def _corr_code(p, stem):
    return "\n".join([
        "corr = correlation_matrix(df, %s, method=%r)" % (_cols(p["columns"]), p["method"]),
        "print(corr.round(3).to_string())",
        "corr.to_csv(OUT_DIR / %r)" % (stem + "_matrix.csv"),
        "fig = plot_correlation_mpl(corr, preset_name=%r, method=%r)" % (p["preset"], p["method"]),
        _figure_save("fig", stem, p),
    ])


def _sens_code(p, stem):
    return "\n".join([
        "model = %r" % p["expression"],
        "threshold = %s" % lit(p.get("compare_expression")),
        "params = %s" % lit(p["params"]),
        "table = sweep(model, %r, np.linspace(%s, %s, %d), params, threshold)" % (
            p["x_name"], lit(p["x_min"]), lit(p["x_max"]), p.get("n_points", 400)),
        "roots = break_even_points(model, %r, %s, %s, params, threshold)" % (
            p["x_name"], lit(p["x_min"]), lit(p["x_max"])),
        "print(\"Break-even %s:\", roots)" % p["x_name"],
        "table.to_csv(OUT_DIR / %r, index=False)" % (stem + "_sweep.csv"),
        "fig = plot_sensitivity_mpl(table, %r, roots, x_label=%r, y_label=%r, "
        "compare_label=%r," % (p["x_name"], p.get("x_label", p["x_name"]),
                               p.get("y_label", "f"), p.get("compare_label", "threshold")),
        "                           preset_name=%r, palette_name=%r)" % (p["preset"], p["palette"]),
        _figure_save("fig", stem, p),
    ])


def _figure_code(p, stem):
    return "\n".join([
        "spec = %s" % lit(p["spec"]),
        "fig = plot_xy_mpl(df, spec, preset_name=%r, palette_name=%r)" % (
            p["preset"], p["palette"]),
        _figure_save("fig", stem, p),
    ])


ANALYSES = {
    "iv_analysis": ("Solar I-V analysis of %(i_column)s vs %(v_column)s", "iv", _iv_code),
    "curve_fit": ("%(model)s fit of %(y_column)s vs %(x_column)s", "fit", _fit_code),
    "peak_analysis": ("Peak analysis of %(y_column)s vs %(x_column)s", "peaks", _peaks_code),
    "anomaly_report": ("Outlier report for %(column)s (%(method)s)", "anomalies", _anomaly_code),
    "correlation": ("%(method)s correlation of %(n)d columns", "correlation", _corr_code),
    "sensitivity": ("Sensitivity sweep: %(title)s", "sensitivity", _sens_code),
    "figure": ("Publication figure: %(title)s", "figure", _figure_code),
}
for _name, (_fmt, _stem, _fn) in ANALYSES.items():
    OPS[_name] = {"kind": "analysis", "label": (lambda f: lambda p: f % dict(p, n=len(
        p.get("columns", []))))(_fmt), "stem": _stem, "analysis_code": _fn}


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------

def make_step(op, **params):
    if op not in OPS:
        raise KeyError("Unknown operation %r" % op)
    params = native(params)
    return {"op": op, "params": params, "label": OPS[op]["label"](params)}


def step_kind(step):
    return OPS[step["op"]]["kind"]


def step_code(step, index=1):
    spec = OPS[step["op"]]
    if spec["kind"] == "analysis":
        return spec["analysis_code"](step["params"], "step%02d_%s" % (index, spec["stem"]))
    return spec["code"](step["params"])


def exec_namespace():
    """Namespace data steps run in: the same helpers the script inlines."""
    ns = {"pd": pd, "np": np, "signal": signal, "optimize": optimize, "stats": stats,
          "integrate": integrate, "interpolate": interpolate, "sparse": sparse,
          "special": special, "spsolve": spsolve, "Path": Path, "warnings": warnings}
    for mod in HELPER_MODULES:
        for name in _module_definitions(mod):
            ns[name] = getattr(mod, name)
    return ns


def apply_step(df, step, raw=None):
    """Run one data step's code and return the new DataFrame (analysis steps: unchanged)."""
    kind = step_kind(step)
    if kind == "analysis":
        return df
    need = OPS[step["op"]].get("needs_complete")
    if need and df is not None:
        col = step["params"][need]
        if df[col].isna().any():
            raise ValueError("Column %r has missing values; drop or interpolate them first."
                             % col)
    ns = exec_namespace()
    if kind == "load":
        ns["DATA_FILE"] = io.BytesIO(raw)
    else:
        ns["df"] = df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(step_code(step), ns)  # noqa: S102 - code rendered from validated params
    out = ns["df"]
    if not isinstance(out, pd.DataFrame):
        raise ValueError("Step did not produce a table.")
    return out


def replay(steps, raw):
    """Rebuild the working DataFrame from the raw bytes and the step list."""
    df = None
    for step in steps:
        df = apply_step(df, step, raw)
    return df


# ----------------------------------------------------------------------------
# Script generation
# ----------------------------------------------------------------------------

def _module_definitions(mod):
    """Top-level function/class/assignment names defined in ``mod`` (in order)."""
    tree = ast.parse(inspect.getsource(mod))
    names = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
                node.targets[0], ast.Name):
            names.append(node.targets[0].id)
    return [n for n in names if not APP_ONLY.search(n)]


def _helper_sources():
    """Ordered {name: source} for every inlinable helper."""
    sources = {}
    for mod in HELPER_MODULES:
        src = inspect.getsource(mod)
        tree = ast.parse(src)
        for node in tree.body:
            name = None
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(
                    node.targets[0], ast.Name):
                name = node.targets[0].id
            if name and not APP_ONLY.search(name):
                sources[name] = ast.get_source_segment(src, node)
    return sources


def _names_in(code_text):
    """Every identifier used as a Name in ``code_text`` (ignores strings/comments)."""
    return {node.id for node in ast.walk(ast.parse(code_text)) if isinstance(node, ast.Name)}


def _resolve_helpers(code_text, sources):
    """Helpers referenced by ``code_text``, plus their dependencies, in module order."""
    needed, stack = set(), [code_text]
    while stack:
        for name in _names_in(stack.pop()):
            if name in sources and name not in needed:
                needed.add(name)
                stack.append(sources[name])
    return [n for n in sources if n in needed]


IMPORT_LINES = [
    ("ast", "import ast"), ("re", "import re"), ("warnings", "import warnings"),
    ("np", "import numpy as np"), ("pd", "import pandas as pd"),
]
SCIPY_NAMES = ["integrate", "interpolate", "optimize", "signal", "sparse", "special", "stats"]


def build_script(steps, data_filename="data.csv", title=None):
    """Return the standalone Python script reproducing ``steps``."""
    sources = _helper_sources()
    body = []
    for k, step in enumerate(steps, start=1):
        bar = "# " + "-" * 76
        body += [bar, "# Step %d · %s" % (k, step["label"]), bar, step_code(step, k), ""]
    body += [
        "# " + "-" * 76,
        "# Save the cleaned table",
        "# " + "-" * 76,
        "if df is not None:",
        "    df.to_csv(OUT_DIR / \"cleaned_data.csv\", index=False)",
        "    print(\"Cleaned data: %d rows x %d columns -> %s\" % (df.shape[0], df.shape[1],",
        "          OUT_DIR / \"cleaned_data.csv\"))",
    ]
    body_text = "\n".join(body)
    helpers = _resolve_helpers(body_text, sources)
    helper_text = "\n\n\n".join(sources[n] for n in helpers)
    used_names = _names_in(body_text + "\n\n" + helper_text)

    def uses(name):
        return name in used_names

    imports = ["from pathlib import Path", ""]
    imports += [line for name, line in IMPORT_LINES if uses(name) or name in ("np", "pd")]
    scipy_used = [n for n in SCIPY_NAMES if uses(n)]
    if scipy_used:
        imports.append("from scipy import %s" % ", ".join(scipy_used))
    if uses("spsolve"):
        imports.append("from scipy.sparse.linalg import spsolve")
    if uses("plt"):
        imports += ["import matplotlib", "", "matplotlib.use(\"Agg\")",
                    "import matplotlib.pyplot as plt  # noqa: E402"]

    load = next((s for s in steps if step_kind(s) == "load"), None)
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    header = '''#!/usr/bin/env python3
"""%s

Generated by HeliosLab %s on %s.
Every step below is exactly what was applied in the HeliosLab app, in order.

Run it:
    pip install -r requirements.txt
    python %s

Input : %s   (edit DATA_FILE below if it lives elsewhere)
Output: ./helioslab_outputs/  (cleaned_data.csv plus any tables and figures)
"""
''' % (title or "HeliosLab reproducible analysis pipeline", __version__, stamp,
       "helioslab_pipeline.py", load["params"]["filename"] if load else "(none)")

    setup = [
        "HERE = Path(__file__).resolve().parent",
        "DATA_FILE = HERE / %r" % data_filename,
        "OUT_DIR = HERE / \"helioslab_outputs\"",
        "OUT_DIR.mkdir(exist_ok=True)",
        "df = None",
    ]
    parts = [header, "\n".join(imports), "", "\n".join(setup), "", ""]
    if helpers:
        parts += ["# " + "=" * 76,
                  "# Helper functions (copied verbatim from HeliosLab %s)" % __version__,
                  "# " + "=" * 76, "", helper_text, "", "",
                  "# " + "=" * 76, "# Pipeline", "# " + "=" * 76, ""]
    parts.append(body_text)
    return "\n".join(parts).rstrip() + "\n"


def build_requirements(script):
    reqs = ["numpy>=1.24", "pandas>=2.0"]
    if "from scipy" in script or "method='nearest'" in script:
        reqs.append("scipy>=1.10")
    if "import matplotlib" in script:
        reqs.append("matplotlib>=3.7")
    if "read_excel" in script:
        reqs.append("openpyxl>=3.1")
    return "\n".join(reqs) + "\n"


def pipeline_to_json(steps, data_filename):
    return json.dumps({"helioslab_version": __version__, "data_file": data_filename,
                       "steps": [{"op": s["op"], "params": s["params"]} for s in steps]},
                      indent=2)


def pipeline_from_json(text):
    payload = json.loads(text)
    steps = [make_step(s["op"], **s["params"]) for s in payload.get("steps", [])]
    return steps, payload.get("data_file")


def build_bundle(steps, data_filename, raw=None):
    """Zip with script, requirements, recipe JSON, a short README and the data file."""
    script = build_script(steps, data_filename)
    readme = (
        "HeliosLab reproducible bundle\n=============================\n\n"
        "1. python -m venv .venv && source .venv/bin/activate   (Windows: .venv\\Scripts\\activate)\n"
        "2. pip install -r requirements.txt\n"
        "3. python helioslab_pipeline.py\n\n"
        "Results are written to helioslab_outputs/. pipeline.json can be re-imported in\n"
        "HeliosLab (Reproducible Script page) to continue the analysis in the app.\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("helioslab_pipeline.py", script)
        zf.writestr("requirements.txt", build_requirements(script))
        zf.writestr("pipeline.json", pipeline_to_json(steps, data_filename))
        zf.writestr("README.txt", readme)
        if raw is not None:
            zf.writestr(data_filename, raw)
    return buf.getvalue()
