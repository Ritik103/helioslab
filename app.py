"""HeliosLab — reproducible lab data & solar analytics workbench.

Run locally:  streamlit run app.py
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from modules import __version__
from modules import code_gen as cg
from modules import ingestion as ing
from modules import physics_fit as pf
from modules import plotter as pl
from modules import sensitivity as sens
from modules import timeseries as ts
from modules.safe_expr import ExpressionError, compile_expression, free_names

ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "solar_iv_silicon_cell.csv": "Solar I-V · 4 cm² silicon cell (Keithley export, metadata header, "
                                 "SMU sign convention)",
    "module_iv_60cell.txt": "Solar I-V · 60-cell module (tab-separated, decimal commas, units row)",
    "inverter_weather_5min.csv": "PV inverter + weather · 14 days at 5 min (gaps, spikes, outage, "
                                 "string fault)",
    "climate_pv_daily.csv": "Climate extremes vs PV yield · 1 year daily (heatwaves, smoke)",
    "trpl_decay.csv": "Time-resolved PL decay · bi-exponential (TCSPC export)",
    "pl_spectrum.csv": "Photoluminescence spectrum · two peaks on a curved background",
    "electrocatalysis_lsv.csv": "Electrocatalysis LSV · current density and Faradaic efficiency",
}
PAGES = ["🏠 Home", "📥 Data & Cleaning", "📈 Time Series & Anomalies", "🧮 Curve Fitting",
         "☀️ Solar I-V Analyzer", "🔬 Peaks & Spectroscopy", "🎚️ Sensitivity Sandbox",
         "🖼️ Figure Studio", "🧾 Reproducible Script"]
DEFAULT_PALETTE = "Okabe-Ito (colourblind-safe)"

st.set_page_config(page_title="HeliosLab", page_icon="☀️", layout="wide",
                   menu_items={"About": "HeliosLab %s · reproducible lab data & solar analytics"
                                        % __version__})


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------

def init_state():
    defaults = {"raw": None, "filename": None, "steps": [], "cache_key": None, "df": None,
                "page": PAGES[0], "pending": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def steps_key(steps):
    return hashlib.sha1(json.dumps([[s["op"], s["params"]] for s in steps],
                                   sort_keys=True, default=str).encode()).hexdigest()


def current_df():
    steps = st.session_state.steps
    if not steps or st.session_state.raw is None:
        return None
    key = steps_key(steps)
    if st.session_state.cache_key != key:
        st.session_state.df = cg.replay(steps, st.session_state.raw)
        st.session_state.cache_key = key
    return st.session_state.df


def add_step(op, **params):
    """Apply a data step (by running its code) and log it; show errors inline."""
    step = cg.make_step(op, **params)
    try:
        if cg.step_kind(step) == "load":
            new_df = cg.apply_step(None, step, st.session_state.raw)
            steps = [step]
        else:
            new_df = cg.apply_step(current_df(), step, st.session_state.raw)
            steps = st.session_state.steps + [step]
    except (ExpressionError, ValueError, KeyError, TypeError) as exc:
        st.error("Could not apply step: %s" % exc)
        return False
    except Exception as exc:  # surface anything unexpected without killing the app
        st.error("Could not apply step (%s): %s" % (type(exc).__name__, exc))
        return False
    st.session_state.steps = steps
    st.session_state.df = new_df
    st.session_state.cache_key = steps_key(steps)
    st.session_state.flash = "✅ " + step["label"]
    st.rerun()
    return True


def log_analysis(op, **params):
    step = cg.make_step(op, **params)
    steps = st.session_state.steps
    if steps and steps[-1]["op"] == step["op"] and steps[-1]["params"] == step["params"]:
        st.toast("Already the last step in the script.")
        return
    st.session_state.steps = steps + [step]
    st.toast("Added to script: " + step["label"], icon="🧾")


def load_source(raw, filename):
    st.session_state.raw = raw
    st.session_state.filename = filename
    st.session_state.steps = []
    st.session_state.cache_key = None
    st.session_state.df = None


def load_sample(name):
    raw = (ROOT / "sample_data" / name).read_bytes()
    load_source(raw, name)
    s = ing.sniff_text(raw)
    s.pop("notes")
    add_step("load_text", filename=name, **s)


# ----------------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------------

def need_data():
    df = current_df()
    if df is None:
        st.info("Load a dataset first: pick a demo on **📥 Data & Cleaning** (or the Home page).")
        if st.button("Go to Data & Cleaning"):
            st.session_state.nav_to = PAGES[1]
            st.rerun()
        st.stop()
    return df


def guess(cols, patterns, default=0):
    for pat in patterns:
        for c in cols:
            if re.search(pat, str(c), flags=re.IGNORECASE):
                return cols.index(c)
    return min(default, len(cols) - 1) if cols else 0


def x_candidates(df):
    return ing.datetime_columns(df) + ing.numeric_columns(df)


def export_controls(key, default_preset="IEEE single column"):
    """Journal preset / palette / format pickers. Returns a dict of settings."""
    c1, c2, c3, c4 = st.columns([2, 2, 1.4, 1])
    presets = list(pl.JOURNAL_PRESETS)
    preset = c1.selectbox("Journal preset", presets, index=presets.index(default_preset),
                          key=key + "_preset")
    palette = c2.selectbox("Palette", list(pl.PALETTES), key=key + "_palette")
    fmt = c3.selectbox("Format", ["png", "svg", "pdf"], key=key + "_fmt")
    dpi = c4.selectbox("DPI", [300, 600, 150], key=key + "_dpi")
    return {"preset": preset, "palette": palette, "fmt": fmt, "dpi": int(dpi)}


def publication_block(key, make_fig, filename, default_preset="IEEE single column"):
    """Expander with a journal-ready preview and download button."""
    with st.expander("🖨️ Journal-ready export", expanded=False):
        opts = export_controls(key, default_preset)
        if st.toggle("Render preview", key=key + "_render"):
            try:
                fig = make_fig(opts["preset"], opts["palette"])
                data = pl.figure_bytes(fig, opts["fmt"], opts["dpi"])
                if opts["fmt"] == "png":
                    st.image(data, width=min(900, int(pl.JOURNAL_PRESETS[opts["preset"]]
                                                      ["width_in"] * 110)))
                else:
                    st.caption("Preview shown for PNG only; %s is ready to download."
                               % opts["fmt"].upper())
                st.download_button("⬇️ Download %s" % opts["fmt"].upper(), data,
                                   file_name="%s.%s" % (filename, opts["fmt"]),
                                   key=key + "_dl")
            except Exception as exc:
                st.error("Could not render figure: %s" % exc)
        st.caption("Width %.2f in · %s pt · labels accept LaTeX mathtext, e.g. `$V_{oc}$ (V)`."
                   % (pl.JOURNAL_PRESETS[opts["preset"]]["width_in"],
                      pl.JOURNAL_PRESETS[opts["preset"]]["font_size"]))
    return opts


def csv_button(df, label, filename, key, index=False):
    st.download_button(label, df.to_csv(index=index).encode(), file_name=filename,
                       mime="text/csv", key=key)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------

def sidebar():
    with st.sidebar:
        st.markdown("## ☀️ HeliosLab")
        st.caption("Reproducible lab data & solar analytics · v%s" % __version__)
        st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        df = current_df()
        if df is None:
            st.caption("No dataset loaded.")
        else:
            st.markdown("**Dataset** `%s`" % st.session_state.filename)
            st.caption("%d rows × %d columns" % df.shape)
        steps = st.session_state.steps
        st.markdown("**Pipeline** (%d step%s)" % (len(steps), "" if len(steps) == 1 else "s"))
        if steps:
            for k, step in enumerate(steps, 1):
                icon = {"load": "📄", "transform": "🧹", "analysis": "📊"}[cg.step_kind(step)]
                st.caption("%d. %s %s" % (k, icon, step["label"]))
            c1, c2 = st.columns(2)
            if c1.button("↩️ Undo", use_container_width=True, disabled=len(steps) < 2):
                st.session_state.steps = steps[:-1]
                st.rerun()
            if c2.button("🗑️ Reset", use_container_width=True, disabled=len(steps) < 2,
                         help="Keep the load step, drop everything else"):
                st.session_state.steps = steps[:1]
                st.rerun()
            st.download_button("⬇️ Download .py script",
                               cg.build_script(steps, st.session_state.filename or "data.csv"),
                               file_name="helioslab_pipeline.py", use_container_width=True,
                               type="primary")
        else:
            st.caption("Every cleaning step and analysis you run is recorded here and exported "
                       "as a runnable Python script.")
        st.divider()
        st.caption("Runs locally · your data never leaves this machine when self-hosted.")


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------

def page_home():
    st.title("☀️ HeliosLab")
    st.markdown("#### A reproducible lab-data & solar analytics workbench")
    st.markdown(
        "Clean messy instrument exports, extract solar-cell figures of merit, fit decays and "
        "peaks, run what-if techno-economic models, and export journal-ready figures. "
        "**Every click is recorded and exported as a standalone Python script** that "
        "reproduces your exact dataset and figures.")
    cols = st.columns(5)
    pillars = [
        ("🧾", "Glass-box scripts", "Each UI step is real Python, exported as a runnable .py "
                                    "with requirements.txt."),
        ("☀️", "Physics-aware", "Voc, Isc, Pmax, FF, η, Rs/Rsh, single-diode fit, decays, "
                               "peaks & baselines."),
        ("🖨️", "Journal-ready", "IEEE / Nature / Elsevier / ACS presets, colourblind-safe "
                               "palettes, 300–600 DPI, SVG, PDF."),
        ("🎚️", "What-if sandbox", "Sliders on NPV, LCOE, reuse-vs-recycle and carbon payback "
                                  "with break-even finder."),
        ("🔒", "Private by default", "Runs 100% locally. No uploads to third parties, no "
                                     "telemetry."),
    ]
    for col, (icon, title, text) in zip(cols, pillars):
        with col.container(border=True):
            st.markdown("### %s\n**%s**" % (icon, title))
            st.caption(text)

    st.subheader("Try it in 10 seconds")
    demos = [
        ("☀️ Silicon cell I-V", "solar_iv_silicon_cell.csv", PAGES[4]),
        ("⚡ Inverter anomalies", "inverter_weather_5min.csv", PAGES[2]),
        ("⏱️ TRPL decay fit", "trpl_decay.csv", PAGES[3]),
        ("🔬 PL peak analysis", "pl_spectrum.csv", PAGES[5]),
    ]
    for col, (label, name, page) in zip(st.columns(4), demos):
        if col.button(label, use_container_width=True):
            st.session_state.nav_to = page
            load_sample(name)
    st.markdown("""
**Workflow**

1. **📥 Data & Cleaning**: load a demo or your own CSV / TXT / Excel export. HeliosLab detects
   delimiters, metadata headers, unit rows and decimal commas; then drop or interpolate gaps,
   parse timestamps, filter, resample, smooth and add formula columns.
2. **Analyse**: time-series anomalies, curve fits, solar I-V, spectroscopy peaks.
   Press **Add to script** to record an analysis.
3. **🧾 Reproducible Script**: download the `.py`, `requirements.txt`, or a zip bundle with
   your data, and hand it to a supervisor, a reviewer or your future self.
""")


def page_data():
    st.title("📥 Data & Cleaning")
    src_tab, up_tab = st.tabs(["Demo datasets", "Upload your file"])
    with src_tab:
        names = list(SAMPLES)
        choice = st.selectbox("Demo dataset", names, format_func=lambda n: SAMPLES[n],
                              index=names.index(st.session_state.filename)
                              if st.session_state.filename in names else 0)
        if st.button("Load demo", type="primary"):
            load_sample(choice)
    with up_tab:
        up = st.file_uploader("CSV, TXT, DAT, TSV or Excel", type=["csv", "txt", "dat", "tsv",
                                                                  "xlsx", "xls"])
        if up is not None:
            raw = up.getvalue()
            is_excel = up.name.lower().endswith((".xlsx", ".xls"))
            if is_excel:
                with st.form("excel_form"):
                    c1, c2, c3 = st.columns(3)
                    try:
                        sheets = pd.ExcelFile(ing.text_source(raw)).sheet_names
                    except Exception as exc:
                        st.error("Could not open workbook: %s" % exc)
                        sheets = [0]
                    sheet = c1.selectbox("Sheet", sheets)
                    skip = c2.number_input("Rows to skip", 0, 1000, 0)
                    has_header = c3.checkbox("First row is header", True)
                    if st.form_submit_button("Load table", type="primary"):
                        load_source(raw, up.name)
                        add_step("load_excel", filename=up.name, sheet=sheet, skiprows=int(skip),
                                 header=0 if has_header else None)
            else:
                sniff = ing.sniff_text(raw)
                st.markdown("**Raw file preview** (first 25 lines)")
                st.code(ing.preview_lines(raw), language="text")
                for note in sniff["notes"]:
                    st.caption("🔎 " + note)
                with st.form("text_form"):
                    c1, c2, c3, c4 = st.columns(4)
                    delims = list(ing.DELIMITER_LABELS)
                    sep = c1.selectbox("Delimiter", delims, index=delims.index(sniff["sep"]),
                                       format_func=ing.DELIMITER_LABELS.get)
                    skip_default = (sniff["skiprows"] if isinstance(sniff["skiprows"], int)
                                    else ",".join(str(x) for x in sniff["skiprows"]))
                    skip_text = c2.text_input("Skip lines (count or list)", str(skip_default),
                                              help="A number skips that many lines; a list "
                                                   "like 0,1,2,4 skips those line numbers "
                                                   "(0-based), e.g. a units row.")
                    header = c3.selectbox("Header row", ["Yes", "No"],
                                          index=0 if sniff["header"] == 0 else 1)
                    decimal = c4.selectbox("Decimal", [".", ","],
                                           index=0 if sniff["decimal"] == "." else 1)
                    enc = st.selectbox("Encoding", ing.ENCODINGS,
                                       index=ing.ENCODINGS.index(sniff["encoding"])
                                       if sniff["encoding"] in ing.ENCODINGS else 0)
                    if st.form_submit_button("Load table", type="primary"):
                        try:
                            skiprows = ([int(x) for x in skip_text.split(",") if x.strip()]
                                        if "," in skip_text else int(skip_text or 0))
                        except ValueError:
                            st.error("Skip lines must be a number or a comma-separated list.")
                            st.stop()
                        load_source(raw, up.name)
                        add_step("load_text", filename=up.name, sep=sep, skiprows=skiprows,
                                 header=0 if header == "Yes" else None, decimal=decimal,
                                 comment=None, encoding=enc)

    df = current_df()
    if df is None:
        st.stop()

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns", df.shape[1])
    m3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    m4.metric("Pipeline steps", len(st.session_state.steps))

    # One-click suggestions
    obj_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in
                ("string", "str")]
    num_like = [c for c in obj_cols if ing.looks_numeric(df[c])]
    dt_like = [c for c in obj_cols if ing.looks_datetime(df[c])]
    if num_like or dt_like:
        with st.container(border=True):
            st.markdown("**💡 Suggestions**")
            if num_like and st.button("Convert %s to numbers" % ", ".join(map(str, num_like))):
                add_step("coerce_numeric", columns=num_like)
            for c in dt_like:
                fmt = ing.guess_datetime_format(df[c])
                if st.button("Parse '%s' as datetime (%s)" % (c, fmt or "auto"),
                             key="sugg_dt_" + str(c)):
                    add_step("parse_datetime", column=c, format=fmt, dayfirst=True)

    view, prof = st.tabs(["Table", "Profile"])
    with view:
        st.dataframe(df, use_container_width=True, height=320)
        csv_button(df, "⬇️ Download current table (CSV)", "helioslab_clean.csv", "dl_table")
    with prof:
        st.dataframe(ing.profile(df), use_container_width=True, hide_index=True)

    st.subheader("🧹 Cleaning tools")
    st.caption("Each tool runs real pandas/SciPy code and appends it to the reproducible "
               "pipeline. Undo from the sidebar.")
    cols = list(df.columns)
    num = ing.numeric_columns(df)
    dts = ing.datetime_columns(df)
    t_cols, t_missing, t_time, t_rows, t_formula, t_signal = st.tabs(
        ["Columns", "Missing values", "Time", "Filter rows", "Formula", "Smooth & normalise"])

    with t_cols:
        with st.form("f_numeric"):
            sel = st.multiselect("Convert to numeric (non-numbers become NaN)", cols)
            if st.form_submit_button("Convert") and sel:
                add_step("coerce_numeric", columns=sel)
        with st.form("f_drop"):
            sel = st.multiselect("Drop columns", cols)
            if st.form_submit_button("Drop") and sel:
                add_step("drop_columns", columns=sel)
        with st.form("f_rename"):
            c1, c2 = st.columns(2)
            old = c1.selectbox("Rename column", cols)
            new = c2.text_input("New name")
            if st.form_submit_button("Rename") and new.strip():
                add_step("rename_columns", mapping={old: new.strip()})

    with t_missing:
        miss = df.isna().sum()
        miss = miss[miss > 0]
        if miss.empty:
            st.success("No missing values.")
        else:
            st.dataframe(miss.rename("missing").to_frame().T, use_container_width=True)
        with st.form("f_dropna"):
            sel = st.multiselect("Drop rows with missing values in (empty = any column)", cols)
            how = st.radio("Drop when", ["any", "all"], horizontal=True,
                           format_func={"any": "any selected column is missing",
                                        "all": "all selected columns are missing"}.get)
            if st.form_submit_button("Drop rows"):
                add_step("drop_na", columns=sel or None, how=how)
        with st.form("f_interp"):
            sel = st.multiselect("Interpolate gaps in", num, default=list(miss.index.intersection(
                num)))
            methods = ["linear", "nearest"] + (["time"] if dts else [])
            method = st.radio("Method", methods, horizontal=True)
            tcol = st.selectbox("Time column (for 'time')", dts) if dts else None
            if st.form_submit_button("Interpolate") and sel:
                add_step("interpolate_na", columns=sel, method=method, time_column=tcol)
        with st.form("f_fill"):
            c1, c2 = st.columns(2)
            sel = c1.multiselect("Fill missing in", num)
            val = c2.number_input("with value", value=0.0)
            if st.form_submit_button("Fill") and sel:
                add_step("fill_na", columns=sel, value=val)
        if st.button("Drop exact duplicate rows"):
            add_step("drop_duplicates", columns=None)

    with t_time:
        with st.form("f_dt"):
            c1, c2, c3 = st.columns([2, 2, 1])
            tc = c1.selectbox("Column to parse as datetime", cols)
            guessed = ing.guess_datetime_format(df[tc]) if tc in obj_cols else None
            fmt = c2.text_input("Format (blank = auto)", guessed or "",
                                help="e.g. %d/%m/%Y %H:%M · see strftime.org")
            dayfirst = c3.checkbox("Day first", True)
            if st.form_submit_button("Parse datetime"):
                add_step("parse_datetime", column=tc, format=fmt.strip() or None,
                         dayfirst=dayfirst)
        if dts:
            with st.form("f_resample"):
                c1, c2, c3 = st.columns(3)
                tc = c1.selectbox("Time column", dts)
                rules = {"5 min": "5min", "15 min": "15min", "30 min": "30min", "Hourly": "h",
                         "Daily": "D", "Weekly": "W", "Monthly": "MS"}
                rule = c2.selectbox("Resample to", list(rules), index=3)
                agg = c3.selectbox("Aggregate", ["mean", "median", "sum", "max", "min"])
                st.caption("Keeps numeric columns only; empty periods become NaN rows.")
                if st.form_submit_button("Resample"):
                    add_step("resample", time_column=tc, rule=rules[rule], agg=agg)
            with st.form("f_trange"):
                c1, c2, c3 = st.columns(3)
                tc = c1.selectbox("Time column ", dts)
                lo, hi = df[tc].min(), df[tc].max()
                start = c2.text_input("From", str(lo))
                end = c3.text_input("To", str(hi))
                if st.form_submit_button("Keep time window"):
                    add_step("filter_time", column=tc, start=start or None, end=end or None)
        else:
            st.info("Parse a column as datetime to unlock resampling and time windows.")

    with t_rows:
        if num:
            with st.form("f_range"):
                c1, c2, c3 = st.columns(3)
                col = c1.selectbox("Column", num)
                lo = c2.text_input("Min (blank = none)")
                hi = c3.text_input("Max (blank = none)")
                if st.form_submit_button("Keep range"):
                    try:
                        add_step("filter_range", column=col,
                                 min=float(lo) if lo.strip() else None,
                                 max=float(hi) if hi.strip() else None)
                    except ValueError:
                        st.error("Min and max must be numbers.")
        with st.form("f_query"):
            expr = st.text_input("Keep rows where…",
                                 placeholder="`POA Irradiance (W/m2)` > 50 & `AC Power (kW)` >= 0")
            st.caption("Use backticks for names with spaces. Operators: < <= > >= == != & | ~")
            if st.form_submit_button("Filter") and expr.strip():
                add_step("query_rows", expression=expr.strip())
        with st.form("f_sort"):
            c1, c2 = st.columns(2)
            col = c1.selectbox("Sort by", cols)
            asc = c2.radio("Order", ["Ascending", "Descending"], horizontal=True)
            if st.form_submit_button("Sort"):
                add_step("sort", column=col, ascending=asc == "Ascending")

    with t_formula:
        with st.form("f_formula"):
            c1, c2 = st.columns([1, 3])
            name = c1.text_input("New column", "P_W")
            expr = c2.text_input("Expression", placeholder="`Voltage (V)` * `Current (mA)` / 1000")
            st.caption("Functions: exp, log, log10, sqrt, abs, sin, cos, where, clip, minimum, "
                       "maximum… · constants: pi, e · columns in `backticks`.")
            if st.form_submit_button("Add column") and name.strip() and expr.strip():
                add_step("add_formula", new_column=name.strip(), expression=expr.strip())
        st.markdown("Numeric columns: " + ", ".join("`%s`" % c for c in num))

    with t_signal:
        if not num:
            st.info("No numeric columns.")
        else:
            with st.form("f_savgol"):
                c1, c2, c3, c4 = st.columns(4)
                col = c1.selectbox("Column", num, key="sg_col")
                win = c2.number_input("Window (odd)", 3, 501, 11, step=2)
                order = c3.number_input("Poly order", 1, 6, 3)
                new = c4.text_input("New column", "")
                if st.form_submit_button("Savitzky-Golay smooth"):
                    win = int(win) | 1
                    if order >= win:
                        st.error("Poly order must be less than the window.")
                    else:
                        add_step("savgol", column=col, window=win, polyorder=int(order),
                                 new_column=new.strip() or "%s_smooth" % col)
            with st.form("f_roll"):
                c1, c2, c3, c4 = st.columns(4)
                col = c1.selectbox("Column", num, key="roll_col")
                win = c2.number_input("Window (points)", 2, 10000, 12)
                stat = c3.selectbox("Statistic", ["mean", "median", "std", "min", "max"])
                new = c4.text_input("New column ", "")
                if st.form_submit_button("Rolling statistic"):
                    add_step("rolling", column=col, window=int(win), stat=stat, center=True,
                             new_column=new.strip() or "%s_roll_%s" % (col, stat))
            with st.form("f_norm"):
                c1, c2, c3 = st.columns(3)
                col = c1.selectbox("Column", num, key="norm_col")
                method = c2.selectbox("Normalise", ["max", "minmax", "zscore"])
                new = c3.text_input("New column  ", "")
                if st.form_submit_button("Normalise"):
                    add_step("normalize", column=col, method=method,
                             new_column=new.strip() or "%s_norm" % col)


def page_timeseries():
    st.title("📈 Time Series & Anomalies")
    df = need_data()
    num = ing.numeric_columns(df)
    if not num:
        st.warning("No numeric columns to analyse.")
        st.stop()
    xs = ["(row index)"] + x_candidates(df)
    c1, c2 = st.columns(2)
    tcol = c1.selectbox("Time / x axis", xs, index=1 if ing.datetime_columns(df) else 0)
    vcol = c2.selectbox("Signal", num, index=guess(num, ["power", "kw", "yield"]))
    if tcol != "(row index)" and not ing.datetime_columns(df):
        st.caption("Tip: parse a timestamp column on the Data page for a proper time axis.")

    c1, c2, c3, c4 = st.columns(4)
    methods = list(ts.OUTLIER_METHODS)
    method = c1.selectbox("Method", methods, format_func=ts.OUTLIER_METHODS.get, index=2)
    threshold = c2.number_input("Threshold", 0.5, 20.0, 1.5 if method == "iqr" else 3.0, 0.1)
    window = c3.number_input("Window (points)", 3, 5000, 25,
                             disabled=method != "rolling_zscore")
    roll = c4.number_input("Rolling band window", 2, 5000, 24)

    work = df.sort_values(tcol) if tcol != "(row index)" else df
    x = work.index if tcol == "(row index)" else work[tcol]
    y = work[vcol].to_numpy(dtype=float)
    flags_sorted = ts.flag_outliers(y, method, threshold, window)
    mean, std = ts.rolling_stats(y, roll)
    st.plotly_chart(pl.anomaly_figure_plotly(x, y, flags_sorted, mean, std, name=str(vcol)),
                    use_container_width=True)

    flags = ts.flag_outliers(df[vcol], method, threshold, window)  # pipeline order
    tc = None if tcol == "(row index)" else tcol
    m1, m2, m3 = st.columns(3)
    m1.metric("Flagged points", int(flags.sum()))
    m2.metric("Share flagged", "%.2f%%" % (100 * flags.mean()))
    m3.metric("Valid points", int(np.isfinite(df[vcol]).sum()))
    if tc is not None and not df[tc].is_monotonic_increasing and method == "rolling_zscore":
        st.warning("Rolling z-score uses row order. Sort by the time column first "
                   "(Data → Filter rows → Sort) so local windows are in time order.")

    table = ts.flagged_table(df, flags, tc, vcol)
    with st.expander("Flagged rows (%d)" % len(table), expanded=bool(len(table))):
        st.dataframe(table, use_container_width=True, height=240)
        csv_button(table, "⬇️ Download flagged rows", "flagged_%s.csv" % re.sub(r"\W+", "_",
                   str(vcol)), "dl_flagged")

    opts = publication_block("anom", lambda p, pal: pl.plot_anomaly_mpl(
        x, y, flags_sorted, x_label=str(tcol), y_label=str(vcol), preset_name=p,
        palette_name=pal), "anomalies", "IEEE double column")
    b1, b2, b3 = st.columns(3)
    flag_name = "%s_outlier" % vcol
    if b1.button("🧾 Add report to script", use_container_width=True):
        log_analysis("anomaly_report", column=vcol, method=method, threshold=float(threshold),
                     window=int(window), time_column=tc, preset=opts["preset"],
                     palette=opts["palette"], formats=[opts["fmt"]], dpi=opts["dpi"])
    if b2.button("🏷️ Add flag column to data", use_container_width=True):
        add_step("flag_outliers", column=vcol, method=method, threshold=float(threshold),
                 window=int(window), new_column=flag_name)
    if b3.button("✂️ Remove flagged rows", use_container_width=True, type="primary"):
        step = cg.make_step("flag_outliers", column=vcol, method=method,
                            threshold=float(threshold), window=int(window), new_column=flag_name)
        st.session_state.steps = st.session_state.steps + [step]
        add_step("remove_flagged", flag_column=flag_name)

    st.divider()
    st.subheader("Correlation heatmap")
    c1, c2 = st.columns([3, 1])
    sel = c1.multiselect("Columns", num, default=num[:min(6, len(num))])
    meth = c2.radio("Method", ["pearson", "spearman"], horizontal=True)
    if len(sel) >= 2:
        corr = ts.correlation_matrix(df, sel, meth)
        st.plotly_chart(pl.correlation_figure_plotly(corr, meth), use_container_width=True)
        csv_button(corr, "⬇️ Download matrix", "correlation_%s.csv" % meth, "dl_corr", index=True)
        copts = publication_block("corr", lambda p, pal: pl.plot_correlation_mpl(corr, p, meth),
                                  "correlation")
        if st.button("🧾 Add correlation to script"):
            log_analysis("correlation", columns=sel, method=meth, preset=copts["preset"],
                         formats=[copts["fmt"]], dpi=copts["dpi"])


def page_fit():
    st.title("🧮 Curve Fitting")
    df = need_data()
    num = ing.numeric_columns(df)
    if len(num) < 2:
        st.warning("Need at least two numeric columns.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    xcol = c1.selectbox("x", num, index=guess(num, ["time", "^t", "wavelength", "^x", "volt"]))
    ycol = c2.selectbox("y", num, index=guess(num, ["count", "intens", "^y", "curr", "signal"], 1))
    models = list(pf.FIT_MODELS)
    default_model = "biexp_decay" if re.search("time|ns", str(xcol), re.I) else "linear"
    model = c3.selectbox("Model", models, index=models.index(default_model),
                         format_func=lambda m: "%s  ·  %s" % (m, pf.FIT_MODELS[m]))
    xv = df[xcol].to_numpy(dtype=float)
    finite = xv[np.isfinite(xv)]
    if finite.size < 3:
        st.warning("Not enough numeric x values.")
        st.stop()
    lo, hi = float(finite.min()), float(finite.max())
    default_lo = 0.0 if model in ("exp_decay", "biexp_decay") and lo < 0 < hi else lo
    rng_sel = st.slider("Fit range (x)", lo, hi, (default_lo, hi)) if hi > lo else (lo, hi)
    degree, expression, initial = 2, None, {}
    c1, c2 = st.columns(2)
    if model == "polynomial":
        degree = c1.number_input("Degree", 2, 9, 2)
    if model == "custom":
        expression = c1.text_input("y =", "A*exp(-x/tau) + c")
        try:
            names = free_names(expression, exclude=("x",))
            compile_expression(expression, ["x"] + names)
            with st.expander("Initial guesses", expanded=True):
                gcols = st.columns(max(1, len(names)))
                for gc, n in zip(gcols, names):
                    initial[n] = gc.number_input(n, value=1.0, format="%g", key="ig_" + n)
        except ExpressionError as exc:
            st.error(str(exc))
            st.stop()
    logy = c2.checkbox("Log y axis", value=model in ("exp_decay", "biexp_decay"))

    res = pf.fit_curve(df[xcol], df[ycol], model=model, degree=int(degree), x_min=rng_sel[0],
                       x_max=rng_sel[1], expression=expression, initial=initial)
    if not res["success"]:
        st.error(res["message"])
        st.stop()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R²", "%.5f" % res["r2"])
    m2.metric("Adj. R²", "%.5f" % res["adj_r2"])
    m3.metric("RMSE", "%.4g" % res["rmse"])
    m4.metric("Points", res["n_points"])
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(pl.fit_figure_plotly(res, str(xcol), str(ycol), logy),
                        use_container_width=True)
    with right:
        st.markdown("**%s**" % res["equation"])
        table = pf.fit_params_table(res)
        st.dataframe(table, hide_index=True, use_container_width=True,
                     column_config={"value": st.column_config.NumberColumn(format="%.6g"),
                                    "stderr": st.column_config.NumberColumn(format="%.3g"),
                                    "rel_err_%": st.column_config.NumberColumn(format="%.2f")})
        csv_button(table, "⬇️ Download parameters", "fit_%s.csv" % model, "dl_fit")
        if model in ("exp_decay", "biexp_decay"):
            st.caption("x0 is fixed at the start of the fit range, so A is the amplitude there.")
    opts = publication_block("fit", lambda p, pal: pl.plot_fit_mpl(
        res, str(xcol), str(ycol), p, pal, logy=logy), "fit_%s" % model)
    if st.button("🧾 Add fit to script", type="primary"):
        log_analysis("curve_fit", x_column=xcol, y_column=ycol, model=model, degree=int(degree),
                     x_min=rng_sel[0], x_max=rng_sel[1], expression=expression, initial=initial,
                     logy=logy, preset=opts["preset"], palette=opts["palette"],
                     formats=[opts["fmt"]], dpi=opts["dpi"])


def page_iv():
    st.title("☀️ Solar I-V Analyzer")
    df = need_data()
    num = ing.numeric_columns(df)
    if len(num) < 2:
        st.warning("Need voltage and current columns.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    vcol = c1.selectbox("Voltage column (V)", num, index=guess(num, ["volt", r"^v\b", r"\(v\)"]))
    icol = c2.selectbox("Current column", num,
                        index=guess(num, ["curr", r"^i\b", r"^j\b", "ma", r"\(a\)"], 1))
    units = list(pf.CURRENT_UNITS)
    name = str(icol).lower()
    unit_guess = ("mA/cm2" if re.search(r"ma\s*/?\s*cm", name) else "mA" if "ma" in name else
                  "uA" if re.search("ua|µa", name) else "A")
    unit = c3.selectbox("Current unit", units, index=units.index(unit_guess))

    area_meta = ing.find_metadata_value(st.session_state.raw or b"",
                                        r"area[^:=\n]*[:=]\s*([0-9]+[.,]?[0-9]*)")
    cells_meta = ing.find_metadata_value(st.session_state.raw or b"",
                                         r"cells in series[^0-9\n]*([0-9]+)")
    c1, c2, c3, c4 = st.columns(4)
    area = c1.number_input("Active area (cm²)", 0.0, 1e5, float(area_meta or 1.0), format="%g",
                           help="Found in file header" if area_meta else "Needed for η and Jsc")
    irr = c2.number_input("Irradiance (W/m²)", 0.0, 2000.0, 1000.0)
    temp = c3.number_input("Cell temperature (°C)", -50.0, 150.0, 25.0)
    ncells = c4.number_input("Cells in series", 1, 200, int(cells_meta or 1))
    fit_diode = st.toggle("Fit single-diode model (Lambert-W)", value=True)
    if area_meta:
        st.caption("📎 Area %.4g cm² read from the file header." % area_meta)

    try:
        res = pf.analyze_iv(df[vcol], df[icol], unit, area or None, irr, temp, int(ncells),
                            fit_diode)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    for w in res["warnings"]:
        st.warning(w)
    if res["current_sign_flipped"]:
        st.caption("↕️ Photocurrent was negative (source-meter convention); flipped to the "
                   "generator convention for analysis.")
    big = res["Isc_A"] >= 1.0
    scale, cu, pu = (1.0, "A", "W") if big else (1e3, "mA", "mW")

    m = st.columns(6)
    m[0].metric("Voc", "%.4f V" % res["Voc_V"])
    m[1].metric("Isc", "%.4g %s" % (res["Isc_A"] * scale, cu))
    m[2].metric("Pmax", "%.4g %s" % (res["Pmax_W"] * scale, pu))
    m[3].metric("Fill factor", "%.2f %%" % (100 * res["FF"]))
    m[4].metric("Efficiency η", "%.2f %%" % res["efficiency_pct"] if "efficiency_pct" in res
                else "–")
    m[5].metric("Jsc (mA/cm²)", "%.2f" % res["Jsc_mA_cm2"] if "Jsc_mA_cm2" in res else "–")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(pl.iv_figure_plotly(res, scale, cu), use_container_width=True)
    with right:
        table = pf.iv_summary_table(res)
        st.dataframe(table, hide_index=True, use_container_width=True,
                     column_config={"value": st.column_config.NumberColumn(format="%.5g")})
        csv_button(table, "⬇️ Download metrics", "iv_metrics.csv", "dl_iv")
        fit = res.get("diode_fit") or {}
        if fit_diode and not fit.get("success"):
            st.caption("Single-diode fit did not converge: %s" % fit.get("message", ""))
        st.caption("Rs and Rsh slope values are first estimates from dV/dI near Voc and Isc; "
                   "the diode-fit values account for the full curve.")
    labels = ("Current $I$ (%s)" % cu, "Power $P$ (%s)" % pu)
    opts = publication_block("iv", lambda p, pal: pl.plot_iv_mpl(
        res, p, pal, scale, labels[0], labels[1]), "iv_curve")
    if st.button("🧾 Add I-V analysis to script", type="primary"):
        log_analysis("iv_analysis", v_column=vcol, i_column=icol, current_unit=unit,
                     area_cm2=area or None, irradiance_w_m2=irr, temperature_c=temp,
                     n_cells=int(ncells), fit_diode=fit_diode, current_scale=scale,
                     current_label=labels[0], power_label=labels[1], preset=opts["preset"],
                     palette=opts["palette"], formats=[opts["fmt"]], dpi=opts["dpi"])


def page_peaks():
    st.title("🔬 Peaks & Spectroscopy")
    df = need_data()
    num = ing.numeric_columns(df)
    if len(num) < 2:
        st.warning("Need x and intensity columns.")
        st.stop()
    c1, c2 = st.columns(2)
    xcol = c1.selectbox("x (wavelength, energy, shift…)", num,
                        index=guess(num, ["wave", "nm", "ev", "shift", "^x"]))
    ycol = c2.selectbox("Intensity", num, index=guess(num, ["intens", "count", "abs", "pl"], 1))
    c1, c2, c3 = st.columns(3)
    use_base = c1.checkbox("ALS baseline subtraction", True)
    lam_exp = c2.slider("Baseline smoothness log₁₀(λ)", 2.0, 9.0, 6.0, 0.5, disabled=not use_base)
    p_asym = c3.select_slider("Asymmetry p", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1], 0.01,
                              disabled=not use_base)
    c1, c2, c3 = st.columns(3)
    smooth = c1.number_input("Savitzky-Golay window (0 = off)", 0, 501, 0, step=2)
    prom_frac = c2.slider("Min prominence (% of range)", 1, 80, 10)
    dist = c3.number_input("Min peak separation (points)", 1, 10000, 5)

    lam = float(10 ** lam_exp)
    yv = pd.to_numeric(df[ycol], errors="coerce")
    prominence = float(np.nanmax(yv) - np.nanmin(yv)) * prom_frac / 100
    out = pf.peak_pipeline(df, xcol, ycol, use_base, lam, p_asym, int(smooth), prominence,
                           int(dist))
    peaks = out["peaks"]
    st.plotly_chart(pl.peaks_figure_plotly(out["x"], out["signal"], peaks),
                    use_container_width=True)
    if use_base:
        with st.expander("Raw signal and fitted baseline"):
            st.plotly_chart(pl.peaks_figure_plotly(out["x"], out["raw"], peaks.iloc[0:0],
                                                   baseline=out["baseline"]),
                            use_container_width=True)
    st.metric("Peaks found", len(peaks))
    st.dataframe(peaks, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(format="%.5g")
                                for c in peaks.columns})
    csv_button(peaks, "⬇️ Download peak table", "peaks.csv", "dl_peaks")
    opts = publication_block("peaks", lambda p, pal: pl.plot_peaks_mpl(
        out["x"], out["signal"], peaks, x_label=str(xcol), y_label=str(ycol), preset_name=p,
        palette_name=pal), "peaks")
    b1, b2 = st.columns(2)
    if b1.button("🧾 Add peak analysis to script", type="primary", use_container_width=True):
        log_analysis("peak_analysis", x_column=xcol, y_column=ycol, baseline=use_base, lam=lam,
                     p=p_asym, smooth_window=int(smooth), prominence=prominence,
                     distance=int(dist), preset=opts["preset"], palette=opts["palette"],
                     formats=[opts["fmt"]], dpi=opts["dpi"])
    if use_base and b2.button("➕ Add baseline-corrected column to data",
                              use_container_width=True):
        if not df[xcol].is_monotonic_increasing:
            st.session_state.steps = st.session_state.steps + [
                cg.make_step("sort", column=xcol, ascending=True)]
        add_step("baseline_subtract", column=ycol, lam=lam, p=p_asym,
                 new_column="%s_corrected" % ycol)


def page_sensitivity():
    st.title("🎚️ Sensitivity & Threshold Sandbox")
    st.caption("Turn a formula into a live decision tool: sweep one variable, move parameter "
               "sliders, and read off break-even points. No dataset needed.")
    presets = list(sens.PRESETS) + ["Custom model"]
    choice = st.selectbox("Model", presets)
    if choice == "Custom model":
        c1, c2 = st.columns([3, 1])
        expression = c1.text_input("f(x) =", "x*a - b")
        x_name = c2.text_input("Sweep variable", "x")
        compare = st.text_input("Compare against g(x) (optional; blank = zero line)", "")
        c1, c2, c3, c4 = st.columns(4)
        x_min = c1.number_input("x from", value=0.0)
        x_max = c2.number_input("x to", value=10.0)
        x_label = c3.text_input("x label", x_name)
        y_label = c4.text_input("y label", "f(x)")
        try:
            pnames = [n for n in free_names(expression + " + " + (compare or "0"),
                                            exclude=(x_name,))]
            compile_expression(expression, [x_name] + pnames)
            if compare:
                compile_expression(compare, [x_name] + pnames)
        except ExpressionError as exc:
            st.error(str(exc))
            st.stop()
        pdefs = {n: [1.0, -100.0, 100.0, 0.1, ""] for n in pnames}
        description = ""
    else:
        pre = sens.PRESETS[choice]
        expression, x_name = pre["expression"], pre["x_name"]
        compare = pre.get("compare_expression")
        x_min, x_max = pre["x_range"]
        x_label, y_label = pre["x_label"], pre["y_label"]
        pdefs = pre["params"]
        description = pre["description"]
        st.info(description)
        with st.expander("Model equation"):
            st.code("f(%s) = %s%s" % (x_name, expression,
                                      "\ng = %s" % compare if compare else ""), language="text")
        c1, c2 = st.columns(2)
        x_min = c1.number_input("Sweep from", value=float(x_min), format="%g")
        x_max = c2.number_input("Sweep to", value=float(x_max), format="%g")
    if x_max <= x_min:
        st.error("Sweep range is empty.")
        st.stop()

    st.markdown("**Parameters**")
    params = {}
    pcols = st.columns(3)
    for k, (name, (default, lo, hi, step, unit)) in enumerate(pdefs.items()):
        with pcols[k % 3]:
            if choice == "Custom model":
                params[name] = st.number_input(name, value=float(default), format="%g",
                                               key="cp_%s" % name)
            else:
                params[name] = st.slider("%s (%s)" % (name, unit) if unit else name, float(lo),
                                         float(hi), float(default), float(step), format="%g",
                                         key="sp_%s_%s" % (choice, name))
    try:
        table = sens.sweep(expression, x_name, np.linspace(x_min, x_max, 400), params, compare)
        roots = sens.break_even_points(expression, x_name, x_min, x_max, params, compare)
    except (ExpressionError, ValueError, ZeroDivisionError) as exc:
        st.error(str(exc))
        st.stop()
    compare_label = compare if compare and len(compare) < 30 else "g(x)"
    st.plotly_chart(pl.sensitivity_figure_plotly(table, x_name, roots, x_label, y_label,
                                                 compare_label), use_container_width=True)
    if roots:
        st.success("**Break-even %s:** %s" % (x_label, ", ".join("%.5g" % r for r in roots)))
    else:
        st.warning("No break-even point inside the sweep range.")

    with st.expander("🌪️ Tornado: which parameter matters most?", expanded=True):
        c1, c2 = st.columns(2)
        x0 = c1.number_input("Evaluate at %s =" % x_name, value=float(
            roots[0] if roots else (x_min + x_max) / 2), format="%g")
        swing = c2.slider("Swing each parameter by ±%", 5, 50, 20) / 100
        base, tor = sens.tornado(expression, x_name, x0, params, swing, compare)
        st.plotly_chart(pl.tornado_figure_plotly(tor, base, y_label if not compare else
                                                 "f − g"), use_container_width=True)
    csv_button(table, "⬇️ Download sweep", "sensitivity_sweep.csv", "dl_sweep")
    opts = publication_block("sens", lambda p, pal: pl.plot_sensitivity_mpl(
        table, x_name, roots, x_label, y_label, compare_label, p, pal), "sensitivity")
    if st.button("🧾 Add sweep to script", type="primary"):
        log_analysis("sensitivity", title=choice, expression=expression, x_name=x_name,
                     x_min=float(x_min), x_max=float(x_max), compare_expression=compare or None,
                     params=params, x_label=x_label, y_label=y_label,
                     compare_label=compare_label, preset=opts["preset"],
                     palette=opts["palette"], formats=[opts["fmt"]], dpi=opts["dpi"])


def page_figure():
    st.title("🖼️ Figure Studio")
    df = need_data()
    xs = x_candidates(df)
    num = ing.numeric_columns(df)
    if not xs or not num:
        st.warning("Need numeric columns to plot.")
        st.stop()
    c1, c2, c3 = st.columns([1.2, 2, 2])
    x = c1.selectbox("x", xs)
    ys = c2.multiselect("y (left axis)", [c for c in num if c != x],
                        default=[c for c in num if c != x][:1])
    y2 = c3.multiselect("y (right axis)", [c for c in num if c != x and c not in ys])
    c1, c2, c3, c4 = st.columns(4)
    kind = c1.selectbox("Style", ["line", "scatter", "line+markers"])
    logx = c2.checkbox("Log x")
    logy = c3.checkbox("Log y")
    legend = c4.checkbox("Legend", True)
    c1, c2, c3, c4 = st.columns(4)
    x_label = c1.text_input("x label", str(x))
    y_label = c2.text_input("y label", ", ".join(map(str, ys)))
    y2_label = c3.text_input("right y label", ", ".join(map(str, y2)), disabled=not y2)
    title = c4.text_input("Title (optional)", "")
    if not ys:
        st.info("Pick at least one y column.")
        st.stop()
    spec = {"x": x, "y": ys, "y2": y2, "kind": kind, "logx": logx, "logy": logy,
            "x_label": x_label, "y_label": y_label, "y2_label": y2_label, "title": title,
            "legend": legend}
    opts = export_controls("fig", "IEEE single column")
    left, right = st.columns(2)
    with left:
        st.markdown("**Interactive (Plotly)**")
        st.plotly_chart(pl.xy_figure_plotly(df, spec, opts["palette"]), use_container_width=True)
    with right:
        st.markdown("**Journal preview (%s)**" % opts["preset"])
        try:
            png = pl.figure_bytes(pl.plot_xy_mpl(df, spec, opts["preset"], opts["palette"]),
                                  "png", 200)
            data = pl.figure_bytes(pl.plot_xy_mpl(df, spec, opts["preset"], opts["palette"]),
                                   opts["fmt"], opts["dpi"])
            st.image(png, use_container_width=True)
            st.download_button("⬇️ Download %s (%d DPI)" % (opts["fmt"].upper(), opts["dpi"]),
                               data, file_name="figure.%s" % opts["fmt"], type="primary")
        except Exception as exc:
            st.error("Could not render: %s" % exc)
    st.caption("Labels accept LaTeX mathtext: `$J_{sc}$ (mA cm$^{-2}$)`, `$\\tau_1$ (ns)`, "
               "`$\\eta$ (%)`.")
    if st.button("🧾 Add figure to script"):
        log_analysis("figure", title=title or ", ".join(map(str, ys)), spec=spec,
                     preset=opts["preset"], palette=opts["palette"], formats=[opts["fmt"]],
                     dpi=opts["dpi"])


def page_script():
    st.title("🧾 Reproducible Script")
    steps = st.session_state.steps
    up = st.file_uploader("Import a pipeline.json (re-applies its steps to the loaded data)",
                          type=["json"])
    if up is not None and st.button("Apply imported pipeline"):
        try:
            new_steps, data_file = cg.pipeline_from_json(up.getvalue().decode())
            if st.session_state.raw is None:
                st.error("Load the matching data file first.")
            else:
                if data_file and data_file != st.session_state.filename:
                    st.warning("Pipeline was recorded on %s; applying to %s." % (
                        data_file, st.session_state.filename))
                cg.replay(new_steps, st.session_state.raw)  # validate before switching
                st.session_state.steps = new_steps
                st.rerun()
        except Exception as exc:
            st.error("Could not apply pipeline: %s" % exc)
    if not steps:
        st.info("Nothing recorded yet. Load data and use the tools; every step appears here.")
        st.stop()
    fname = st.session_state.filename or "data.csv"
    script = cg.build_script(steps, fname)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("⬇️ helioslab_pipeline.py", script, "helioslab_pipeline.py",
                       type="primary", use_container_width=True)
    c2.download_button("⬇️ requirements.txt", cg.build_requirements(script), "requirements.txt",
                       use_container_width=True)
    c3.download_button("📦 Bundle (.zip with data)", cg.build_bundle(
        steps, fname, st.session_state.raw), "helioslab_bundle.zip", use_container_width=True)
    c4.download_button("🧩 pipeline.json", cg.pipeline_to_json(steps, fname), "pipeline.json",
                       use_container_width=True)
    st.subheader("Steps")
    for k, step in enumerate(steps, 1):
        with st.expander("%d · %s" % (k, step["label"])):
            st.code(cg.step_code(step, k), language="python")
            if k > 1 and st.button("Delete this step and everything after it", key="del%d" % k):
                st.session_state.steps = steps[:k - 1]
                st.rerun()
    st.subheader("Full script (%d lines)" % len(script.splitlines()))
    st.code(script, language="python", line_numbers=True)


# ----------------------------------------------------------------------------

PAGE_SLUGS = {"home": 0, "data": 1, "timeseries": 2, "fit": 3, "iv": 4, "peaks": 5,
              "sensitivity": 6, "figure": 7, "script": 8}


def apply_query_params():
    """Deep links, e.g. ?demo=solar_iv_silicon_cell.csv&page=iv (handled once per session)."""
    if st.session_state.get("qp_done"):
        return
    st.session_state.qp_done = True
    qp = st.query_params
    page = qp.get("page")
    if page in PAGE_SLUGS:
        st.session_state.page = PAGES[PAGE_SLUGS[page]]
    demo = qp.get("demo")
    if demo in SAMPLES:
        raw = (ROOT / "sample_data" / demo).read_bytes()
        load_source(raw, demo)
        s = ing.sniff_text(raw)
        s.pop("notes")
        step = cg.make_step("load_text", filename=demo, **s)
        st.session_state.steps = [step]


def main():
    init_state()
    apply_query_params()
    if st.session_state.get("nav_to"):
        st.session_state.page = st.session_state.pop("nav_to")
    flash = st.session_state.pop("flash", None)
    if flash:
        st.toast(flash)
    sidebar()
    page = st.session_state.page
    {
        PAGES[0]: page_home, PAGES[1]: page_data, PAGES[2]: page_timeseries,
        PAGES[3]: page_fit, PAGES[4]: page_iv, PAGES[5]: page_peaks,
        PAGES[6]: page_sensitivity, PAGES[7]: page_figure, PAGES[8]: page_script,
    }[page]()


main()
