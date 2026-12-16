"""The core promise: exported scripts reproduce exactly what the app did."""

import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules import code_gen as cg
from modules import ingestion as ing
from modules import physics_fit as pf

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"
OKABE = "Okabe-Ito (colourblind-safe)"


def load_step(name):
    raw = (SAMPLES / name).read_bytes()
    s = ing.sniff_text(raw)
    s.pop("notes")
    return raw, cg.make_step("load_text", filename=name, **s)


def run_script(tmp_path, steps, raw, data_name):
    script = cg.build_script(steps, data_name)
    assert "from modules" not in script and "import modules" not in script
    compile(script, "helioslab_pipeline.py", "exec")
    (tmp_path / "helioslab_pipeline.py").write_text(script)
    (tmp_path / data_name).write_bytes(raw)
    proc = subprocess.run([sys.executable, "-I", "helioslab_pipeline.py"], cwd=tmp_path,
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-4000:]
    return tmp_path / "helioslab_outputs", proc.stdout, script


def assert_same_table(out_dir, df):
    assert (out_dir / "cleaned_data.csv").read_text() == df.to_csv(index=False)


def test_inverter_cleaning_pipeline_is_byte_identical(tmp_path):
    raw, load = load_step("inverter_weather_5min.csv")
    P, A, M = "POA Irradiance (W/m2)", "AC Power (kW)", "Module Temp (C)"
    steps = [
        load,
        cg.make_step("parse_datetime", column="Timestamp", format="%d/%m/%Y %H:%M", dayfirst=True),
        cg.make_step("drop_duplicates", columns=None),
        cg.make_step("sort", column="Timestamp", ascending=True),
        cg.make_step("interpolate_na", columns=[A], method="time", time_column="Timestamp"),
        cg.make_step("interpolate_na", columns=[P], method="linear"),
        cg.make_step("fill_na", columns=[M], value=25.0),
        cg.make_step("filter_time", column="Timestamp", start="2026-10-02", end="2026-10-12"),
        cg.make_step("add_formula", new_column="PR", expression="`%s`/(10*`%s`/1000)" % (A, P)),
        cg.make_step("query_rows", expression="`%s` > 50" % P),
        cg.make_step("filter_range", column="PR", min=0.0, max=2.0),
        cg.make_step("flag_outliers", column=A, method="rolling_zscore", threshold=3.0,
                     window=25, new_column="spike"),
        cg.make_step("anomaly_report", column=A, method="iqr", threshold=1.5, window=25,
                     time_column="Timestamp", preset="IEEE double column", palette=OKABE),
        cg.make_step("remove_flagged", flag_column="spike"),
        cg.make_step("rolling", column=A, window=6, stat="median", center=True,
                     new_column="P_roll"),
        cg.make_step("normalize", column="P_roll", method="minmax", new_column="P_norm"),
        cg.make_step("rename_columns", mapping={M: "Tmod"}),
        cg.make_step("drop_columns", columns=["Ambient Temp (C)"]),
        cg.make_step("resample", time_column="Timestamp", rule="h", agg="mean"),
        cg.make_step("drop_na", columns=None, how="any"),
        cg.make_step("correlation", columns=[P, A, "Tmod"], method="spearman",
                     preset="IEEE single column"),
        cg.make_step("figure", title="power", spec={"x": "Timestamp", "y": [A], "y2": [P],
                                                    "kind": "line"},
                     preset="Nature double column", palette=OKABE, formats=["png", "pdf"]),
    ]
    df = cg.replay(steps, raw)
    assert len(df) > 50
    out, stdout, _ = run_script(tmp_path, steps, raw, "inverter_weather_5min.csv")
    assert_same_table(out, df)
    for f in ["step13_anomalies.png", "step13_anomalies_flagged.csv", "step21_correlation.svg",
              "step22_figure.pdf"]:
        assert (out / f).exists(), f


def test_iv_analysis_script_matches_app(tmp_path):
    raw, load = load_step("solar_iv_silicon_cell.csv")
    params = dict(v_column="Voltage (V)", i_column="Current (mA)", current_unit="mA",
                  area_cm2=4.0, irradiance_w_m2=1000.0, temperature_c=25.0, n_cells=1,
                  fit_diode=True, current_scale=1000.0, current_label="Current $I$ (mA)",
                  power_label="Power $P$ (mW)", preset="IEEE single column", palette=OKABE)
    steps = [load, cg.make_step("iv_analysis", **params)]
    df = cg.replay(steps, raw)
    app = pf.iv_summary_table(pf.analyze_iv(df["Voltage (V)"], df["Current (mA)"], "mA", 4.0,
                                            1000.0, 25.0, 1, True))
    out, stdout, _ = run_script(tmp_path, steps, raw, "solar_iv_silicon_cell.csv")
    script_table = pd.read_csv(out / "step02_iv_metrics.csv")
    assert list(script_table["quantity"]) == list(app["quantity"])
    assert np.allclose(script_table["value"], app["value"], rtol=1e-9)
    assert (out / "step02_iv.png").exists() and "Fill factor" in stdout


def test_module_txt_with_units_row_and_decimal_comma(tmp_path):
    raw, load = load_step("module_iv_60cell.txt")
    steps = [load, cg.make_step("iv_analysis", v_column="Voltage", i_column="Current",
                                current_unit="A", area_cm2=16000.0, irradiance_w_m2=1000.0,
                                temperature_c=25.0, n_cells=60, fit_diode=False,
                                current_scale=1.0, current_label="I (A)", power_label="P (W)",
                                preset="Presentation 16:9", palette=OKABE)]
    df = cg.replay(steps, raw)
    assert df["Voltage"].dtype.kind == "f"
    out, _, _ = run_script(tmp_path, steps, raw, "module_iv_60cell.txt")
    assert_same_table(out, df)


def test_spectroscopy_pipeline(tmp_path):
    raw, load = load_step("pl_spectrum.csv")
    x, y = "Wavelength (nm)", "Intensity (counts)"
    steps = [
        load,
        cg.make_step("sort", column=x, ascending=True),
        cg.make_step("savgol", column=y, window=11, polyorder=3, new_column="smooth"),
        cg.make_step("baseline_subtract", column="smooth", lam=1e6, p=0.01,
                     new_column="corrected"),
        cg.make_step("peak_analysis", x_column=x, y_column=y, baseline=True, lam=1e6, p=0.01,
                     smooth_window=11, prominence=150.0, distance=5,
                     preset="ACS single column", palette=OKABE),
        cg.make_step("curve_fit", x_column=x, y_column="corrected", model="gaussian", degree=2,
                     x_min=740.0, x_max=800.0, expression=None, initial={}, logy=False,
                     preset="IEEE single column", palette=OKABE),
        cg.make_step("curve_fit", x_column=x, y_column="corrected", model="custom", degree=2,
                     x_min=740.0, x_max=800.0, expression="a*exp(-(x-m)**2/(2*s**2))",
                     initial={"a": 1500, "m": 765, "s": 10}, logy=False,
                     preset="IEEE single column", palette=OKABE),
    ]
    df = cg.replay(steps, raw)
    out, _, script = run_script(tmp_path, steps, raw, "pl_spectrum.csv")
    assert_same_table(out, df)
    peaks = pd.read_csv(out / "step05_peaks_peaks.csv")
    assert sorted(peaks["position"]) == pytest.approx([705, 768], abs=4)
    g = pd.read_csv(out / "step06_fit_params.csv").set_index("parameter")["value"]
    assert g["mu"] == pytest.approx(768, abs=1.0)
    assert "def evaluate_expression" in script  # custom model pulls in the safe evaluator


def test_trpl_fit_and_sensitivity(tmp_path):
    raw, load = load_step("trpl_decay.csv")
    from modules.sensitivity import PRESETS
    pre = PRESETS["Second-life PV module: reuse vs recycle"]
    pre_params = {k: v[0] for k, v in pre["params"].items()}
    steps = [
        load,
        cg.make_step("filter_range", column="time_ns", min=0.0, max=None),
        cg.make_step("curve_fit", x_column="time_ns", y_column="counts", model="biexp_decay",
                     degree=2, x_min=0.0, x_max=120.0, expression=None, initial={}, logy=True,
                     preset="Nature single column", palette=OKABE, formats=["svg"]),
        cg.make_step("sensitivity", title="reuse", expression=pre["expression"], x_name="x",
                     x_min=0.4, x_max=1.0, compare_expression=None, params=pre_params,
                     x_label="SOH", y_label="advantage", compare_label="0",
                     preset="IEEE single column", palette=OKABE),
    ]
    df = cg.replay(steps, raw)
    out, stdout, _ = run_script(tmp_path, steps, raw, "trpl_decay.csv")
    assert_same_table(out, df)
    fit = pd.read_csv(out / "step03_fit_params.csv").set_index("parameter")["value"]
    assert fit["tau1"] == pytest.approx(2.6, rel=0.1)
    assert fit["tau2"] == pytest.approx(21, rel=0.1)
    assert "Break-even x: [0." in stdout


def test_excel_load(tmp_path):
    df0 = pd.DataFrame({"V": np.linspace(0, 0.6, 20), "I": np.linspace(0.03, 0, 20)})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xw:
        pd.DataFrame({"note": ["meta"]}).to_excel(xw, sheet_name="info", index=False)
        df0.to_excel(xw, sheet_name="sweep", index=False)
    raw = buf.getvalue()
    steps = [cg.make_step("load_excel", filename="cell.xlsx", sheet="sweep", skiprows=0,
                          header=0)]
    df = cg.replay(steps, raw)
    assert df.shape == (20, 2)
    out, _, script = run_script(tmp_path, steps, raw, "cell.xlsx")
    assert_same_table(out, df)
    assert "openpyxl" in cg.build_requirements(script)


def test_missing_values_block_savgol():
    raw, load = load_step("inverter_weather_5min.csv")
    df = cg.replay([load], raw)
    with pytest.raises(ValueError, match="missing values"):
        cg.apply_step(df, cg.make_step("savgol", column="AC Power (kW)", window=11, polyorder=3,
                                       new_column="s"))


def test_params_are_native_and_json_round_trips():
    step = cg.make_step("filter_range", column="a", min=np.float64(1.5), max=np.int64(3))
    assert type(step["params"]["min"]) is float and type(step["params"]["max"]) is int
    assert "np.float64" not in cg.step_code(step)
    raw, load = load_step("pl_spectrum.csv")
    steps = [load, step]
    text = cg.pipeline_to_json(steps, "pl_spectrum.csv")
    back, name = cg.pipeline_from_json(text)
    assert name == "pl_spectrum.csv"
    assert [s["params"] for s in back] == [s["params"] for s in steps]


def test_bundle_contains_everything():
    raw, load = load_step("pl_spectrum.csv")
    data = cg.build_bundle([load], "pl_spectrum.csv", raw)
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert names == {"helioslab_pipeline.py", "requirements.txt", "pipeline.json", "README.txt",
                     "pl_spectrum.csv"}


def test_minimal_script_has_minimal_imports():
    raw, load = load_step("pl_spectrum.csv")
    script = cg.build_script([load], "pl_spectrum.csv")
    assert "matplotlib" not in script and "scipy" not in script
    assert cg.build_requirements(script) == "numpy>=1.24\npandas>=2.0\n"
