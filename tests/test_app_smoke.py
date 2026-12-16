"""Smoke-test every page of the Streamlit app with each demo dataset."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["🏠 Home", "📥 Data & Cleaning", "📈 Time Series & Anomalies", "🧮 Curve Fitting",
         "☀️ Solar I-V Analyzer", "🔬 Peaks & Spectroscopy", "🎚️ Sensitivity Sandbox",
         "🖼️ Figure Studio", "🧾 Reproducible Script"]
PAGE_FOR = {
    "solar_iv_silicon_cell.csv": ["☀️ Solar I-V Analyzer", "🖼️ Figure Studio"],
    "module_iv_60cell.txt": ["☀️ Solar I-V Analyzer"],
    "inverter_weather_5min.csv": ["📈 Time Series & Anomalies", "📥 Data & Cleaning"],
    "trpl_decay.csv": ["🧮 Curve Fitting"],
    "pl_spectrum.csv": ["🔬 Peaks & Spectroscopy"],
    "climate_pv_daily.csv": ["📈 Time Series & Anomalies"],
    "electrocatalysis_lsv.csv": ["🧮 Curve Fitting", "🖼️ Figure Studio"],
}


def _run(at):
    at.run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_every_page_without_data():
    at = _run(AppTest.from_file(APP))
    for page in PAGES:
        at.sidebar.radio[0].set_value(page)
        _run(at)


@pytest.mark.parametrize("sample", sorted(PAGE_FOR))
def test_demo_datasets_on_their_pages(sample):
    at = _run(AppTest.from_file(APP))
    at.sidebar.radio[0].set_value("📥 Data & Cleaning")
    _run(at)
    at.selectbox[0].set_value(sample)
    next(b for b in at.button if b.label == "Load demo").click()
    _run(at)
    assert at.session_state.filename == sample
    assert at.session_state.df is not None and len(at.session_state.df) > 0
    for page in PAGE_FOR[sample] + ["🧾 Reproducible Script"]:
        at.sidebar.radio[0].set_value(page)
        _run(at)


def test_iv_page_reports_figures_of_merit():
    at = _run(AppTest.from_file(APP))
    next(b for b in at.button if "Silicon cell" in b.label).click()
    _run(at)
    assert at.session_state.page == "☀️ Solar I-V Analyzer"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Voc"].startswith("0.65")
    assert "Efficiency η" in metrics and metrics["Efficiency η"] != "–"
    next(b for b in at.button if "Add I-V analysis" in b.label).click()
    _run(at)
    assert at.session_state.steps[-1]["op"] == "iv_analysis"


def test_cleaning_workflow_through_the_ui(tmp_path):
    at = _run(AppTest.from_file(APP))
    at.sidebar.radio[0].set_value("📥 Data & Cleaning")
    _run(at)
    at.selectbox[0].set_value("inverter_weather_5min.csv")
    next(b for b in at.button if b.label == "Load demo").click()
    _run(at)
    # One-click suggestion: parse the dd/mm/yyyy timestamps
    next(b for b in at.button if b.label.startswith("Parse 'Timestamp'")).click()
    _run(at)
    assert at.session_state.steps[-1]["params"]["format"] == "%d/%m/%Y %H:%M"
    # Interpolate gaps (form defaults to the columns with missing values)
    next(b for b in at.button if b.label == "Interpolate").click()
    _run(at)
    assert at.session_state.steps[-1]["op"] == "interpolate_na"
    # Remove outliers on the anomaly page
    at.sidebar.radio[0].set_value("📈 Time Series & Anomalies")
    _run(at)
    next(b for b in at.button if "Remove flagged" in b.label).click()
    _run(at)
    ops = [s["op"] for s in at.session_state.steps]
    assert ops[-2:] == ["flag_outliers", "remove_flagged"]
    assert len(at.session_state.df) < 4032
    # The exported script reproduces the app's table
    from modules import code_gen as cg
    steps = at.session_state.steps
    script = cg.build_script(steps, "inverter_weather_5min.csv")
    (tmp_path / "s.py").write_text(script)
    raw = (Path(APP).parent / "sample_data" / "inverter_weather_5min.csv").read_bytes()
    (tmp_path / "inverter_weather_5min.csv").write_bytes(raw)
    import subprocess
    import sys
    subprocess.run([sys.executable, "-I", "s.py"], cwd=tmp_path, check=True, capture_output=True)
    out = (tmp_path / "helioslab_outputs" / "cleaned_data.csv").read_text()
    assert out == at.session_state.df.to_csv(index=False)
