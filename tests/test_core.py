from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from modules import ingestion as ing
from modules import plotter as pl
from modules import sensitivity as sens
from modules import timeseries as ts
from modules.safe_expr import ExpressionError, eval_column_expression, evaluate_expression

SAMPLES = Path(__file__).resolve().parents[1] / "sample_data"


# ---- safe expressions -------------------------------------------------------

def test_expressions_evaluate_with_backticks():
    df = pd.DataFrame({"Power (W)": [1.0, 2.0], "a": [3.0, 4.0]})
    out = eval_column_expression(df, "`Power (W)` * 2 + sqrt(a) - pi*0")
    assert np.allclose(out, [2 + np.sqrt(3), 4 + 2])


@pytest.mark.parametrize("bad", [
    "__import__('os').system('ls')", "a.__class__", "a[0]", "open('x')", "lambda: 1",
    "(lambda x: x)(1)", "'text'", "exp(x=1)", "unknown + 1", "",
])
def test_unsafe_or_invalid_expressions_rejected(bad):
    with pytest.raises(ExpressionError):
        evaluate_expression(bad, {"a": np.ones(2)})


def test_huge_power_overflows_quickly_instead_of_hanging():
    with pytest.raises(OverflowError):
        evaluate_expression("9**9**9**9", {})


# ---- ingestion ---------------------------------------------------------------

@pytest.mark.parametrize("name,sep,shape", [
    ("solar_iv_silicon_cell.csv", ",", (161, 2)),
    ("module_iv_60cell.txt", "\t", (120, 3)),
    ("inverter_weather_5min.csv", ",", (4032, 5)),
    ("climate_pv_daily.csv", ",", (365, 7)),
    ("trpl_decay.csv", ";", (500, 2)),
    ("pl_spectrum.csv", ",", (701, 2)),
    ("electrocatalysis_lsv.csv", ",", (201, 3)),
])
def test_sniffer_reads_every_sample(name, sep, shape):
    raw = (SAMPLES / name).read_bytes()
    s = ing.sniff_text(raw)
    assert s["sep"] == sep
    df = ing.read_text_table(ing.text_source(raw), s["sep"], s["skiprows"], s["header"],
                             s["decimal"], s["comment"], s["encoding"])
    df = df.dropna(axis=1, how="all")
    assert df.shape == shape
    assert len(ing.numeric_columns(df)) >= 1


def test_decimal_comma_and_units_row_detected():
    s = ing.sniff_text((SAMPLES / "module_iv_60cell.txt").read_bytes())
    assert s["decimal"] == ","
    assert isinstance(s["skiprows"], list) and 4 in s["skiprows"]


def test_semicolon_decimal_comma_file():
    raw = "Zeit;Leistung\n01.10.2026 10:00;1,5\n01.10.2026 10:05;2,25\n01.10.2026 10:10;3,0\n" \
          "01.10.2026 10:15;2,0\n".encode("cp1252")
    s = ing.sniff_text(raw)
    assert (s["sep"], s["decimal"]) == (";", ",")
    df = ing.read_text_table(ing.text_source(raw), s["sep"], s["skiprows"], s["header"],
                             s["decimal"], None, s["encoding"])
    assert df["Leistung"].sum() == pytest.approx(8.75)
    assert ing.guess_datetime_format(df["Zeit"]) == "%d.%m.%Y %H:%M"


def test_headerless_whitespace_file():
    raw = b"0.0  1.0  2.0\n0.1  1.1  2.1\n0.2  1.2  2.2\n0.3  1.3  2.3\n0.4  1.4  2.4\n"
    s = ing.sniff_text(raw)
    assert s["sep"] == r"\s+" and s["header"] is None


def test_profile_and_metadata():
    raw = (SAMPLES / "solar_iv_silicon_cell.csv").read_bytes()
    assert ing.find_metadata_value(raw, r"area[^:=\n]*[:=]\s*([0-9]+[.,]?[0-9]*)") == 4.0
    df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "y", None]})
    prof = ing.profile(df).set_index("column")
    assert prof.loc["a", "missing"] == 1 and prof.loc["b", "missing"] == 1


# ---- time series ---------------------------------------------------------------

def test_outlier_methods_find_injected_spikes():
    rng = np.random.default_rng(3)
    y = np.sin(np.linspace(0, 20, 2000)) * 5 + rng.normal(0, 0.2, 2000)
    spikes = [100, 700, 1500]
    y[spikes] += 6
    y[50] = np.nan
    for method, thr in [("rolling_zscore", 4.0)]:
        flags = ts.flag_outliers(y, method, thr, window=25)
        assert set(np.where(flags)[0]) == set(spikes)
    flags = ts.flag_outliers(np.r_[np.zeros(100), 50.0], "zscore", 3)
    assert flags[-1] and flags.sum() == 1
    flags = ts.flag_outliers(np.r_[np.arange(100.0), 1000.0], "iqr", 1.5)
    assert flags[-1] and flags.sum() == 1
    assert not ts.flag_outliers(y, "zscore", 3)[50]


def test_correlation_matrix():
    df = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0) ** 3, "c": -np.arange(10.0)})
    assert ts.correlation_matrix(df, ["a", "b", "c"], "spearman").loc["a", "b"] == 1
    assert ts.correlation_matrix(df, ["a", "c"]).loc["a", "c"] == pytest.approx(-1)


# ---- sensitivity -------------------------------------------------------------

def test_break_even_linear_and_quadratic():
    assert sens.break_even_points("a*x - b", "x", 0, 10, {"a": 2.0, "b": 5.0}) == [
        pytest.approx(2.5)]
    roots = sens.break_even_points("x**2 - 4", "x", -5, 5, {})
    assert roots == [pytest.approx(-2), pytest.approx(2)]
    assert sens.break_even_points("x", "x", 0, 1, {}, compare_expression="0.25") == [
        pytest.approx(0.25)]


@pytest.mark.parametrize("name", list(sens.PRESETS))
def test_presets_evaluate_and_have_break_even(name):
    pre = sens.PRESETS[name]
    params = {k: v[0] for k, v in pre["params"].items()}
    table = sens.sweep(pre["expression"], pre["x_name"], np.linspace(*pre["x_range"], 50),
                       params, pre.get("compare_expression"))
    assert np.all(np.isfinite(table["f"]))
    roots = sens.break_even_points(pre["expression"], pre["x_name"], *pre["x_range"], params,
                                   pre.get("compare_expression"))
    assert len(roots) == 1
    base, tor = sens.tornado(pre["expression"], pre["x_name"], roots[0], params, 0.2,
                             pre.get("compare_expression"))
    assert abs(base) < 1e-6 and len(tor) == len(params)


def test_npv_matches_explicit_cash_flow_sum():
    pre = sens.PRESETS["PV system NPV vs electricity price"]
    p = {k: v[0] for k, v in pre["params"].items()}
    price = 0.2
    years = np.arange(1, int(p["years"]) + 1)
    cash = (p["energy_kwh"] * (1 - p["d"]) ** (years - 1) * price - p["opex"]) / (
        1 + p["r"]) ** years
    expected = -p["capex"] + cash.sum()
    got = sens.sweep(pre["expression"], "x", [price], p)["f"].iloc[0]
    assert got == pytest.approx(expected, rel=1e-9)


# ---- plotting -------------------------------------------------------------------

@pytest.mark.parametrize("preset", list(pl.JOURNAL_PRESETS))
def test_journal_presets_have_exact_width(preset):
    df = pd.DataFrame({"x": np.arange(10.0), "y": np.arange(10.0) ** 2, "z": np.arange(10.0)})
    fig = pl.plot_xy_mpl(df, {"x": "x", "y": ["y"], "y2": ["z"], "x_label": "$V_{oc}$ (V)"},
                         preset)
    assert fig.get_size_inches()[0] == pytest.approx(pl.JOURNAL_PRESETS[preset]["width_in"])
    assert pl.figure_bytes(fig, "svg")[:5] in (b"<?xml", b"<svg ")
    plt.close("all")


def test_palettes_are_hex():
    for colors in pl.PALETTES.values():
        assert all(c.startswith("#") and len(c) == 7 for c in colors)
