import numpy as np
import pandas as pd
import pytest

from modules import physics_fit as pf

VTH = 1.380649e-23 * 298.15 / 1.602176634e-19


def synthetic_iv(iph=0.152, i0=1e-10, n=1.2, rs=0.3, rsh=500.0, ncells=1, v_max=0.7):
    v = np.linspace(-0.1, v_max, 161)
    return v, pf.single_diode_current(v, iph, i0, n, rs, rsh, ncells * VTH)


def test_single_diode_satisfies_implicit_equation():
    v, i = synthetic_iv()
    resid = 0.152 - 1e-10 * np.expm1((v + i * 0.3) / (1.2 * VTH)) - (v + i * 0.3) / 500 - i
    assert np.max(np.abs(resid)) < 1e-9


@pytest.mark.parametrize("sign", [1, -1])
def test_iv_metrics_either_sign_convention(sign):
    v, i = synthetic_iv()
    res = pf.analyze_iv(v, sign * i * 1e3, "mA", area_cm2=4.0)
    assert res["current_sign_flipped"] == (sign == -1)
    assert res["Isc_A"] == pytest.approx(0.15191, rel=1e-3)
    assert res["Voc_V"] == pytest.approx(0.6516, abs=2e-3)
    # brute force MPP on a dense curve
    vd = np.linspace(0, 0.7, 20001)
    pd_ = vd * pf.single_diode_current(vd, 0.152, 1e-10, 1.2, 0.3, 500, VTH)
    assert res["Pmax_W"] == pytest.approx(pd_.max(), rel=2e-3)
    assert res["FF"] == pytest.approx(pd_.max() / (res["Voc_V"] * res["Isc_A"]), rel=3e-3)
    assert res["efficiency_pct"] == pytest.approx(100 * pd_.max() / (1000 * 4e-4), rel=2e-3)
    assert res["Jsc_mA_cm2"] == pytest.approx(res["Isc_A"] * 1e3 / 4)
    assert res["Rsh_slope_ohm"] == pytest.approx(500, rel=0.05)


def test_iv_handles_unsorted_duplicates_and_density_units():
    v, i = synthetic_iv()
    order = np.random.default_rng(0).permutation(len(v))
    v2 = np.concatenate([v[order], v[:10]])
    j = np.concatenate([i[order], i[:10]]) * 1e3 / 4.0  # mA/cm2
    res = pf.analyze_iv(v2, j, "mA/cm2", area_cm2=4.0)
    assert res["Isc_A"] == pytest.approx(0.15191, rel=1e-3)
    assert res["n_points"] == len(v)


def test_single_diode_fit_recovers_parameters_with_noise():
    v, i = synthetic_iv()
    noisy = i + np.random.default_rng(1).normal(0, 1e-4, i.size)
    res = pf.analyze_iv(v, noisy, "A", area_cm2=4.0, fit_diode=True)
    fit = res["diode_fit"]
    assert fit["success"]
    assert fit["n"] == pytest.approx(1.2, abs=0.08)
    assert fit["Rs_ohm"] == pytest.approx(0.3, rel=0.2)
    assert fit["r2"] > 0.9999


def test_module_iv_with_cells_in_series():
    v, i = synthetic_iv(iph=9.45, i0=3e-10, n=1.1, rs=0.35, rsh=350, ncells=60, v_max=41)
    res = pf.analyze_iv(v, i, "A", fit_diode=True, n_cells=60)
    assert 37 < res["Voc_V"] < 41
    assert res["diode_fit"]["n"] == pytest.approx(1.1, abs=0.05)


def test_iv_rejects_dark_curve():
    v = np.linspace(-0.2, 0.7, 50)
    with pytest.raises(ValueError):
        pf.analyze_iv(v, 1e-12 * np.expm1(v / 0.026), "A")


def test_biexponential_recovers_lifetimes():
    t = np.linspace(0, 120, 600)
    y = 4200 * np.exp(-t / 2.6) + 1400 * np.exp(-t / 21.0) + 12
    y = np.random.default_rng(2).poisson(y).astype(float)
    res = pf.fit_curve(t, y, "biexp_decay")
    assert res["success"]
    assert res["params"]["tau1"] == pytest.approx(2.6, rel=0.05)
    assert res["params"]["tau2"] == pytest.approx(21.0, rel=0.05)
    assert res["params"]["tau1"] < res["params"]["tau2"]
    assert "tau_avg_intensity_weighted" in res["fixed"]


@pytest.mark.parametrize("model,truth,fn", [
    # A is the amplitude at the start of the fit range (x0 = 0.1)
    ("exp_decay", {"A": 50 * np.exp(-0.1 / 7), "tau": 7.0, "c": 2.0},
     lambda x: 50 * np.exp(-x / 7) + 2),
    ("gaussian", {"A": 10.0, "mu": 5.0, "sigma": 0.8, "c": 1.0},
     lambda x: 10 * np.exp(-(x - 5) ** 2 / (2 * 0.64)) + 1),
    ("lorentzian", {"A": 8.0, "x0": 4.0, "gamma": 0.5, "c": 0.0},
     lambda x: 8 * 0.25 / ((x - 4) ** 2 + 0.25)),
    ("power_law", {"a": 3.0, "b": 1.7}, lambda x: 3 * x ** 1.7),
    ("linear", {"m": 2.5, "c": -1.0}, lambda x: 2.5 * x - 1),
])
def test_models_recover_parameters(model, truth, fn):
    x = np.linspace(0.1, 10, 300)
    res = pf.fit_curve(x, fn(x), model)
    assert res["success"], res["message"]
    for k, v in truth.items():
        assert res["params"][k] == pytest.approx(v, rel=1e-3, abs=1e-6)
    assert res["r2"] > 0.999999


def test_polynomial_and_custom_models():
    x = np.linspace(-3, 3, 100)
    res = pf.fit_curve(x, 1 + 2 * x - 0.5 * x ** 3, "polynomial", degree=3)
    assert res["params"]["a3"] == pytest.approx(-0.5)
    res = pf.fit_curve(x, 3 * np.sin(1.3 * x), "custom", expression="a*sin(w*x)",
                       initial={"a": 2, "w": 1.2})
    assert res["params"]["w"] == pytest.approx(1.3)


def test_fit_failures_are_reported_not_raised():
    assert not pf.fit_curve([1, 2], [1, 2], "linear")["success"]
    res = pf.fit_curve([1, 2, 3, 4], [1, 2, 3, 4], "custom", expression="x")
    assert not res["success"] and "no free parameters" in res["message"]
    res = pf.fit_curve([1, 2, 3, 4], [1, 2, 3, 4], "custom", expression="__import__('os')")
    assert not res["success"]


def test_baseline_and_peaks():
    x = np.linspace(500, 900, 801)
    peaks_true = 1000 * np.exp(-(x - 768) ** 2 / (2 * 14 ** 2)) + 300 * np.exp(
        -(x - 650) ** 2 / (2 * 20 ** 2))
    background = 200 + 0.5 * (x - 500)
    df = pd.DataFrame({"x": x[::-1], "y": (peaks_true + background)[::-1]})  # unsorted input
    out = pf.peak_pipeline(df, "x", "y", baseline=True, lam=1e6, p=0.01, prominence=100)
    found = sorted(out["peaks"]["position"])
    assert found == pytest.approx([650, 768], abs=1.0)
    tall = out["peaks"].iloc[0]
    assert tall["fwhm"] == pytest.approx(2.3548 * 14, rel=0.05)
    assert np.max(np.abs(out["baseline"] - background)[:50]) < 30
