"""Physics-aware fitting: general curve fits, solar I-V extraction, single-diode
model, and spectroscopy peak / baseline analysis.

Every public function returns plain dicts / DataFrames so results are easy
to show in the UI and to print from a generated script. The functions are
inlined verbatim into exported scripts, so they only use the imports below.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import integrate, interpolate, optimize, signal, sparse, special
from scipy.sparse.linalg import spsolve

from modules.safe_expr import compile_expression, evaluate_expression, free_names

K_BOLTZMANN = 1.380649e-23  # J/K
Q_ELECTRON = 1.602176634e-19  # C

FIT_MODELS = {
    "linear": "y = m·x + c",
    "polynomial": "y = a0 + a1·x + … + an·xⁿ",
    "exp_decay": "y = A·exp(-(x - x0)/τ) + c",
    "biexp_decay": "y = A1·exp(-(x - x0)/τ1) + A2·exp(-(x - x0)/τ2) + c",
    "gaussian": "y = A·exp(-(x - μ)² / (2σ²)) + c",
    "lorentzian": "y = A·γ² / ((x - x0)² + γ²) + c",
    "power_law": "y = a·x^b",
    "custom": "your own expression in x",
}


# ----------------------------------------------------------------------------
# General curve fitting
# ----------------------------------------------------------------------------

def _clean_xy(x, y, x_min=None, x_max=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if x_min is not None:
        mask &= x >= x_min
    if x_max is not None:
        mask &= x <= x_max
    x, y = x[mask], y[mask]
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def _goodness(y, y_model, n_params):
    resid = y - y_model
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    n = len(y)
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - n_params - 1) if n - n_params - 1 > 0 else float("nan")
    return r2, adj, float(np.sqrt(ss_res / n)) if n else float("nan")


def _half_width(x, y, base):
    """Rough FWHM estimate of the tallest feature above ``base``."""
    half = base + (np.max(y) - base) / 2.0
    above = np.where(y >= half)[0]
    if len(above) >= 2:
        return float(x[above[-1]] - x[above[0]]) or float(np.ptp(x) / 10)
    return float(np.ptp(x) / 10) or 1.0


def _exp_model(x, a, tau, c, x0):
    return a * np.exp(-(x - x0) / tau) + c


def _biexp_model(x, a1, tau1, a2, tau2, c, x0):
    return a1 * np.exp(-(x - x0) / tau1) + a2 * np.exp(-(x - x0) / tau2) + c


def _gauss_model(x, a, mu, sigma, c):
    return a * np.exp(-((x - mu) ** 2) / (2.0 * sigma ** 2)) + c


def _lorentz_model(x, a, x0, gamma, c):
    return a * gamma ** 2 / ((x - x0) ** 2 + gamma ** 2) + c


def fit_curve(x, y, model="linear", degree=2, x_min=None, x_max=None,
              expression=None, initial=None):
    """Fit ``model`` to (x, y). Returns a result dict.

    Keys: model, equation, params, stderr, r2, adj_r2, rmse, n_points,
    x_fit, y_fit (smooth curve), residuals, fixed (constants such as x0),
    success, message.
    """
    x, y = _clean_xy(x, y, x_min, x_max)
    out = {"model": model, "equation": FIT_MODELS.get(model, model), "params": {},
           "stderr": {}, "fixed": {}, "success": False, "message": "", "n_points": int(len(x))}
    if len(x) < 3:
        out["message"] = "Need at least 3 valid points to fit."
        return out
    x_fit = np.linspace(x.min(), x.max(), 500)
    initial = dict(initial or {})

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model in ("linear", "polynomial"):
                deg = 1 if model == "linear" else int(degree)
                if len(x) <= deg:
                    raise ValueError("Need more points than the polynomial degree.")
                coefs, cov = np.polyfit(x, y, deg, cov=True)
                names = ["m", "c"] if model == "linear" else ["a%d" % i for i in range(deg, -1, -1)]
                values, errors = coefs, np.sqrt(np.abs(np.diag(cov)))
                y_model, y_curve = np.polyval(coefs, x), np.polyval(coefs, x_fit)
                if model == "polynomial":
                    out["equation"] = "y = " + " + ".join(
                        "a%d·x^%d" % (i, i) if i > 1 else ("a1·x" if i == 1 else "a0")
                        for i in range(deg, -1, -1))

            elif model == "exp_decay":
                x0 = float(x[0])
                c0 = float(np.median(y[-max(3, len(y) // 10):]))
                a0 = float(y[0] - c0) or float(np.ptp(y))
                target = c0 + a0 / np.e
                idx = np.where((y - target) * np.sign(a0) <= 0)[0]
                tau0 = float(x[idx[0]] - x0) if len(idx) and x[idx[0]] > x0 else float(np.ptp(x) / 3)
                p0 = [initial.get("A", a0), initial.get("tau", tau0), initial.get("c", c0)]
                popt, pcov = optimize.curve_fit(lambda t, a, tau, c: _exp_model(t, a, tau, c, x0),
                                                x, y, p0=p0, maxfev=20000)
                names, values = ["A", "tau", "c"], popt
                errors = np.sqrt(np.abs(np.diag(pcov)))
                y_model = _exp_model(x, *popt, x0)
                y_curve = _exp_model(x_fit, *popt, x0)
                out["fixed"]["x0"] = x0

            elif model == "biexp_decay":
                x0 = float(x[0])
                mono = fit_curve(x, y, "exp_decay")
                a, tau, c = (mono["params"].get(k, v) for k, v in
                             (("A", np.ptp(y)), ("tau", np.ptp(x) / 3), ("c", np.min(y))))
                p0 = [initial.get("A1", a * 0.6), initial.get("tau1", tau * 0.3),
                      initial.get("A2", a * 0.4), initial.get("tau2", tau * 2.0),
                      initial.get("c", c)]
                popt, pcov = optimize.curve_fit(
                    lambda t, a1, t1, a2, t2, cc: _biexp_model(t, a1, t1, a2, t2, cc, x0),
                    x, y, p0=p0, maxfev=40000)
                errors = np.sqrt(np.abs(np.diag(pcov)))
                if popt[1] > popt[3]:  # report the fast component first
                    popt = popt[[2, 3, 0, 1, 4]]
                    errors = errors[[2, 3, 0, 1, 4]]
                names, values = ["A1", "tau1", "A2", "tau2", "c"], popt
                y_model = _biexp_model(x, *popt, x0)
                y_curve = _biexp_model(x_fit, *popt, x0)
                out["fixed"]["x0"] = x0
                total = abs(popt[0] * popt[1]) + abs(popt[2] * popt[3])
                if total > 0:
                    out["fixed"]["tau_avg_amplitude_weighted"] = float(
                        (popt[0] * popt[1] + popt[2] * popt[3]) / (popt[0] + popt[2]))
                    out["fixed"]["tau_avg_intensity_weighted"] = float(
                        (popt[0] * popt[1] ** 2 + popt[2] * popt[3] ** 2)
                        / (popt[0] * popt[1] + popt[2] * popt[3]))

            elif model in ("gaussian", "lorentzian"):
                c0 = float(np.min(y))
                a0 = float(np.max(y) - c0)
                mu0 = float(x[np.argmax(y)])
                fwhm = _half_width(x, y, c0)
                if model == "gaussian":
                    p0 = [initial.get("A", a0), initial.get("mu", mu0),
                          initial.get("sigma", fwhm / 2.3548), initial.get("c", c0)]
                    popt, pcov = optimize.curve_fit(_gauss_model, x, y, p0=p0, maxfev=20000)
                    popt[2] = abs(popt[2])
                    names, fn = ["A", "mu", "sigma", "c"], _gauss_model
                    out["fixed"]["FWHM"] = float(2.3548 * popt[2])
                else:
                    p0 = [initial.get("A", a0), initial.get("x0", mu0),
                          initial.get("gamma", fwhm / 2), initial.get("c", c0)]
                    popt, pcov = optimize.curve_fit(_lorentz_model, x, y, p0=p0, maxfev=20000)
                    popt[2] = abs(popt[2])
                    names, fn = ["A", "x0", "gamma", "c"], _lorentz_model
                    out["fixed"]["FWHM"] = float(2 * popt[2])
                values = popt
                errors = np.sqrt(np.abs(np.diag(pcov)))
                y_model, y_curve = fn(x, *popt), fn(x_fit, *popt)

            elif model == "power_law":
                pos = (x > 0) & (y > 0)
                if pos.sum() < 3:
                    raise ValueError("Power-law fit needs at least 3 points with x > 0 and y > 0.")
                b0, loga0 = np.polyfit(np.log(x[pos]), np.log(y[pos]), 1)
                popt, pcov = optimize.curve_fit(lambda t, a, b: a * np.power(t, b), x[pos], y[pos],
                                                p0=[np.exp(loga0), b0], maxfev=20000)
                names, values = ["a", "b"], popt
                errors = np.sqrt(np.abs(np.diag(pcov)))
                x, y = x[pos], y[pos]
                x_fit = np.linspace(x.min(), x.max(), 500)
                y_model, y_curve = popt[0] * x ** popt[1], popt[0] * x_fit ** popt[1]

            elif model == "custom":
                if not expression:
                    raise ValueError("Type a model expression in terms of x.")
                names = free_names(expression, exclude=("x",))
                if not names:
                    raise ValueError("The expression has no free parameters to fit.")
                compile_expression(expression, ["x"] + names)

                def _f(t, *p):
                    variables = {"x": t}
                    variables.update(dict(zip(names, p)))
                    return np.broadcast_to(np.asarray(evaluate_expression(expression, variables),
                                                      dtype=float), np.shape(t))

                p0 = [float(initial.get(n, 1.0)) for n in names]
                popt, pcov = optimize.curve_fit(_f, x, y, p0=p0, maxfev=20000)
                values = popt
                errors = np.sqrt(np.abs(np.diag(pcov)))
                y_model, y_curve = _f(x, *popt), _f(x_fit, *popt)
                out["equation"] = "y = " + expression
            else:
                raise ValueError("Unknown model '%s'." % model)
    except (RuntimeError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
        out["message"] = "Fit did not converge: %s" % exc
        return out

    out["params"] = {n: float(v) for n, v in zip(names, values)}
    out["stderr"] = {n: float(e) for n, e in zip(names, errors)}
    out["r2"], out["adj_r2"], out["rmse"] = _goodness(y, y_model, len(names))
    out["x_fit"], out["y_fit"] = x_fit, np.asarray(y_curve, dtype=float)
    out["x_data"], out["y_data"] = x, y
    out["residuals"] = y - y_model
    out["success"] = bool(np.all(np.isfinite(values)))
    out["message"] = "OK" if out["success"] else "Fit produced non-finite parameters."
    return out


def fit_params_table(result):
    """Fit parameters as a tidy DataFrame (parameter, value, stderr, rel_err_%)."""
    rows = []
    for name, value in result.get("params", {}).items():
        err = result["stderr"].get(name, float("nan"))
        rel = abs(err / value) * 100 if value else float("nan")
        rows.append({"parameter": name, "value": value, "stderr": err, "rel_err_%": rel})
    for name, value in result.get("fixed", {}).items():
        rows.append({"parameter": name + " (derived/fixed)", "value": value,
                     "stderr": float("nan"), "rel_err_%": float("nan")})
    for key in ("r2", "adj_r2", "rmse"):
        if key in result:
            rows.append({"parameter": key, "value": result[key], "stderr": float("nan"),
                         "rel_err_%": float("nan")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Solar I-V analysis
# ----------------------------------------------------------------------------

CURRENT_UNITS = {"A": 1.0, "mA": 1e-3, "uA": 1e-6, "mA/cm2": None}


def _linear_extrapolate(x, y, x_target, n=4):
    n = min(n, len(x))
    slope, intercept = np.polyfit(x[:n], y[:n], 1)
    return slope * x_target + intercept


def single_diode_current(voltage, i_ph, i_0, n, r_s, r_sh, v_th):
    """Explicit single-diode current via the Lambert-W (Wright omega) solution.

    I = Iph - I0·[exp((V + I·Rs)/(n·Vth)) - 1] - (V + I·Rs)/Rsh
    ``v_th`` is Ns·k·T/q (thermal voltage times cells in series).
    """
    v = np.asarray(voltage, dtype=float)
    nvt = n * v_th
    if r_s < 1e-9:
        return i_ph - i_0 * np.expm1(v / nvt) - v / r_sh
    log_arg = (np.log(r_s * i_0 * r_sh / (nvt * (r_s + r_sh)))
               + r_sh * (r_s * i_ph + r_s * i_0 + v) / (nvt * (r_s + r_sh)))
    w = np.real(special.wrightomega(log_arg))
    return (r_sh * (i_ph + i_0) - v) / (r_s + r_sh) - (nvt / r_s) * w


def fit_single_diode(voltage, current, isc, voc, rs_guess=None, rsh_guess=None,
                     temperature_c=25.0, n_cells=1):
    """Least-squares single-diode fit. Returns dict with Iph, I0, n, Rs, Rsh, rmse, r2."""
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(current, dtype=float)
    keep = v <= voc * 1.08
    v, i = v[keep], i[keep]
    v_th = n_cells * K_BOLTZMANN * (temperature_c + 273.15) / Q_ELECTRON
    rs0 = float(np.clip(rs_guess if rs_guess and np.isfinite(rs_guess) else 0.01 * voc / isc,
                        1e-4 * voc / isc, 0.5 * voc / isc))
    rsh0 = float(np.clip(rsh_guess if rsh_guess and np.isfinite(rsh_guess) else 100 * voc / isc,
                         2 * voc / isc, 1e5 * voc / isc))

    def residuals(p):
        i_ph, log_i0, n, log_rs, log_rsh = p
        model = single_diode_current(v, i_ph, 10 ** log_i0, n, 10 ** log_rs, 10 ** log_rsh, v_th)
        return (model - i) / isc

    lower = [0.8 * isc, -25.0, 0.7, np.log10(1e-6 * voc / isc), np.log10(0.5 * voc / isc)]
    upper = [1.3 * isc, np.log10(isc), 4.0, np.log10(voc / isc), np.log10(1e7 * voc / isc)]
    best = None
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for n0 in (1.0, 1.4, 2.0):
            i00 = isc / np.expm1(voc / (n0 * v_th))
            p0 = np.clip([isc, np.log10(max(i00, 1e-24)), n0, np.log10(rs0), np.log10(rsh0)],
                         np.array(lower) + 1e-9, np.array(upper) - 1e-9)
            try:
                res = optimize.least_squares(residuals, p0, bounds=(lower, upper),
                                             x_scale="jac", max_nfev=4000)
            except (ValueError, FloatingPointError):
                continue
            if np.all(np.isfinite(res.fun)) and (best is None or res.cost < best.cost):
                best = res
    if best is None:
        return {"success": False, "message": "Single-diode fit failed."}
    i_ph, log_i0, n, log_rs, log_rsh = best.x
    model = single_diode_current(v, i_ph, 10 ** log_i0, n, 10 ** log_rs, 10 ** log_rsh, v_th)
    ss_res = float(np.sum((i - model) ** 2))
    ss_tot = float(np.sum((i - i.mean()) ** 2))
    v_fit = np.linspace(v.min(), v.max(), 400)
    return {
        "success": bool(best.success), "message": str(best.message),
        "Iph_A": float(i_ph), "I0_A": float(10 ** log_i0), "n": float(n),
        "Rs_ohm": float(10 ** log_rs), "Rsh_ohm": float(10 ** log_rsh),
        "Vth_V": float(v_th), "rmse_A": float(np.sqrt(ss_res / len(i))),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "v_fit": v_fit,
        "i_fit": single_diode_current(v_fit, i_ph, 10 ** log_i0, n, 10 ** log_rs,
                                      10 ** log_rsh, v_th),
    }


def analyze_iv(voltage, current, current_unit="A", area_cm2=None, irradiance_w_m2=1000.0,
               temperature_c=25.0, n_cells=1, fit_diode=False):
    """Extract solar-cell figures of merit from an illuminated I-V sweep.

    Handles either sign convention (photocurrent positive or negative),
    unsorted sweeps and duplicate voltages. Returns a dict with Voc, Isc,
    Vmp, Imp, Pmax, FF, efficiency, Jsc, Rs/Rsh slope estimates, the cleaned
    curve and, optionally, a single-diode fit.
    """
    v = np.asarray(voltage, dtype=float)
    i = np.asarray(current, dtype=float)
    ok = np.isfinite(v) & np.isfinite(i)
    v, i = v[ok], i[ok]
    warn = []
    if len(v) < 5:
        raise ValueError("Need at least 5 valid I-V points.")

    if current_unit == "mA/cm2":
        if not area_cm2:
            raise ValueError("A current density in mA/cm² needs the cell area.")
        i = i * 1e-3 * area_cm2
    else:
        i = i * CURRENT_UNITS.get(current_unit, 1.0)

    # Sort and average repeated voltages (forward+reverse sweeps, plateaus).
    frame = pd.DataFrame({"v": v, "i": i}).groupby("v", as_index=False)["i"].mean()
    v, i = frame["v"].to_numpy(), frame["i"].to_numpy()

    if v.min() <= 0 <= v.max():
        isc_raw = float(np.interp(0.0, v, i))
    else:
        isc_raw = float(_linear_extrapolate(v, i, 0.0))
        warn.append("Sweep does not include V = 0; Isc was extrapolated.")
    flipped = isc_raw < 0
    if flipped:
        i = -i
        isc_raw = -isc_raw
    isc = isc_raw
    if isc <= 1e-4 * float(np.max(np.abs(i))):
        raise ValueError("No photocurrent found at V = 0. Is this an illuminated curve?")

    crossing = np.where((i[:-1] > 0) & (i[1:] <= 0) & (v[1:] > 0))[0]
    if len(crossing):
        k = crossing[0]
        voc = float(v[k] - i[k] * (v[k + 1] - v[k]) / (i[k + 1] - i[k]))
    else:
        tail = slice(max(0, len(v) - 4), len(v))
        slope, intercept = np.polyfit(i[tail], v[tail], 1)
        voc = float(intercept)
        warn.append("Current never crosses zero; Voc was extrapolated from the last points.")

    mask = (v >= 0) & (v <= voc)
    vv = np.concatenate(([0.0], v[mask], [voc]))
    ii = np.concatenate(([isc], i[mask], [0.0]))
    vv, idx = np.unique(vv, return_index=True)
    ii = ii[idx]
    grid = np.linspace(0, voc, 4000)
    i_grid = interpolate.PchipInterpolator(vv, ii)(grid) if len(vv) >= 3 else np.interp(grid, vv, ii)
    p_grid = grid * i_grid
    k = int(np.argmax(p_grid))
    vmp, imp, pmax = float(grid[k]), float(i_grid[k]), float(p_grid[k])
    ff = pmax / (voc * isc) if voc > 0 else float("nan")

    def _local_slope(center, n=5):
        order = np.argsort(np.abs(v - center))[:max(3, min(n, len(v)))]
        if np.ptp(v[order]) == 0:
            return float("nan")
        return float(np.polyfit(v[order], i[order], 1)[0])  # dI/dV

    s_oc, s_sc = _local_slope(voc), _local_slope(0.0)
    rs = -1.0 / s_oc if s_oc < 0 else float("nan")
    rsh = -1.0 / s_sc if s_sc < 0 else float("inf")

    result = {
        "Voc_V": voc, "Isc_A": isc, "Vmp_V": vmp, "Imp_A": imp, "Pmax_W": pmax,
        "FF": ff, "Rs_slope_ohm": rs, "Rsh_slope_ohm": rsh,
        "current_sign_flipped": bool(flipped), "n_points": int(len(v)),
        "voltage": v, "current_A": i, "power_W": v * i, "warnings": warn,
    }
    if area_cm2:
        result["Jsc_mA_cm2"] = isc * 1e3 / area_cm2
        if irradiance_w_m2:
            result["efficiency_pct"] = 100.0 * pmax / (irradiance_w_m2 * area_cm2 * 1e-4)
    if fit_diode:
        result["diode_fit"] = fit_single_diode(v, i, isc, voc, rs, rsh, temperature_c, n_cells)
    return result


def iv_summary_table(result):
    """Figures of merit as a two-column DataFrame for display / CSV export."""
    labels = [
        ("Voc_V", "Open-circuit voltage Voc (V)"), ("Isc_A", "Short-circuit current Isc (A)"),
        ("Jsc_mA_cm2", "Short-circuit current density Jsc (mA/cm²)"),
        ("Vmp_V", "Voltage at MPP Vmp (V)"), ("Imp_A", "Current at MPP Imp (A)"),
        ("Pmax_W", "Maximum power Pmax (W)"), ("FF", "Fill factor FF"),
        ("efficiency_pct", "Efficiency η (%)"), ("Rs_slope_ohm", "Rs from slope at Voc (Ω)"),
        ("Rsh_slope_ohm", "Rsh from slope at Isc (Ω)"),
    ]
    rows = [{"quantity": label, "value": result[key]} for key, label in labels if key in result]
    fit = result.get("diode_fit") or {}
    if fit.get("success"):
        for key, label in [("Iph_A", "Diode fit: Iph (A)"), ("I0_A", "Diode fit: I0 (A)"),
                           ("n", "Diode fit: ideality n"), ("Rs_ohm", "Diode fit: Rs (Ω)"),
                           ("Rsh_ohm", "Diode fit: Rsh (Ω)"), ("r2", "Diode fit: R²")]:
            rows.append({"quantity": label, "value": fit[key]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Spectroscopy: baseline and peaks
# ----------------------------------------------------------------------------

def als_baseline(y, lam=1e5, p=0.01, n_iter=10):
    """Asymmetric least squares baseline (Eilers & Boelens, 2005).

    ``lam`` sets smoothness (1e2 – 1e9), ``p`` the asymmetry (0.001 – 0.1).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3:
        return y.copy()
    d = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    penalty = lam * d.dot(d.transpose())
    w = np.ones(n)
    z = y
    for _ in range(int(n_iter)):
        weights = sparse.diags(w, 0)
        z = spsolve((weights + penalty).tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return np.asarray(z)


def peak_pipeline(df, x_column, y_column, baseline=True, lam=1e5, p=0.01, smooth_window=0,
                  prominence=None, distance=None):
    """Sort a spectrum by x, optionally smooth and subtract an ALS baseline, find peaks.

    Returns dict with x, raw, baseline (or None), signal (corrected) and peaks.
    """
    spec = df[[x_column, y_column]].apply(pd.to_numeric, errors="coerce").dropna()
    spec = spec.sort_values(x_column)
    x = spec[x_column].to_numpy(dtype=float)
    raw = spec[y_column].to_numpy(dtype=float)
    y = raw.copy()
    if smooth_window and smooth_window >= 5:
        w = int(smooth_window) | 1  # odd window
        if w < len(y):
            y = signal.savgol_filter(y, w, 3)
    base = als_baseline(y, lam=lam, p=p) if baseline else None
    corrected = y - base if base is not None else y
    peaks = find_spectrum_peaks(x, corrected, prominence=prominence, distance=distance)
    return {"x": x, "raw": raw, "baseline": base, "signal": corrected, "peaks": peaks}


def find_spectrum_peaks(x, y, prominence=None, distance=None, height=None, rel_height=0.5):
    """Find peaks and report position, height, prominence, FWHM and area.

    ``prominence`` defaults to 5% of the signal range. ``distance`` is in
    samples. Widths and areas are converted to x units.
    """
    x, y = _clean_xy(x, y)
    if len(x) < 5:
        return pd.DataFrame(columns=["position", "height", "prominence", "fwhm", "area",
                                     "left", "right"])
    if prominence is None:
        prominence = 0.05 * float(np.ptp(y))
    kwargs = {"prominence": prominence}
    if distance:
        kwargs["distance"] = max(1, int(distance))
    if height is not None:
        kwargs["height"] = height
    peaks, props = signal.find_peaks(y, **kwargs)
    if len(peaks) == 0:
        return pd.DataFrame(columns=["position", "height", "prominence", "fwhm", "area",
                                     "left", "right"])
    widths, _, left_ips, right_ips = signal.peak_widths(y, peaks, rel_height=rel_height)
    index = np.arange(len(x))
    left_x = np.interp(left_ips, index, x)
    right_x = np.interp(right_ips, index, x)
    areas = []
    for lo, hi in zip(left_x, right_x):
        seg = (x >= lo) & (x <= hi)
        areas.append(float(integrate.trapezoid(y[seg], x[seg])) if seg.sum() > 1 else float("nan"))
    return pd.DataFrame({
        "position": x[peaks], "height": y[peaks], "prominence": props["prominences"],
        "fwhm": right_x - left_x, "area": areas, "left": left_x, "right": right_x,
    }).sort_values("height", ascending=False).reset_index(drop=True)
