"""What-if sensitivity & threshold explorer.

A model is an expression ``f(x; params)``. The user sweeps ``x``, moves
parameter sliders, and HeliosLab finds break-even points (where f crosses
zero, or where it crosses a second expression ``g``). A tornado analysis
shows which parameter moves the output most.

Functions are inlined verbatim into generated scripts.
"""

import numpy as np
import pandas as pd
from scipy import optimize

from modules.safe_expr import evaluate_expression

# Each preset: expression, sweep variable, its range, parameters
# (default, min, max, step, unit) and optional comparison expression.
PRESETS = {
    "PV system NPV vs electricity price": {
        "description": "Net present value of a PV system over its lifetime with annual "
                       "degradation. Break-even marks the tariff where the project pays off.",
        "expression": "-capex + energy_kwh*x/(1+r) * (1 - ((1-d)/(1+r))**years)"
                      " / (1 - (1-d)/(1+r)) - opex*(1 - (1+r)**(-years))/r",
        "x_name": "x", "x_label": "Electricity price ($/kWh)", "y_label": "NPV ($)",
        "x_range": [0.02, 0.40],
        "params": {
            "capex": [12000.0, 2000.0, 40000.0, 500.0, "$"],
            "energy_kwh": [14000.0, 2000.0, 40000.0, 500.0, "kWh/yr"],
            "opex": [150.0, 0.0, 1000.0, 10.0, "$/yr"],
            "r": [0.06, 0.005, 0.15, 0.005, "discount rate"],
            "d": [0.005, 0.0, 0.02, 0.001, "degradation /yr"],
            "years": [25.0, 5.0, 40.0, 1.0, "yr"],
        },
    },
    "LCOE vs capital cost": {
        "description": "Levelised cost of electricity using a capital recovery factor and the "
                       "lifetime-average degraded yield. Compare against a grid tariff.",
        "expression": "(x*kw*(r*(1+r)**years/((1+r)**years-1)) + opex)"
                      " / (kw*yield_kwh_per_kw*(1 - d*(years-1)/2))",
        "x_name": "x", "x_label": "Installed cost ($/kW)", "y_label": "LCOE ($/kWh)",
        "x_range": [500.0, 3000.0],
        "compare_expression": "tariff",
        "params": {
            "kw": [10.0, 1.0, 100.0, 1.0, "kW"],
            "yield_kwh_per_kw": [1450.0, 800.0, 2200.0, 10.0, "kWh/kW/yr"],
            "opex": [150.0, 0.0, 2000.0, 10.0, "$/yr"],
            "r": [0.06, 0.01, 0.15, 0.005, "discount rate"],
            "d": [0.005, 0.0, 0.02, 0.001, "degradation /yr"],
            "years": [25.0, 5.0, 40.0, 1.0, "yr"],
            "tariff": [0.12, 0.02, 0.40, 0.01, "$/kWh"],
        },
    },
    "Second-life PV module: reuse vs recycle": {
        "description": "Net benefit of reusing a retired module instead of recycling it, as a "
                       "function of its remaining capacity (state of health). Positive = reuse "
                       "wins. Break-even is the minimum health worth testing and refurbishing.",
        "expression": "(x*rated_w*resale_per_w - test_cost - refurb_cost - transport)"
                      " - (material_value - recycle_fee)",
        "x_name": "x", "x_label": "Remaining capacity (fraction of rated)",
        "y_label": "Reuse advantage ($/module)", "x_range": [0.4, 1.0],
        "params": {
            "rated_w": [300.0, 100.0, 600.0, 10.0, "W"],
            "resale_per_w": [0.12, 0.01, 0.40, 0.01, "$/W"],
            "test_cost": [8.0, 0.0, 30.0, 0.5, "$"],
            "refurb_cost": [12.0, 0.0, 40.0, 0.5, "$"],
            "transport": [6.0, 0.0, 20.0, 0.5, "$"],
            "material_value": [3.0, 0.0, 20.0, 0.5, "$"],
            "recycle_fee": [10.0, 0.0, 30.0, 0.5, "$"],
        },
    },
    "Carbon payback time vs grid intensity": {
        "description": "Years for a PV system to repay its embodied emissions by displacing "
                       "grid electricity. Break-even is the grid intensity above which the "
                       "system pays back within your target.",
        "expression": "embodied_kg_per_kw*kw / (kw*yield_kwh_per_kw*x)",
        "x_name": "x", "x_label": "Grid carbon intensity (kgCO₂/kWh)",
        "y_label": "Carbon payback (years)", "x_range": [0.05, 1.0],
        "compare_expression": "target_years",
        "params": {
            "embodied_kg_per_kw": [1200.0, 300.0, 3000.0, 50.0, "kgCO₂e/kW"],
            "kw": [10.0, 1.0, 100.0, 1.0, "kW"],
            "yield_kwh_per_kw": [1450.0, 800.0, 2200.0, 10.0, "kWh/kW/yr"],
            "target_years": [3.0, 0.5, 15.0, 0.5, "yr"],
        },
    },
}


def sweep(expression, x_name, x_values, params, compare_expression=None):
    """Evaluate f (and optional g) over ``x_values``. Returns a DataFrame x, f[, g, diff]."""
    x = np.asarray(x_values, dtype=float)
    variables = dict(params)
    variables[x_name] = x
    f = np.broadcast_to(np.asarray(evaluate_expression(expression, variables), dtype=float),
                        x.shape)
    out = pd.DataFrame({x_name: x, "f": f})
    if compare_expression:
        g = np.broadcast_to(np.asarray(evaluate_expression(compare_expression, variables),
                                       dtype=float), x.shape)
        out["g"] = g
        out["diff"] = f - g
    return out


def break_even_points(expression, x_name, x_min, x_max, params, compare_expression=None,
                      n_scan=2000):
    """All x in [x_min, x_max] where f(x) = 0, or f(x) = g(x) if ``compare_expression``."""
    def h(xv):
        variables = dict(params)
        variables[x_name] = xv
        val = float(np.asarray(evaluate_expression(expression, variables), dtype=float))
        if compare_expression:
            val -= float(np.asarray(evaluate_expression(compare_expression, variables),
                                    dtype=float))
        return val

    grid = np.linspace(x_min, x_max, n_scan)
    vals = np.array([h(g) for g in grid])
    roots = []
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if fa == 0:
            roots.append(float(a))
        elif fa * fb < 0:
            roots.append(float(optimize.brentq(h, a, b)))
    return sorted(set(round(r, 12) for r in roots))


def tornado(expression, x_name, x_value, params, swing=0.2, compare_expression=None):
    """Output change when each parameter moves ±``swing`` (fraction) around its base value."""
    def evaluate(p):
        variables = dict(p)
        variables[x_name] = x_value
        val = float(np.asarray(evaluate_expression(expression, variables), dtype=float))
        if compare_expression:
            val -= float(np.asarray(evaluate_expression(compare_expression, variables),
                                    dtype=float))
        return val

    base = evaluate(params)
    rows = []
    for name, value in params.items():
        lo, hi = dict(params), dict(params)
        lo[name], hi[name] = value * (1 - swing), value * (1 + swing)
        f_lo, f_hi = evaluate(lo), evaluate(hi)
        rows.append({"parameter": name, "low": f_lo - base, "high": f_hi - base,
                     "span": abs(f_hi - f_lo)})
    table = pd.DataFrame(rows).sort_values("span", ascending=True).reset_index(drop=True)
    return base, table
