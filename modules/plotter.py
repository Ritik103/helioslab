"""Figures: interactive Plotly for exploration, Matplotlib for journal export.

Journal presets fix the physical figure width (inches), font family and
size, and line widths, so a figure exported at 300 DPI drops straight into
an IEEE / Nature / Elsevier / ACS manuscript. Axis labels accept Matplotlib
mathtext, e.g. ``"$V_{oc}$ (V)"`` or ``"$J_{sc}$ (mA cm$^{-2}$)"``.

The ``*_mpl`` functions and the two constant tables are inlined into
generated scripts; the Plotly functions are used by the app only.
"""

import io
import logging

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

SERIF = ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"]
SANS = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]

JOURNAL_PRESETS = {
    "IEEE single column": {"width_in": 3.5, "aspect": 0.75, "font_size": 8, "font": "serif",
                           "line_width": 1.0, "marker_size": 3},
    "IEEE double column": {"width_in": 7.16, "aspect": 0.42, "font_size": 8, "font": "serif",
                           "line_width": 1.0, "marker_size": 3},
    "Nature single column": {"width_in": 3.504, "aspect": 0.75, "font_size": 7, "font": "sans",
                             "line_width": 0.8, "marker_size": 2.5},
    "Nature double column": {"width_in": 7.205, "aspect": 0.42, "font_size": 7, "font": "sans",
                             "line_width": 0.8, "marker_size": 2.5},
    "Elsevier single column": {"width_in": 3.543, "aspect": 0.75, "font_size": 8,
                               "font": "sans", "line_width": 0.9, "marker_size": 3},
    "Elsevier double column": {"width_in": 7.48, "aspect": 0.42, "font_size": 8, "font": "sans",
                               "line_width": 0.9, "marker_size": 3},
    "ACS single column": {"width_in": 3.25, "aspect": 0.75, "font_size": 7.5, "font": "sans",
                          "line_width": 0.9, "marker_size": 3},
    "Presentation 16:9": {"width_in": 10.0, "aspect": 0.5625, "font_size": 16, "font": "sans",
                          "line_width": 2.0, "marker_size": 6},
}

PALETTES = {
    "Okabe-Ito (colourblind-safe)": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
                                     "#56B4E9", "#F0E442", "#000000"],
    "Tol bright (colourblind-safe)": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE",
                                      "#AA3377", "#BBBBBB"],
    "Viridis": ["#440154", "#414487", "#2A788E", "#22A884", "#7AD151", "#FDE725"],
    "Grayscale (print)": ["#000000", "#4D4D4D", "#808080", "#B3B3B3"],
}

ANOMALY_COLOR = "#D62728"


# ----------------------------------------------------------------------------
# Matplotlib: publication figures (inlined into generated scripts)
# ----------------------------------------------------------------------------

def journal_style(preset_name):
    """Matplotlib rcParams for a journal preset."""
    p = JOURNAL_PRESETS[preset_name]
    serif = p["font"] == "serif"
    fs = p["font_size"]
    return {
        "font.family": "serif" if serif else "sans-serif",
        "font.serif": SERIF, "font.sans-serif": SANS,
        "mathtext.fontset": "stix" if serif else "dejavusans",
        "font.size": fs, "axes.labelsize": fs, "axes.titlesize": fs,
        "xtick.labelsize": fs - 1, "ytick.labelsize": fs - 1, "legend.fontsize": fs - 1,
        "axes.linewidth": 0.6, "lines.linewidth": p["line_width"],
        "lines.markersize": p["marker_size"],
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
    }


def new_journal_figure(preset_name, aspect=None, nrows=1, height_ratios=None, sharex=False):
    """Create (fig, axes) sized for ``preset_name``."""
    p = JOURNAL_PRESETS[preset_name]
    plt.rcParams.update(journal_style(preset_name))
    width = p["width_in"]
    height = width * (aspect or p["aspect"])
    if nrows == 1:
        fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
        return fig, ax
    fig, axes = plt.subplots(nrows, 1, figsize=(width, height), sharex=sharex,
                             gridspec_kw={"height_ratios": height_ratios or [1] * nrows},
                             constrained_layout=True)
    return fig, axes


def plot_xy_mpl(df, spec, preset_name="IEEE single column",
                palette_name="Okabe-Ito (colourblind-safe)"):
    """General x-y figure from a spec dict.

    spec keys: x, y (list), y2 (list, right axis), kind (line|scatter|line+markers),
    logx, logy, x_label, y_label, y2_label, title, legend.
    """
    colors = PALETTES[palette_name]
    fig, ax = new_journal_figure(preset_name)
    kind = spec.get("kind", "line")
    marker = None if kind == "line" else "o"
    line = "none" if kind == "scatter" else "-"
    data = df.sort_values(spec["x"]) if kind != "scatter" else df
    handles = []
    for k, col in enumerate(spec.get("y", [])):
        (h,) = ax.plot(data[spec["x"]], data[col], marker=marker, linestyle=line,
                       color=colors[k % len(colors)], label=str(col),
                       markerfacecolor="none" if kind == "scatter" else None)
        handles.append(h)
    if spec.get("y2"):
        ax2 = ax.twinx()
        offset = len(spec.get("y", []))
        for k, col in enumerate(spec["y2"]):
            (h,) = ax2.plot(data[spec["x"]], data[col], marker=marker,
                            linestyle="none" if kind == "scatter" else "--",
                            color=colors[(k + offset) % len(colors)], label=str(col))
            handles.append(h)
        ax2.set_ylabel(spec.get("y2_label") or ", ".join(map(str, spec["y2"])))
        ax2.minorticks_on()
        ax.tick_params(right=False, which="both")
    if spec.get("logx"):
        ax.set_xscale("log")
    if spec.get("logy"):
        ax.set_yscale("log")
    ax.set_xlabel(spec.get("x_label") or str(spec["x"]))
    ax.set_ylabel(spec.get("y_label") or ", ".join(map(str, spec.get("y", []))))
    if spec.get("title"):
        ax.set_title(spec["title"])
    if spec.get("legend", True) and len(handles) > 1:
        labels = [h.get_label() for h in handles]
        if spec.get("y2"):  # twin axes: keep the legend clear of both curves
            ax.legend(handles=handles, labels=labels, loc="lower center",
                      bbox_to_anchor=(0.5, 1.0), ncol=min(4, len(handles)))
        else:
            ax.legend(handles=handles, labels=labels, loc="best")
    return fig


def plot_iv_mpl(result, preset_name="IEEE single column",
                palette_name="Okabe-Ito (colourblind-safe)", current_scale=1e3,
                current_label="Current $I$ (mA)", power_label="Power $P$ (mW)"):
    """Power-generating quadrant of the I-V curve, P-V on the right axis, MPP marked."""
    colors = PALETTES[palette_name]
    fig, ax = new_journal_figure(preset_name)
    v = result["voltage"]
    i = result["current_A"] * current_scale
    every = max(1, len(v) // 45)  # thin dense sweeps so markers stay readable
    ax.plot(v, i, "o", markerfacecolor="none", markeredgewidth=0.6, markevery=every,
            color=colors[0], label="Measured")
    fit = result.get("diode_fit") or {}
    if fit.get("success"):
        ax.plot(fit["v_fit"], fit["i_fit"] * current_scale, "-", color="black",
                label="Single-diode fit")
    ax.set_xlabel("Voltage $V$ (V)")
    ax.set_ylabel(current_label)
    ax2 = ax.twinx()
    ax2.plot(v, result["power_W"] * current_scale, "-", color=colors[1], label="Power")
    ax2.plot([result["Vmp_V"]], [result["Pmax_W"] * current_scale], "*", color=colors[1],
             markersize=JOURNAL_PRESETS[preset_name]["marker_size"] * 2.5, label="MPP")
    ax2.set_ylabel(power_label, color=colors[1])
    ax2.tick_params(axis="y", colors=colors[1], which="both")
    ax.tick_params(right=False, which="both")
    ax.set_xlim(0, result["Voc_V"] * 1.06)
    ax.set_ylim(0, result["Isc_A"] * current_scale * 1.18)
    ax2.set_ylim(0, result["Pmax_W"] * current_scale * 1.18)
    isc_text = ("%.4g A" % result["Isc_A"]) if current_scale == 1 else (
        "%.4g mA" % (result["Isc_A"] * 1e3))
    text = "$V_{oc}$ = %.3f V\n$I_{sc}$ = %s\nFF = %.1f%%" % (
        result["Voc_V"], isc_text, result["FF"] * 100)
    if "efficiency_pct" in result:
        text += "\n$\\eta$ = %.2f%%" % result["efficiency_pct"]
    ax.text(0.50, 0.04, text, transform=ax.transAxes, va="bottom", ha="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.0, 0.52))
    return fig


def plot_fit_mpl(result, x_label="x", y_label="y", preset_name="IEEE single column",
                 palette_name="Okabe-Ito (colourblind-safe)", logy=False, show_residuals=True):
    """Data, fitted curve and (optionally) a residual panel underneath."""
    colors = PALETTES[palette_name]
    if show_residuals:
        fig, (ax, axr) = new_journal_figure(preset_name, aspect=JOURNAL_PRESETS[preset_name]
                                            ["aspect"] * 1.25, nrows=2, height_ratios=[3, 1],
                                            sharex=True)
    else:
        fig, ax = new_journal_figure(preset_name)
    ax.plot(result["x_data"], result["y_data"], "o", markerfacecolor="none", color=colors[0],
            label="Data", alpha=0.8)
    ax.plot(result["x_fit"], result["y_fit"], "-", color=colors[1],
            label="Fit ($R^2$ = %.4f)" % result["r2"])
    if logy:
        ax.set_yscale("log")
    ax.set_ylabel(y_label)
    ax.legend(loc="best")
    if show_residuals:
        axr.axhline(0, color="0.5", linewidth=0.5)
        axr.plot(result["x_data"], result["residuals"], ".", color=colors[0])
        axr.set_ylabel("Resid.")
        axr.set_xlabel(x_label)
    else:
        ax.set_xlabel(x_label)
    return fig


def plot_peaks_mpl(x, y, peaks, baseline=None, x_label="x", y_label="Intensity (a.u.)",
                   preset_name="IEEE single column",
                   palette_name="Okabe-Ito (colourblind-safe)"):
    """Spectrum with detected peaks, FWHM bars and optional baseline."""
    colors = PALETTES[palette_name]
    fig, ax = new_journal_figure(preset_name)
    order = np.argsort(x)
    x, y = np.asarray(x)[order], np.asarray(y)[order]
    ax.plot(x, y, "-", color=colors[0], label="Signal")
    if baseline is not None:
        ax.plot(x, np.asarray(baseline)[order], "--", color="0.5", label="Baseline")
    if len(peaks):
        ax.plot(peaks["position"], peaks["height"], "v", color=colors[1], label="Peaks")
        for _, row in peaks.iterrows():
            ax.hlines(row["height"] - row["prominence"] / 2, row["left"], row["right"],
                      color=colors[1], linewidth=0.6)
            ax.annotate("%.4g" % row["position"], (row["position"], row["height"]),
                        textcoords="offset points", xytext=(0, 4), ha="center",
                        fontsize=plt.rcParams["font.size"] - 1)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="best")
    return fig


def plot_anomaly_mpl(x, y, flags, x_label="Time", y_label="Value",
                     preset_name="IEEE double column",
                     palette_name="Okabe-Ito (colourblind-safe)"):
    """Time series with flagged outliers marked in red."""
    colors = PALETTES[palette_name]
    fig, ax = new_journal_figure(preset_name)
    flags = np.asarray(flags, dtype=bool)
    ax.plot(x, y, "-", color=colors[0], linewidth=0.6, label=y_label)
    ax.plot(np.asarray(x)[flags], np.asarray(y)[flags], "o", color=ANOMALY_COLOR,
            markerfacecolor="none", label="Flagged (%d)" % flags.sum())
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.legend(loc="best")
    fig.autofmt_xdate()
    return fig


def plot_correlation_mpl(corr, preset_name="IEEE single column", method="pearson"):
    """Annotated correlation heatmap with a diverging colour scale."""
    n = len(corr)
    fig, ax = new_journal_figure(preset_name, aspect=0.9)
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(c) for c in corr.columns], rotation=45, ha="right")
    ax.set_yticklabels([str(c) for c in corr.index])
    ax.tick_params(which="minor", bottom=False, left=False, top=False, right=False)
    if n <= 12:
        for a in range(n):
            for b in range(n):
                val = corr.iat[a, b]
                ax.text(b, a, "%.2f" % val, ha="center", va="center",
                        color="white" if abs(val) > 0.6 else "black",
                        fontsize=max(4, plt.rcParams["font.size"] - 2))
    fig.colorbar(im, ax=ax, label="%s r" % method.capitalize(), shrink=0.85)
    return fig


def plot_sensitivity_mpl(table, x_name, roots=(), x_label="x", y_label="f(x)",
                         compare_label="threshold", preset_name="IEEE single column",
                         palette_name="Okabe-Ito (colourblind-safe)"):
    """Sweep curve with zero / comparison line and break-even markers."""
    colors = PALETTES[palette_name]
    fig, ax = new_journal_figure(preset_name)
    ax.plot(table[x_name], table["f"], "-", color=colors[0], label=y_label)
    if "g" in table:
        ax.plot(table[x_name], table["g"], "--", color=colors[1], label=compare_label)
    else:
        ax.axhline(0, color="0.5", linewidth=0.6)
    for r in roots:
        ax.axvline(r, color=colors[2], linestyle=":", linewidth=0.8)
        ax.annotate("%.4g" % r, (r, ax.get_ylim()[1]), textcoords="offset points",
                    xytext=(2, -10), color=colors[2], fontsize=plt.rcParams["font.size"] - 1)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if "g" in table:
        ax.legend(loc="best")
    return fig


def save_figure(fig, stem, formats=("png", "svg"), dpi=300):
    """Save ``fig`` as ``stem.<fmt>`` for each format. Returns the file names."""
    paths = []
    for fmt in formats:
        path = "%s.%s" % (stem, fmt)
        fig.savefig(path, dpi=dpi, format=fmt)
        paths.append(path)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------------
# App-only helpers
# ----------------------------------------------------------------------------

def figure_bytes(fig, fmt="png", dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def _layout(fig, x_title, y_title, height=440, logx=False, logy=False):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hovermode="x unified")
    fig.update_xaxes(title_text=x_title, type="log" if logx else None, showgrid=True)
    fig.update_yaxes(title_text=y_title, type="log" if logy else None, showgrid=True)
    return fig


def xy_figure_plotly(df, spec, palette_name="Okabe-Ito (colourblind-safe)"):
    colors = PALETTES[palette_name]
    kind = spec.get("kind", "line")
    mode = {"line": "lines", "scatter": "markers", "line+markers": "lines+markers"}[kind]
    data = df.sort_values(spec["x"]) if kind != "scatter" else df
    has_y2 = bool(spec.get("y2"))
    fig = make_subplots(specs=[[{"secondary_y": has_y2}]])
    for k, col in enumerate(spec.get("y", [])):
        fig.add_trace(go.Scattergl(x=data[spec["x"]], y=data[col], mode=mode, name=str(col),
                                   line=dict(color=colors[k % len(colors)])),
                      secondary_y=False)
    for k, col in enumerate(spec.get("y2", []) or []):
        c = colors[(k + len(spec.get("y", []))) % len(colors)]
        fig.add_trace(go.Scattergl(x=data[spec["x"]], y=data[col], mode=mode, name=str(col),
                                   line=dict(color=c, dash="dash")), secondary_y=True)
    _layout(fig, str(spec["x"]), ", ".join(map(str, spec.get("y", []))),
            logx=spec.get("logx"), logy=spec.get("logy"))
    if has_y2:
        fig.update_yaxes(title_text=", ".join(map(str, spec["y2"])), secondary_y=True,
                         showgrid=False)
    if spec.get("title"):
        fig.update_layout(title=spec["title"])
    return fig


def iv_figure_plotly(result, current_scale=1e3, current_unit="mA"):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    v = result["voltage"]
    fig.add_trace(go.Scatter(x=v, y=result["current_A"] * current_scale, mode="markers",
                             name="I–V (measured)", marker=dict(color="#0072B2", size=6,
                             symbol="circle-open")), secondary_y=False)
    fit = result.get("diode_fit") or {}
    if fit.get("success"):
        fig.add_trace(go.Scatter(x=fit["v_fit"], y=fit["i_fit"] * current_scale, mode="lines",
                                 name="Single-diode fit", line=dict(color="#444")),
                      secondary_y=False)
    keep = result["power_W"] >= 0
    fig.add_trace(go.Scatter(x=v[keep], y=result["power_W"][keep] * current_scale, mode="lines",
                             name="P–V", line=dict(color="#D55E00")), secondary_y=True)
    fig.add_trace(go.Scatter(x=[result["Vmp_V"]], y=[result["Pmax_W"] * current_scale],
                             mode="markers", name="MPP",
                             marker=dict(color="#D55E00", size=14, symbol="star")),
                  secondary_y=True)
    for xv, yv, label in [(result["Voc_V"], 0, "Voc"), (0, result["Isc_A"] * current_scale, "Isc")]:
        fig.add_trace(go.Scatter(x=[xv], y=[yv], mode="markers+text", text=[label],
                                 textposition="top right", showlegend=False,
                                 marker=dict(color="#009E73", size=9)), secondary_y=False)
    _layout(fig, "Voltage (V)", "Current (%s)" % current_unit)
    # Align zero on both axes: same lower/upper ratio for current and power.
    hi_i = 1.12 * result["Isc_A"] * current_scale
    lo_i = min(0.0, float(np.min(result["current_A"])) * current_scale * 1.05)
    hi_p = 1.12 * result["Pmax_W"] * current_scale
    fig.update_yaxes(range=[lo_i, hi_i], secondary_y=False)
    fig.update_yaxes(title_text="Power (%s)" % ("mW" if current_unit == "mA" else "W"),
                     secondary_y=True, showgrid=False, range=[lo_i / hi_i * hi_p, hi_p])
    fig.add_hline(y=0, line_width=0.6, line_color="gray")
    return fig


def fit_figure_plotly(result, x_label="x", y_label="y", logy=False):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25],
                        vertical_spacing=0.04)
    fig.add_trace(go.Scattergl(x=result["x_data"], y=result["y_data"], mode="markers",
                               name="Data", marker=dict(color="#0072B2", size=5, opacity=0.7)),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=result["x_fit"], y=result["y_fit"], mode="lines",
                             name="Fit (R² = %.5f)" % result["r2"],
                             line=dict(color="#D55E00", width=2.5)), row=1, col=1)
    fig.add_trace(go.Scattergl(x=result["x_data"], y=result["residuals"], mode="markers",
                               name="Residuals", marker=dict(color="#555", size=4)),
                  row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_yaxes(title_text=y_label, type="log" if logy else None, row=1, col=1)
    fig.update_yaxes(title_text="Residual", row=2, col=1)
    fig.update_xaxes(title_text=x_label, row=2, col=1)
    return fig


def anomaly_figure_plotly(x, y, flags, mean=None, std=None, name="value"):
    flags = np.asarray(flags, dtype=bool)
    fig = go.Figure()
    if mean is not None and std is not None:
        fig.add_trace(go.Scatter(x=x, y=mean + 2 * std, mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=mean - 2 * std, mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(0,114,178,0.15)",
                                 name="Rolling mean ± 2σ", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=mean, mode="lines", name="Rolling mean",
                                 line=dict(color="#0072B2", width=1.5, dash="dot")))
    fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", name=name,
                               line=dict(color="#444", width=1)))
    fig.add_trace(go.Scattergl(x=np.asarray(x)[flags], y=np.asarray(y)[flags], mode="markers",
                               name="Flagged (%d)" % flags.sum(),
                               marker=dict(color=ANOMALY_COLOR, size=7, symbol="circle-open",
                                           line=dict(width=2))))
    return _layout(fig, "", name)


def correlation_figure_plotly(corr, method="pearson"):
    fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=[str(c) for c in corr.columns],
                               y=[str(c) for c in corr.index], zmin=-1, zmax=1,
                               colorscale="RdBu_r", text=np.round(corr.to_numpy(), 2),
                               texttemplate="%{text}", colorbar=dict(title="r")))
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10),
                      title="%s correlation" % method.capitalize())
    fig.update_yaxes(autorange="reversed")
    return fig


def peaks_figure_plotly(x, y, peaks, baseline=None, raw=None):
    fig = go.Figure()
    if raw is not None:
        fig.add_trace(go.Scatter(x=x, y=raw, mode="lines", name="Raw",
                                 line=dict(color="#bbb", width=1)))
    if baseline is not None:
        fig.add_trace(go.Scatter(x=x, y=baseline, mode="lines", name="Baseline",
                                 line=dict(color="#888", dash="dash")))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="Signal",
                             line=dict(color="#0072B2", width=1.6)))
    if len(peaks):
        fig.add_trace(go.Scatter(x=peaks["position"], y=peaks["height"], mode="markers+text",
                                 text=["%.4g" % p for p in peaks["position"]],
                                 textposition="top center", name="Peaks",
                                 marker=dict(color="#D55E00", size=10, symbol="triangle-down")))
        for _, row in peaks.iterrows():
            yv = row["height"] - row["prominence"] / 2
            fig.add_shape(type="line", x0=row["left"], x1=row["right"], y0=yv, y1=yv,
                          line=dict(color="#D55E00", width=1.5))
    return _layout(fig, "", "Intensity")


def sensitivity_figure_plotly(table, x_name, roots=(), x_label="x", y_label="f(x)",
                              compare_label="threshold"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=table[x_name], y=table["f"], mode="lines", name=y_label,
                             line=dict(color="#0072B2", width=3)))
    if "g" in table:
        fig.add_trace(go.Scatter(x=table[x_name], y=table["g"], mode="lines", name=compare_label,
                                 line=dict(color="#D55E00", width=2, dash="dash")))
    else:
        fig.add_hline(y=0, line_color="gray", line_width=1)
    for r in roots:
        fig.add_vline(x=r, line_color="#009E73", line_dash="dot",
                      annotation_text="break-even %.4g" % r, annotation_position="top left")
    return _layout(fig, x_label, y_label)


def tornado_figure_plotly(table, base, y_label="output"):
    fig = go.Figure()
    fig.add_trace(go.Bar(y=table["parameter"], x=table["low"], orientation="h", name="−swing",
                         marker_color="#56B4E9"))
    fig.add_trace(go.Bar(y=table["parameter"], x=table["high"], orientation="h", name="+swing",
                         marker_color="#E69F00"))
    fig.update_layout(barmode="overlay", height=max(260, 46 * len(table) + 80),
                      margin=dict(l=10, r=10, t=40, b=10),
                      title="Change in %s from base (%.4g)" % (y_label, base),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.add_vline(x=0, line_color="gray")
    return fig


def spec_for_columns(df, x, ys):
    """Convenience: a default spec for x vs ys."""
    return {"x": x, "y": list(ys), "kind": "line", "legend": True}


def is_datetime(series):
    return pd.api.types.is_datetime64_any_dtype(series)
