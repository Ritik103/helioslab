# ☀️ HeliosLab

**A reproducible lab-data & solar analytics workbench.** Clean messy instrument exports, extract
solar-cell figures of merit, fit decays and peaks, run what-if techno-economic models, and
export journal-ready figures, then download **a standalone Python script that reproduces every
step you took in the GUI**.

Built with Streamlit, pandas, SciPy, Plotly and Matplotlib.

[![CI](https://github.com/Ritik103/helioslab/actions/workflows/ci.yml/badge.svg)](https://github.com/Ritik103/helioslab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![Solar I-V analyzer](docs/img/app_iv.png)

---

## Why HeliosLab?

GUI tools like Excel or Origin hide the steps taken to clean and fit data, which breaks
reproducibility for peer review and lab handovers. Hand-written scripts are reproducible but
slow to iterate on. HeliosLab gives you both:

| Pillar | What it does |
| --- | --- |
| 🧾 **Glass-box script export** | Every cleaning step is real pandas/SciPy code, *executed by the app itself*. One click exports it as a commented `.py` + `requirements.txt` (or a zip with your data). The test suite runs exported scripts in a fresh process and checks the output is **byte-identical** to the app's. |
| ☀️ **Physics-aware engine** | Solar I-V: Voc, Isc, Jsc, Vmp, Imp, Pmax, FF, η, Rs/Rsh slope estimates, and a full **single-diode fit** (explicit Lambert-W solution). Mono/bi-exponential decays with amplitude- and intensity-weighted τ, Gaussian/Lorentzian/power-law/custom fits, ALS baseline + peak finding with FWHM and area. |
| 🖨️ **Journal-ready figures** | IEEE, Nature, Elsevier and ACS column-width presets plus 16:9 slides; colourblind-safe Okabe-Ito / Tol palettes; 300–600 DPI PNG, SVG, PDF; LaTeX mathtext labels (`$V_{oc}$`, `$J_{sc}$ (mA cm$^{-2}$)`). |
| 🎚️ **What-if sandbox** | Sliders on PV NPV, LCOE, second-life module reuse-vs-recycle and carbon payback, or **your own formula**, with automatic break-even finding and a tornado chart. |
| 🔒 **Private by default** | Runs entirely on your machine. No uploads, no telemetry. A hosted demo with sample data is optional. |

## Quick start

```bash
git clone https://github.com/Ritik103/helioslab.git
cd helioslab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then click a demo on the Home page. Deep links work too, which is handy in emails or a README:

| Link (append to your app URL) | Opens |
| --- | --- |
| `?demo=solar_iv_silicon_cell.csv&page=iv` | Silicon cell I-V analysis |
| `?demo=inverter_weather_5min.csv&page=timeseries` | Inverter anomaly detection |
| `?demo=trpl_decay.csv&page=fit` | Bi-exponential TRPL fit |
| `?demo=pl_spectrum.csv&page=peaks` | PL peak & baseline analysis |
| `?page=sensitivity` | Techno-economic sandbox |

## Features by page

**📥 Data & Cleaning.** Drag in `.csv`, `.txt`, `.dat`, `.tsv` or `.xlsx`. The sniffer detects
the delimiter (comma, semicolon, tab, pipe, whitespace), metadata header blocks, unit rows under
the header, decimal commas and encodings, and you can override every guess. It profiles missing
values and types and offers one-click fixes (convert text to numbers, parse timestamps with an
auto-detected format). Tools: drop/fill/interpolate gaps (linear, nearest, time-weighted), parse
datetimes, time windows, resampling (5 min → hourly → daily…), range filters, boolean row
filters, formula columns, Savitzky-Golay smoothing, rolling statistics, normalisation.

**📈 Time Series & Anomalies.** Z-score, IQR and rolling Z-score outlier detection with red
markers, a rolling mean ± 2σ band, a downloadable table of flagged timestamps, one-click "flag"
or "remove" steps, and Pearson/Spearman correlation heatmaps.

**🧮 Curve Fitting.** Linear, polynomial, mono/bi-exponential decay, Gaussian, Lorentzian,
power-law or any custom model (`A*exp(-x/tau) + c`). Reports parameters ± standard errors,
R², adjusted R², RMSE and a residual panel.

**☀️ Solar I-V Analyzer.** Handles either sign convention, unsorted or repeated sweeps, current
in A / mA / µA / mA cm⁻², and reads the cell area from the file header when present. Single
cells and modules (cells in series).

**🔬 Peaks & Spectroscopy.** Asymmetric-least-squares baseline (Eilers & Boelens), optional
smoothing, peak detection by prominence, FWHM and integrated area per peak.

**🎚️ Sensitivity Sandbox.** Four TEA presets plus custom models. Formulas are parsed by a
whitelisting evaluator (no `eval` of arbitrary code), so the hosted demo is safe to expose.

**🖼️ Figure Studio.** Multi-series, dual-axis, log-scale plots shown side by side as an
interactive Plotly figure and its journal-format Matplotlib counterpart.

**🧾 Reproducible Script.** Per-step code, the full script, `requirements.txt`, a zip bundle
(script + requirements + data + `pipeline.json`), and import of a `pipeline.json` to resume
work, e.g. after a lab handover.

| Journal export: IEEE single column | Journal export: Nature single column |
| --- | --- |
| ![IV](docs/img/journal_iv_ieee.png) | ![TRPL](docs/img/journal_trpl_nature.png) |

## What an exported script looks like

```python
# ----------------------------------------------------------------------------
# Step 2 · Parse Timestamp as datetime (%d/%m/%Y %H:%M)
# ----------------------------------------------------------------------------
df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d/%m/%Y %H:%M', dayfirst=True, errors="coerce")

# ----------------------------------------------------------------------------
# Step 3 · Interpolate gaps (time) in AC Power (kW)
# ----------------------------------------------------------------------------
df[['AC Power (kW)']] = df.set_index('Timestamp')[['AC Power (kW)']].interpolate(method="time", limit_direction="both").to_numpy()
```

Helper functions the script needs (`analyze_iv`, `fit_curve`, `als_baseline`, the plotting
presets…) are copied **verbatim** from HeliosLab's own modules into the script, and only the
ones actually used. The script imports nothing from HeliosLab and runs with `numpy`, `pandas`,
and (only when needed) `scipy` and `matplotlib`.

## Demo datasets

All synthetic, generated from physical models with realistic noise and deliberately messy
formatting (`python scripts/generate_sample_data.py` regenerates them):

| File | Content | Mess included |
| --- | --- | --- |
| `solar_iv_silicon_cell.csv` | 4 cm² Si cell, single-diode model | instrument metadata header, negative photocurrent |
| `module_iv_60cell.txt` | 60-cell module | tab-separated, decimal commas, units row |
| `inverter_weather_5min.csv` | 14 days of 5-min inverter + weather | gaps, logger dropout, spikes, outage, string fault, clipping, dd/mm/yyyy |
| `climate_pv_daily.csv` | 1 year daily climate vs PV yield | heatwaves and bushfire-smoke episodes |
| `trpl_decay.csv` | TCSPC bi-exponential decay (τ = 2.6, 21 ns) | semicolon-delimited, Poisson noise |
| `pl_spectrum.csv` | two-peak PL spectrum | curved fluorescence background |
| `electrocatalysis_lsv.csv` | CO₂RR-style LSV + Faradaic efficiency | Tafel kinetics with transport limit |

## Use cases across solar & renewable-energy research

- **Photophysics & materials:** baseline subtraction, peak finding, multi-exponential lifetimes.
- **PV performance & inverter data:** clean SCADA/inverter + weather series, flag faults,
  hand over the exact cleaning pipeline.
- **Reliability & extreme events:** align climate and yield series, correlate heat/smoke with
  output drops.
- **Techno-economics & circular economy:** reuse-vs-recycle thresholds, NPV/LCOE sensitivities.
- **Electrochemistry:** polarisation curves, Tafel analysis via formula columns, publication plots.
- **Teaching:** zero-setup classroom module on real-looking solar datasets.

## Deploy a free public demo

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), choose the repo, branch `main`, file
   `app.py`, and deploy.
3. Add the link to this README, e.g. `https://<your-app>.streamlit.app/?demo=solar_iv_silicon_cell.csv&page=iv`.

The hosted demo processes uploads in server memory only; for unpublished data, run locally.

## Development

```bash
pip install -r requirements-dev.txt
pytest            # 76 tests: physics, parsing, safety, app smoke tests, script reproducibility
ruff check .
```

Project layout and design decisions are in [`docs/PLANNING.md`](docs/PLANNING.md).
Contributions are welcome, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
