# HeliosLab: planning, architecture & roadmap

## 1. Problem

Researchers in photovoltaics and renewable energy, whether in photophysics, inverter fault
diagnosis, atmospheric modelling or techno-economics, lose hours every week to the same
bottlenecks:

- cleaning messy instrument CSV/TXT exports with inconsistent headers, units and timestamps;
- rewriting boilerplate scripts to fit curves, detect outliers and compute standard metrics;
- hand-formatting plots for journal requirements (IEEE, Nature, Elsevier, ACS);
- keeping exploratory GUI analysis **reproducible** for peer review and lab handovers.

**Goal:** a lightweight, open-source, local-first web app that bridges no-code exploration and
script-based scientific computing.

## 2. Five pillars → how they are built

| Pillar | Implementation |
| --- | --- |
| Glass-box `.py` generator | `modules/code_gen.py`: steps are `{op, params}` records; each op renders to code; data steps are **applied by executing that code**; helpers are inlined from module source via `ast`. |
| Physics-aware engine | `modules/physics_fit.py`: I-V extraction, Lambert-W single-diode fit, decays, peak shapes, ALS baseline, peaks. |
| Journal-ready formatting | `modules/plotter.py`: `JOURNAL_PRESETS` (exact column widths in inches, fonts, line widths) + colourblind-safe `PALETTES`; Matplotlib for export, Plotly for exploration. |
| What-if sandbox | `modules/sensitivity.py`: sweep, bracketed root finding (`brentq`) for break-even points, tornado analysis, four TEA presets. |
| Zero-friction & private | Pure-Python stack, runs locally; Streamlit Community Cloud for the optional demo; deep links preload demos. |

## 3. Architecture

```mermaid
flowchart LR
    U[User in browser] --> A[app.py<br/>Streamlit pages]
    A -->|sniff, profile| I[ingestion.py]
    A -->|make_step / apply_step| C[code_gen.py]
    C -->|exec rendered code| DF[(working DataFrame)]
    C -->|inline helper source| S[[helioslab_pipeline.py<br/>+ requirements.txt]]
    A --> T[timeseries.py]
    A --> P[physics_fit.py]
    A --> SE[sensitivity.py]
    A --> PL[plotter.py]
    SE & P & T & PL -.->|source copied by ast| S
    SX[safe_expr.py] --> P & SE & C
```

```text
helioslab/
├── app.py                  # Streamlit entry point: 9 pages, sidebar pipeline, deep links
├── modules/
│   ├── ingestion.py        # delimiter / header / units-row / decimal sniffing, profiling
│   ├── timeseries.py       # rolling stats, Z-score / IQR / rolling-Z outliers, correlation
│   ├── physics_fit.py      # curve fits, solar I-V, single-diode model, ALS baseline, peaks
│   ├── sensitivity.py      # sweeps, break-even roots, tornado, TEA presets
│   ├── plotter.py          # journal presets, Matplotlib export, Plotly interactive
│   ├── code_gen.py         # op registry, replay, script / requirements / bundle generation
│   └── safe_expr.py        # AST-whitelisted expression evaluator
├── sample_data/            # 7 synthetic demo datasets
├── scripts/generate_sample_data.py
├── tests/                  # pytest: physics, parsing, safety, reproducibility, app smoke
└── docs/                   # this file, screenshots
```

## 4. Key design decisions

1. **One source of truth for transformations.** The tempting design is to implement each
   cleaning step twice: once in the app and once as a code template. Those inevitably drift.
   HeliosLab renders each step to code and the app runs *that code* (`exec` in a namespace that
   holds the same helper functions the script inlines). Tests then run the exported script in a
   clean interpreter and assert the cleaned CSV is byte-identical.

2. **The working table is always a replay.** The DataFrame is rebuilt from the raw bytes and
   the step list (cached by a hash of the steps). Undo, delete-from-here and `pipeline.json`
   import are therefore trivially correct.

3. **Analyses are steps too, but don't mutate data.** Fits, I-V analysis, peak reports,
   correlation, sensitivity sweeps and figures are recorded with all their settings (including
   journal preset and palette) and emit tables + figures into `helioslab_outputs/`.

4. **Standalone scripts via `ast`, not imports.** The generator parses each module, collects
   top-level functions/classes/constants, then walks `ast.Name` references from the pipeline code
   to include only the helpers needed (transitively). Imports and `requirements.txt` are derived
   the same way, so a cleaning-only script needs only numpy + pandas.

5. **Matplotlib for journal export instead of Kaleido.** The blueprint proposed Kaleido for
   static Plotly export. Kaleido ≥ 1.0 needs a Chrome install, which fails on many lab machines
   and on Streamlit Cloud. Matplotlib gives exact physical sizes, true DPI, vector SVG/PDF and
   LaTeX mathtext with no browser, and the same code runs in the exported script.

6. **Safe formulas.** User formulas (formula columns, row filters, custom fit models, sandbox
   models) go through `safe_expr`: AST whitelist (arithmetic, comparisons, whitelisted NumPy
   functions), no attributes/subscripts/keywords/builtins, integer literals promoted to float
   so `9**9**9` overflows instead of hanging.

7. **Solar I-V robustness.** Sign convention is decided from the current at V = 0
   (photocurrent must be positive in generator convention), sweeps are sorted and duplicate
   voltages averaged, Isc/Voc are interpolated (extrapolated with a warning when outside the
   sweep), and the MPP is found on a 4,000-point PCHIP interpolation. The single-diode model uses
   the explicit Lambert-W form evaluated via `scipy.special.wrightomega` (no overflow), fitted in
   log-space for I0, Rs, Rsh with multi-start on the ideality factor.

## 5. Roadmap (from the 48-hour build plan)

### Day 1: core engine & solar demo
- [x] Repo, environment, `ingestion.py` (CSV/TXT/Excel, header skipping, NaN handling, samples)
- [x] `physics_fit.py` (solar I-V + exponential/linear/Gaussian fitting) and `timeseries.py`
      (Z-score/IQR anomaly flagging)
- [x] `plotter.py`: interactive Plotly, log axes, dual axes, IEEE/Nature/Elsevier/ACS presets
- [ ] Validate on real lab I-V data (bring your own measurements; see §7)

### Day 2: the unique layer & deployment
- [x] `code_gen.py`: logs every UI transformation, generates a runnable `.py`
- [x] `sensitivity.py`: interactive threshold / what-if sliders, break-even, tornado
- [x] UI polish, README with screenshots, CI, tests (76)
- [ ] Deploy on Streamlit Community Cloud and add the live link to the README

### Beyond v0.1
- [ ] Multi-curve I-V files (forward/reverse scans, hysteresis index for perovskites)
- [ ] EQE/IQE module: integrate Jsc from EQE × AM1.5G spectrum
- [ ] `pvlib` clear-sky and solar-position reference checks for inverter data
- [ ] Global multi-peak fitting (sum of Gaussians/Voigts) with constraints
- [ ] Merge/align two datasets on time (climate + PV yield from different loggers)
- [ ] Jupyter notebook export alongside `.py`
- [ ] Unit-aware columns (pint) and uncertainty propagation
- [ ] Optional Plotly-native static export when a Chrome runtime is available

## 6. Testing strategy

| Test file | Covers |
| --- | --- |
| `tests/test_physics.py` | Diode model satisfies the implicit equation; Voc/Isc/Pmax/FF/η vs brute force; both sign conventions; unsorted & duplicate sweeps; mA/cm² units; diode-fit parameter recovery with noise; 60-cell module; every fit model recovers known parameters; baseline + peaks. |
| `tests/test_core.py` | Expression sandbox (allowed and 10 attack strings), sniffer on all samples + decimal-comma/semicolon/headerless files, outlier detectors, correlation, break-even roots, NPV vs explicit cash-flow sum, exact journal widths. |
| `tests/test_code_gen.py` | Six end-to-end pipelines (22-step inverter cleaning, I-V, module TXT, spectroscopy, TRPL + sensitivity, Excel) executed as standalone scripts and compared with the app byte-for-byte; JSON round trip; bundle contents; minimal imports. |
| `tests/test_app_smoke.py` | Streamlit `AppTest`: every page with and without data, every demo dataset, I-V metrics and "Add to script". |

## 7. Validation checklist for real lab data

1. Load a measured I-V file and compare Voc, Isc, FF, η with the instrument software.
2. Compare the single-diode fit with a reference tool (e.g. pvlib `fit_sandia`/`fit_desoto`
   or your group's fitting code) on 3–5 cells.
3. Export the script, run it on a colleague's machine, and confirm identical outputs.
4. Ask one user from each research area to try their own file and note anything the sniffer
   misreads; add those files (anonymised) to `sample_data/` as regression tests.
