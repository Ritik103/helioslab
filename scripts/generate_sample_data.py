"""Regenerate the synthetic demo datasets in sample_data/.

All data are synthetic, generated from physical models with realistic
noise and deliberately messy formatting (metadata headers, unit rows,
decimal commas, gaps, spikes, faults) so every cleaning tool has
something to do. Run:  python scripts/generate_sample_data.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.physics_fit import single_diode_current  # noqa: E402

OUT = ROOT / "sample_data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
VTH = 1.380649e-23 * 298.15 / 1.602176634e-19


def silicon_cell_iv():
    """Keithley-style export of a 4 cm² silicon cell, photocurrent negative (SMU sign)."""
    v = np.round(np.linspace(-0.1, 0.70, 161), 4)
    i = single_diode_current(v, 0.152, 1.0e-10, 1.20, 0.30, 500.0, VTH)
    i = -(i + rng.normal(0, 1.5e-4, v.size)) * 1e3  # mA, SMU sign convention
    lines = [
        "# Keithley 2400 SourceMeter - Light I-V sweep",
        "# Sample: Si-PERC-01   Area (cm2): 4.00   Irradiance: AM1.5G 1000 W/m2",
        "# Temperature (C): 25.0   Sweep: forward, 5 mV step, 20 ms delay",
        "# Exported: 2026-11-03 14:22:07",
        "",
        "Voltage (V),Current (mA)",
    ] + ["%.4f,%.5f" % (a, b) for a, b in zip(v, i)]
    (OUT / "solar_iv_silicon_cell.csv").write_text("\n".join(lines) + "\n")


def module_iv_txt():
    """Tab-separated 60-cell module curve with a unit row and decimal commas."""
    v = np.linspace(0, 40.5, 120)
    i = single_diode_current(v, 9.45, 3.0e-10, 1.10, 0.35, 350.0, 60 * VTH)
    i = np.clip(i + rng.normal(0, 0.01, v.size), -0.5, None)
    rows = ["Module test report\tSN 7782-A\t", "Cells in series\t60\t", "",
            "Voltage\tCurrent\tTemperature", "V\tA\tdegC"]
    for a, b in zip(v, i):
        rows.append(("%.3f\t%.4f\t%.1f" % (a, b, 25 + rng.normal(0, 0.2))).replace(".", ","))
    (OUT / "module_iv_60cell.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def inverter_weather():
    """14 days of 5-minute inverter + weather data with gaps, spikes and faults."""
    t = pd.date_range("2026-10-01 00:00", "2026-10-14 23:55", freq="5min")
    hours = (t.hour + t.minute / 60).to_numpy()
    day = np.clip(np.sin(np.pi * (hours - 6) / 13), 0, None) ** 1.3
    clouds = np.ones(len(t))
    for d in range(14):
        k = rng.uniform(0.35, 1.0) if rng.random() < 0.35 else 1.0
        sel = np.asarray(t.day == d + 1)
        clouds[sel] = k * (1 - 0.25 * rng.random(sel.sum()) * (k < 1))
    poa = 1050 * day * clouds + rng.normal(0, 6, len(t)) * (day > 0)
    poa = np.clip(poa, 0, None)
    amb = 18 + 8 * np.sin(np.pi * (hours - 9) / 12) + rng.normal(0, 0.4, len(t))
    tmod = amb + poa * 0.03
    p_ac = 10.0 * poa / 1000 * (1 - 0.004 * (tmod - 25)) * 0.96
    p_ac = np.minimum(p_ac, 8.8) + rng.normal(0, 0.03, len(t)) * (poa > 0)  # inverter clipping
    p_ac = np.clip(p_ac, 0, None)
    # Faults
    outage = (t >= "2026-10-06 10:00") & (t < "2026-10-06 15:30")
    p_ac[outage] = 0.0
    string_fault = (t >= "2026-10-10 09:00") & (t < "2026-10-11 17:00")
    p_ac[string_fault] *= 0.68
    spikes = rng.choice(np.where(poa > 200)[0], 12, replace=False)
    p_ac[spikes] *= rng.uniform(1.6, 2.4, spikes.size)
    df = pd.DataFrame({
        "Timestamp": t.strftime("%d/%m/%Y %H:%M"),
        "POA Irradiance (W/m2)": np.round(poa, 1),
        "Ambient Temp (C)": np.round(amb, 2),
        "Module Temp (C)": np.round(tmod, 2),
        "AC Power (kW)": np.round(p_ac, 3),
    })
    gaps = rng.choice(len(df), 60, replace=False)
    df.loc[gaps, "AC Power (kW)"] = np.nan
    df.loc[rng.choice(len(df), 25, replace=False), "Module Temp (C)"] = np.nan
    df.loc[3000:3011, ["POA Irradiance (W/m2)", "AC Power (kW)"]] = np.nan  # logger dropout
    df.to_csv(OUT / "inverter_weather_5min.csv", index=False)


def climate_pv_daily():
    """One year of daily climate + PV yield with heatwaves and bushfire-smoke episodes."""
    d = pd.date_range("2025-07-01", "2026-06-30", freq="D")
    doy = d.dayofyear.to_numpy()
    season = np.cos(2 * np.pi * (doy - 15) / 365)  # southern hemisphere: peak Jan
    tmax = 24 + 8 * season + rng.normal(0, 2.5, len(d))
    heat = np.zeros(len(d), bool)
    for start in (190, 205, 230):
        heat[start:start + 5] = True
    tmax[heat] += rng.uniform(8, 12, heat.sum())
    pm25 = np.clip(rng.lognormal(1.9, 0.4, len(d)), 1, None)
    smoke = np.zeros(len(d), bool)
    smoke[160:172] = True
    smoke[240:246] = True
    pm25[smoke] += rng.uniform(60, 220, smoke.sum())
    ghi = np.clip(5.2 + 2.6 * season + rng.normal(0, 1.1, len(d)), 0.8, None)
    ghi[smoke] *= np.clip(1 - pm25[smoke] / 500, 0.4, 1)
    yield_kwh = 10 * ghi * 0.82 * (1 - 0.0045 * (tmax + 15 - 25))
    df = pd.DataFrame({
        "date": d.strftime("%Y-%m-%d"), "Tmax_C": tmax.round(1), "PM2.5_ug_m3": pm25.round(1),
        "GHI_kWh_m2": ghi.round(2), "PV_yield_kWh": yield_kwh.round(2),
        "heatwave": heat.astype(int), "smoke_event": smoke.astype(int),
    })
    df.to_csv(OUT / "climate_pv_daily.csv", index=False)


def trpl_decay():
    """Time-resolved photoluminescence: bi-exponential decay with Poisson noise."""
    t = np.round(np.arange(-5, 120, 0.25), 2)
    ideal = np.where(t >= 0, 4200 * np.exp(-t / 2.6) + 1400 * np.exp(-t / 21.0), 0) + 12
    counts = rng.poisson(ideal)
    lines = ["# TCSPC export  |  Sample: MAPbI3 thin film  |  Exc. 405 nm  |  Det. 770 nm",
             "# Channel width 0.25 ns", "time_ns;counts"]
    lines += ["%s;%d" % (str(a), b) for a, b in zip(t, counts)]
    (OUT / "trpl_decay.csv").write_text("\n".join(lines) + "\n")


def pl_spectrum():
    """Two-peak photoluminescence spectrum on a curved fluorescence background."""
    wl = np.round(np.linspace(550, 900, 701), 2)
    signal = (1800 * np.exp(-((wl - 768) ** 2) / (2 * 14 ** 2))
              + 520 * np.exp(-((wl - 705) ** 2) / (2 * 22 ** 2)))
    background = 300 + 0.9 * (wl - 550) - 0.0016 * (wl - 550) ** 2
    y = signal + background + rng.normal(0, 18, wl.size)
    pd.DataFrame({"Wavelength (nm)": wl, "Intensity (counts)": y.round(1)}).to_csv(
        OUT / "pl_spectrum.csv", index=False)


def electrocatalysis_lsv():
    """Linear sweep voltammogram (CO2 electroreduction style) with Tafel kinetics."""
    e = np.round(np.linspace(-0.2, -1.2, 201), 4)
    eta = -(e + 0.2)
    kinetic = 0.02 * 10 ** (eta / 0.118)  # Tafel slope 118 mV/dec
    j = -(kinetic / (1 + kinetic / 45))  # mass-transport limit 45 mA/cm2
    j = j + rng.normal(0, 0.05, e.size) - 0.15
    fe = np.clip(85 * np.exp(-((e + 0.75) ** 2) / 0.04) + rng.normal(0, 2, e.size), 0, 100)
    pd.DataFrame({"E_vs_RHE (V)": e, "j (mA/cm2)": j.round(4), "FE_CO (%)": fe.round(1)}).to_csv(
        OUT / "electrocatalysis_lsv.csv", index=False)


if __name__ == "__main__":
    silicon_cell_iv()
    module_iv_txt()
    inverter_weather()
    climate_pv_daily()
    trpl_decay()
    pl_spectrum()
    electrocatalysis_lsv()
    for f in sorted(OUT.iterdir()):
        print("%-32s %7.1f kB" % (f.name, f.stat().st_size / 1024))
