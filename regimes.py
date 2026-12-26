"""Weather descriptors for every forecast origin of a year campaign, used to group forecast errors
by weather situation. Reads only the ERA5 month files; no training.

    python regimes.py --season yearL            # writes results/regimes_yearL.csv

All descriptors are averages over the evaluation domain (pressure levels above ground only),
computed from ERA5 at the origin and over the forecast window 0..L h:
  wind850     mean wind speed at 850 hPa over the window (m/s)
  adv850      mean |horizontal temperature advection| at 850 hPa over the window (K/h)
  grad850     mean horizontal temperature gradient at 850 hPa at the origin (K/100 km)
  change      RMS temperature change between the origin and +L h over all levels (K)
  q850        mean specific humidity at 850 hPa over the window (g/kg)
  omega700    mean |vertical velocity| at 700 hPa over the window (Pa/s)
  hist_amp    range of the domain-mean 850 hPa temperature over the 24-h history (K), a daily-cycle measure
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

R_EARTH = 6.371e6


def descriptors(ds, sp, lat, lon, t0, L, H):
    la = ds.latitude.values
    win = ds.sel(valid_time=slice(t0, t0 + pd.Timedelta(hours=L)))
    box = dict(latitude=slice(min(lat), max(lat)), longitude=slice(min(lon), max(lon)))
    if la[0] > la[-1]:
        box["latitude"] = slice(max(lat), min(lat))
    out = {}
    w850 = win.sel(pressure_level=850)
    T = w850["t"]
    u, v = w850["u"], w850["v"]
    lat_r = np.deg2rad(T.latitude)
    dTdy = T.differentiate("latitude") / (np.deg2rad(1.0) * R_EARTH)
    dTdx = T.differentiate("longitude") / (np.deg2rad(1.0) * R_EARTH * np.cos(lat_r))
    # mask levels below ground with surface pressure
    below = sp.sel(valid_time=win.valid_time) / 100.0 < 850.0
    ok = ~below
    sel = lambda a: a.where(ok).sel(**box)
    out["wind850"] = float(sel(np.hypot(u, v)).mean())
    out["adv850"] = float(sel(np.abs(u * dTdx + v * dTdy) * 3600.0).mean())
    g0 = np.hypot(dTdx, dTdy).isel(valid_time=0) * 1e5
    out["grad850"] = float(g0.where(ok.isel(valid_time=0)).sel(**box).mean())
    out["q850"] = float(sel(w850["q"]).mean() * 1000.0)
    w7 = win.sel(pressure_level=700)["w"]
    out["omega700"] = float(np.abs(w7).sel(**box).mean())
    a = ds["t"].sel(valid_time=t0).sel(**box)
    b = ds["t"].sel(valid_time=t0 + pd.Timedelta(hours=L)).sel(**box)
    spb = sp.sel(valid_time=t0).sel(**box) / 100.0
    valid = spb > ds.pressure_level
    out["change"] = float(np.sqrt(((b - a) ** 2).where(valid).mean()))
    hist = ds["t"].sel(pressure_level=850, valid_time=slice(t0 - pd.Timedelta(hours=H), t0)).sel(**box)
    hm = hist.where(sp.sel(valid_time=hist.valid_time).sel(**box) / 100.0 > 850).mean(["latitude", "longitude"])
    out["hist_amp"] = float(hm.max() - hm.min())
    return out


def main(season):
    c = run.CAMPAIGNS[season]
    H, L = c["protocol"][0], c["protocol"][1]
    tasks = run.tasks(season)
    origins = sorted({(e["region"], o) for e, _, o in tasks})
    rows = []
    for region in ["OK", "AL", "MT"]:
        lat, lon = run.REGIONS[region]
        ors = [pd.Timestamp(o) for r, o in origins if r == region]
        if not ors:
            continue
        print(region, len(ors), "origins", flush=True)
        box = dict(latitude=slice(min(lat), max(lat)), longitude=slice(min(lon), max(lon)))
        P, S = [], []
        for m in range(1, 13):
            pf, sf = run.month_files(region, m)
            with xr.open_dataset(pf) as a, xr.open_dataset(sf) as b:
                desc = a.latitude.values[0] > a.latitude.values[-1]
                pad = dict(latitude=slice(max(lat) + 1, min(lat) - 1) if desc else slice(min(lat) - 1, max(lat) + 1),
                           longitude=slice(min(lon) - 1, max(lon) + 1))
                P.append(a[["t", "u", "v", "w", "q"]].sel(**pad).load())
                S.append(b["sp"].sel(**pad).load())
        ds, sp = xr.concat(P, "valid_time"), xr.concat(S, "valid_time")
        tmax = ds.valid_time.values[-1]
        for o in ors:
            if o + pd.Timedelta(hours=L) > tmax or o - pd.Timedelta(hours=H) < ds.valid_time.values[0]:
                continue
            d = descriptors(ds, sp, lat, lon, o, L, H)
            d.update(Region=region, Origin=str(o))
            rows.append(d)
    df = pd.DataFrame(rows)[["Region", "Origin", "wind850", "adv850", "grad850", "change", "q850", "omega700", "hist_amp"]]
    out = HERE / "results" / f"regimes_{season}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby("Region").describe().T.round(2).to_string())
    print("written", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="yearL")
    main(ap.parse_args().season)
