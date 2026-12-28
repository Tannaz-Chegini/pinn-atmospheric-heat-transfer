"""Command-line driver for the experiments.

  python run.py selftest                              # synthetic-data checks (a few minutes, CPU or GPU)
  python run.py download --season summer              # ERA5 files (needs ~/.cdsapirc)
  python run.py count    --season summer              # number of tasks
  python run.py list     --season summer              # list the tasks
  python run.py task     --season summer --task 7     # run one task (one origin, one station setting)
  python run.py forecast --region OK --stations 10 --origin "2026-08-08 18:00"   # one forecast

A task = one region, one station setting and one forecast origin; it trains and scores all
five methods with seeds 101 and 202 and writes one CSV (and, optionally, one .npz of fields).

Seasons (all months in 2026), one origin every 6 h (122 origins per month):
  summer : Oklahoma August, Alabama July, Montana July
  winter : all three regions in January
Station settings: Oklahoma all points, 25%, 10%, 5%; Alabama and Montana all points, 10%.

Campaigns of the revised paper (use them in place of the season, e.g. --season yearL):
  yearL    : temperature, 24-h history, leads 1-12 h, 2025, all regions and station settings,
             one origin every 30 h, 8-degree buffer (main results)
  yearG    : as yearL with 10% stations, forcing from GFS forecasts (python gfs_fetch.py first)
  yearLh12 : as yearL with 10% stations and a 12-h history, one origin every 90 h
  yearq    : specific humidity, 24-h history, 1-6 h, Oklahoma and Alabama 10%, one origin every 90 h
Download the 2025 data once with: python era5_aws.py (cloud copy) or python run.py download --season yearL
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# evaluation domains: (latitude range, longitude range)
REGIONS = {
    "OK": ((33.5, 37.0), (-100.0, -94.5)),
    "AL": ((31.0, 34.5), (-88.5, -85.0)),
    "MT": ((45.0, 47.5), (-109.0, -104.5)),
}
MONTHS = {
    "summer": {"OK": ("2026-08-01", "2026-08-31"), "AL": ("2026-07-01", "2026-07-31"),
               "MT": ("2026-07-01", "2026-07-31")},
    "winter": {"OK": ("2026-01-01", "2026-01-31"), "AL": ("2026-01-01", "2026-01-31"),
               "MT": ("2026-01-01", "2026-01-31")},
}
# station settings: label -> fraction of grid points (None = all points observed)
SETTINGS = {"OK": [("all", None), ("s25", 0.25), ("s10", 0.10), ("s05", 0.05)],
            "AL": [("all", None), ("s10", 0.10)],
            "MT": [("all", None), ("s10", 0.10)]}
NESTED_MAX_FRACTION = {"OK": 0.25}    # Oklahoma: 5% within 10% within 25%

# campaigns of the paper: protocol (history h, leads h, buffer deg, variable) and design
YEAR = 2025
YEAR_DOWNLOAD_BUFFER = 8.0
S10 = [("s10", 0.10)]
CAMPAIGNS = {
    "yearL":  dict(protocol=(24, 12, 8.0, "theta"), data="year", regions=["OK", "AL", "MT"],
                   settings=SETTINGS, stride=30, options=dict(tau_scale=12, scale_stage_a=True)),
    "yearG":  dict(protocol=(24, 12, 8.0, "theta"), data="year", regions=["OK", "AL", "MT"],
                   settings={"OK": S10, "AL": S10, "MT": S10}, stride=30,
                   options=dict(tau_scale=12, scale_stage_a=True, forcing="gfs")),
    "yearLh12": dict(protocol=(12, 12, 8.0, "theta"), data="year", regions=["OK", "AL", "MT"],
                   settings={"OK": S10, "AL": S10, "MT": S10}, stride=90, options=dict(tau_scale=12, scale_stage_a=True)),
    "yearq":  dict(protocol=(24, 6, 6.0, "q"), data="year", regions=["OK", "AL"],
                   settings={"OK": S10, "AL": S10}, stride=90,
                   options=dict(tau_scale=12, scale_stage_a=True)),
}
SEASON_CHOICES = list(MONTHS) + list(CAMPAIGNS)


def protocol(season):
    """(history, leads, buffer, variable) of a season or campaign; the paper's for summer/winter."""
    return CAMPAIGNS[season]["protocol"] if season in CAMPAIGNS else (12, 3, 4.0, "theta")


def apply_protocol(season):
    import pinn_atmos as pa
    h, f, b, v = protocol(season)
    opts = dict(tau_scale=None, scale_stage_a=False, forcing="era5")   # defaults of version 1
    if season in CAMPAIGNS:
        opts.update(CAMPAIGNS[season].get("options", {}))
    pa.configure(history=h, leads=f, buffer=b, variable=v, **opts)
    return pa


def origins(start, end, stride_h=6, first_hour=12, leads=3):
    """Every stride_h hours from `first_hour` after the start to the last day (room for the leads)."""
    t = pd.Timestamp(start) + pd.Timedelta(hours=first_hour)
    stop = pd.Timestamp(end) + pd.Timedelta(hours=23 - leads)
    out = []
    while t <= stop:
        out.append(str(t))
        t += pd.Timedelta(hours=stride_h)
    return out


def experiments(season, stride_h=6):
    if season in CAMPAIGNS:
        return campaign_experiments(season)
    out = []
    for region in ["OK", "AL", "MT"]:
        a, b = MONTHS[season][region]
        out.append(dict(season=season, tag=season, region=region, window=(a, b),
                        origins=origins(a, b, stride_h), settings=SETTINGS[region]))
    return out


def campaign_experiments(name):
    c = CAMPAIGNS[name]
    hist, leads, _, _ = c["protocol"]
    out = []
    for region in c["regions"]:
        if c["data"] == "paper":                  # the 2026 months of version 1
            for s in ["summer", "winter"]:
                a, b = MONTHS[s][region]
                out.append(dict(season=name, tag=f"{name}_{s}", region=region, window=(a, b),
                                origins=origins(a, b, c["stride"], first_hour=hist, leads=leads),
                                mask_origins=origins(a, b, 6, first_hour=hist, leads=leads),
                                settings=c["settings"][region], data="paper"))
        else:                                     # one calendar year of monthly files
            a, b = f"{YEAR}-01-01", f"{YEAR}-12-31"
            out.append(dict(season=name, tag=name, region=region, window=(a, b),
                            origins=origins(a, b, c["stride"], first_hour=hist, leads=leads),
                            settings=c["settings"][region], data="year"))
    return out


def files_for(e):
    a, b = e["window"]
    stem = f"era5_{e['region']}_{a}_{b}"
    return DATA / f"{stem}_pressure.nc", DATA / f"{stem}_surface.nc"


def month_files(region, month):
    stem = f"era5_{region}_{YEAR}-{month:02d}"
    return DATA / "year" / f"{stem}_pressure.nc", DATA / "year" / f"{stem}_surface.nc"


def files_for_origin(e, origin, hist, leads):
    """Files and hour window needed for one origin (monthly files in year campaigns)."""
    t0 = pd.Timestamp(origin) - pd.Timedelta(hours=hist + 1)
    t1 = pd.Timestamp(origin) + pd.Timedelta(hours=leads)
    if e.get("data") != "year":
        pf, sf = files_for(e)
        return [pf], [sf], (t0, t1)
    months = sorted({(t.year, t.month) for t in pd.date_range(t0.floor("h"), t1, freq="h") if t.year == YEAR})
    pfs = [month_files(e["region"], m)[0] for _, m in months]
    sfs = [month_files(e["region"], m)[1] for _, m in months]
    return pfs, sfs, (max(t0, pd.Timestamp(f"{YEAR}-01-01")), t1)


def tasks(season, stride_h=6):
    return [(e, s, o) for e in experiments(season, stride_h) for s in e["settings"] for o in e["origins"]]


def task_file(out, e, label, origin):
    return Path(out) / e["season"] / f"{e['tag']}_{e['region']}__{label}__{origin.replace(' ', 'T').replace(':', '')}.csv"


# ----------------------------------------------------------------------------- download
DOWNLOAD_FORMAT = os.environ.get("ERA5_FORMAT", "grib")      # grib: native ERA5, faster and larger requests


def grib_to_netcdf(grib, out):
    """Convert a CDS GRIB file to the netCDF layout used here (valid_time, pressure_level,
    latitude, longitude; longitudes in -180..180)."""
    import xarray as xr
    ds = xr.open_dataset(grib, engine="cfgrib", backend_kwargs={"indexpath": ""})
    ds = ds.drop_vars([c for c in ["number", "step", "valid_time", "surface"] if c in ds.coords])
    ren = {k: v for k, v in {"time": "valid_time", "isobaricInhPa": "pressure_level"}.items() if k in ds.dims}
    ds = ds.rename(ren)
    if "valid_time" not in ds.dims:                       # a single hour: keep a time dimension
        ds = ds.expand_dims("valid_time")
    lon = ds["longitude"].values
    ds = ds.assign_coords(longitude=np.where(lon > 180.0, lon - 360.0, lon)).sortby("longitude")
    ds.load().to_netcdf(out)
    ds.close()
def download_units(season):
    """(region, first day, last day, pressure file, surface file, buffer) of every file to download."""
    from pinn_atmos import BUFFER_DEG
    if season in CAMPAIGNS and CAMPAIGNS[season]["data"] == "year":
        regions = ["OK", "AL", "MT"]          # one download serves all year campaigns
        out = []
        for r in regions:
            for m in range(1, 13):
                a = pd.Timestamp(f"{YEAR}-{m:02d}-01")
                b = a + pd.offsets.MonthEnd(0)
                pf, sf = month_files(r, m)
                out.append((r, a, b, pf, sf, YEAR_DOWNLOAD_BUFFER))
        return out
    if season in CAMPAIGNS:
        print("This campaign uses the files of version 1 (summer and winter).")
        return []
    return [(e["region"], *map(pd.Timestamp, e["window"]), *files_for(e), BUFFER_DEG)
            for e in experiments(season)]


def download(season):
    """Download hourly ERA5 for every region of a season or campaign (training domain incl. buffer).
    Pressure levels: temperature, u, v, vertical velocity, specific humidity at 700/850/925 hPa;
    single level: surface pressure. Requests that are too large are split by day and merged."""
    import cdsapi
    import xarray as xr
    from concurrent.futures import ThreadPoolExecutor
    from pinn_atmos import LEVELS
    jobs = []
    for region, d0, d1, pf, sf, buf in download_units(season):
        pf.parent.mkdir(parents=True, exist_ok=True)
        la, lo = REGIONS[region]
        area = [la[1] + buf, lo[0] - buf, la[0] - buf, lo[1] + buf]  # N, W, S, E
        days = pd.date_range(d0, d1, freq="D")
        base = {"product_type": ["reanalysis"], "year": [days[0].strftime("%Y")],
                "month": [days[0].strftime("%m")], "day": [d.strftime("%d") for d in days],
                "time": [f"{h:02d}:00" for h in range(24)], "area": area,
                "data_format": DOWNLOAD_FORMAT, "download_format": "unarchived"}
        if not pf.exists():
            jobs.append(("reanalysis-era5-pressure-levels", dict(base, variable=[
                "temperature", "u_component_of_wind", "v_component_of_wind",
                "vertical_velocity", "specific_humidity"],
                pressure_level=[str(int(p)) for p in LEVELS]), pf))
        if not sf.exists():
            jobs.append(("reanalysis-era5-single-levels", dict(base, variable=["surface_pressure"]), sf))

    def merge(parts, out):
        dss = [xr.open_dataset(p) for p in parts]
        tn = "valid_time" if "valid_time" in dss[0].dims else "time"
        m = xr.concat(dss, dim=tn, data_vars="minimal", coords="minimal", compat="override").sortby(tn)
        m.to_netcdf(str(out) + ".tmp")
        for d in dss:
            d.close()
        os.replace(str(out) + ".tmp", out)
        for p in parts:
            os.remove(p)

    def fetch(name, req, f):
        if f.exists():
            return True
        days = req["day"]
        refused = 0
        for _ in range(300):
            try:
                print(f"requesting {f.name} (days {days[0]}-{days[-1]}, {DOWNLOAD_FORMAT})", flush=True)
                if DOWNLOAD_FORMAT == "grib":
                    g = str(f) + ".grib"
                    cdsapi.Client(quiet=True).retrieve(name, req, g + ".part")
                    os.replace(g + ".part", g)
                    grib_to_netcdf(g, str(f) + ".part")
                    os.remove(g)
                else:
                    cdsapi.Client(quiet=True).retrieve(name, req, str(f) + ".part")
                os.replace(str(f) + ".part", f)
                print("ok", f.name, flush=True)
                return True
            except Exception as err:
                msg = str(err)
                if "403" in msg or "too large" in msg.lower() or "cost limit" in msg.lower():
                    if len(days) > 1:
                        a, b = days[:len(days) // 2], days[len(days) // 2:]
                        fa = f.with_name(f"{f.stem}__{a[0]}-{a[-1]}.nc")
                        fb = f.with_name(f"{f.stem}__{b[0]}-{b[-1]}.nc")
                        if fetch(name, dict(req, day=a), fa) and fetch(name, dict(req, day=b), fb):
                            merge([fa, fb], f)
                            return True
                        return False
                    refused += 1
                    if refused > 3:
                        print(f"FAILED {f.name}: {msg[:200]}", flush=True)
                        return False
                if "queued requests" in msg.lower():   # earlier requests still waiting at Copernicus
                    print(f"queue full at Copernicus, waiting 10 min: {f.name}", flush=True)
                    time.sleep(600)
                    continue
                print(f"waiting and retrying {f.name}: {msg[-300:]}", flush=True)
                time.sleep(180)
        return False

    # Copernicus accepts only a few queued requests per dataset: one sequential stream per dataset
    groups = [[j for j in jobs if j[0] == n] for n in sorted({j[0] for j in jobs})]
    print(f"{len(jobs)} files to download, one request at a time per dataset ({len(groups)} datasets)", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
        ok = all(list(ex.map(lambda g: all([fetch(*j) for j in g]), groups)))
    print("DOWNLOAD DONE" if ok else "SOME DOWNLOADS FAILED - run the same command again")
    return ok


# ----------------------------------------------------------------------------- running
def year_masks(e, label, frac):
    """Stations of a year campaign: terrain-valid at every hour of the year, cached per buffer."""
    import pinn_atmos as pa
    cache = DATA / "masks" / f"{e['season']}_{e['region']}_{label}_b{pa.BUFFER_DEG:g}_h{pa.HISTORY_HOURS}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["masks"], [tuple(v) for v in z["info"]]
    la, lo = REGIONS[e["region"]]
    sps = [month_files(e["region"], m)[1] for m in range(1, 13)]
    pfs = [month_files(e["region"], m)[0] for m in range(1, 13)]
    # one small Domain (first days of January) gives the grid; the year minimum of p_s gives validity
    D = pa.Domain(pfs[:1], sps[:1], la, lo, window=(f"{YEAR}-01-01 00:00", f"{YEAR}-01-02 06:00"))
    sp_min = None
    for f in sps:
        s = pa.Domain.surface_min(f, la, lo)
        sp_min = s if sp_min is None else np.minimum(sp_min, s)

    class Geo:                                  # the station selection only needs geometry and validity
        x, y, levels, ny, nx = D.x, D.y, D.levels, D.ny, D.nx

        @staticmethod
        def valid(it, p):
            return (sp_min / 100.0) >= (float(p) + pa.SURFACE_PRESSURE_MARGIN_HPA)
    masks, info = pa.sensor_masks(Geo, [pa.HISTORY_HOURS], frac, max_fraction=NESTED_MAX_FRACTION.get(e["region"]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, masks=masks, info=np.array(info))
    return masks, info


def gfs_file(region, origin):
    return DATA / "gfs" / f"gfs_{region}_{pd.Timestamp(origin):%Y%m%d%H}.nc"


def gfs0_file(region, origin):
    return DATA / "gfs0" / f"gfs0_{region}_{pd.Timestamp(origin):%Y%m%d%H}.nc"


def gfs_forcing(region, origin, leads, D):
    """u, v (m/s), w (Pa/s), q (kg/kg) of the GFS forecast issued at the origin, at +1..+leads h,
    on the grid of D, as arrays [lead, level, lat, lon], and q of the GFS analysis at the origin
    [level, lat, lon] (used for the humidity change in the first forecast hour)."""
    import xarray as xr
    f = gfs_file(region, origin)
    if not f.exists():
        raise FileNotFoundError(f"GFS file missing ({f.name}); run: python gfs_fetch.py --season <campaign>")
    with xr.open_dataset(f) as g:
        g = g.sel(step=list(range(1, leads + 1)), pressure_level=list(D.levels))
        g = g.sel(latitude=D.lats, longitude=D.lons, method="nearest", tolerance=0.01)
        out = tuple(g[k].transpose("step", "pressure_level", "latitude", "longitude").values.astype(np.float64)
                    for k in ("u", "v", "w", "q"))
    f0 = gfs0_file(region, origin)
    if not f0.exists():
        raise FileNotFoundError(f"GFS analysis file missing ({f0.name}); run: python gfs_fetch.py --season <campaign> --analysis")
    with xr.open_dataset(f0) as g:
        g = g.sel(step=0, pressure_level=list(D.levels))
        g = g.sel(latitude=D.lats, longitude=D.lons, method="nearest", tolerance=0.01)
        q0 = g["q"].transpose("pressure_level", "latitude", "longitude").values.astype(np.float64)
    return out + (q0,)


def run_one(e, label, frac, origin, out_csv, save_fields=False, seeds=None, log=print):
    pa = apply_protocol(e["season"])
    seeds = seeds or pa.SEEDS
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    hist, leads, _, _ = protocol(e["season"])
    pfs, sfs, window = files_for_origin(e, origin, hist, leads)
    missing = [f.name for f in pfs + sfs if not f.exists()]
    if missing:
        raise FileNotFoundError(f"ERA5 files missing ({missing[0]}); run: python run.py download --season {e['season']}")
    la, lo = REGIONS[e["region"]]
    if e.get("data") == "paper":                # whole month, so the station rule matches the paper
        D = pa.Domain(pfs, sfs, la, lo)
    else:
        D = pa.Domain(pfs, sfs, la, lo, window=window)
    if pa.FORCING == "gfs":                     # forecast-window forcing from the GFS run issued at the origin
        D.use_forecast_forcing(D.tidx(origin), *gfs_forcing(e["region"], origin, leads, D))
    meta = dict(Season=e["tag"], Region=e["region"], Setting=label, Fraction=frac or 1.0)
    masks = None
    if frac is not None and e.get("data") == "year":
        masks, info = year_masks(e, label, frac)
        for k, (nc, ns) in enumerate(info):
            meta[f"Candidates_L{k}"] = nc
            meta[f"Stations_L{k}"] = ns
        log(f"  stations per level (700/850/925 hPa): {[s for _, s in info]} of {[c for c, _ in info]}")
    elif frac is not None:
        # stations depend only on geometry and terrain validity over all origins of the month
        oidx = [D.tidx(o) for o in e.get("mask_origins", e["origins"])]
        masks, info = pa.sensor_masks(D, oidx, frac, max_fraction=NESTED_MAX_FRACTION.get(e["region"]))
        for k, (nc, ns) in enumerate(info):
            meta[f"Candidates_L{k}"] = nc
            meta[f"Stations_L{k}"] = ns
        log(f"  stations per level (700/850/925 hPa): {[s for _, s in info]} of {[c for c, _ in info]}")
    save = str(out_csv).replace(".csv", "_fields.npz") if save_fields else None
    rows = pa.run_origin(D, origin, masks, seeds=seeds, log=log, save=save)
    df = pd.DataFrame([dict(meta, **r, Status="ok") for r in rows])
    df.to_csv(str(out_csv) + ".tmp", index=False)
    os.replace(str(out_csv) + ".tmp", out_csv)
    log(f"saved {out_csv}")
    return df


def run_task(season, i, out, stride_h=6, save_fields=False):
    pa = apply_protocol(season)
    e, (label, frac), origin = tasks(season, stride_h)[i]
    fn = task_file(out, e, label, origin)
    if fn.exists():
        print("already done:", fn.name)
        return
    h, f, b, v = protocol(season)
    print(f"task {i}: {e['tag']} {e['region']} {label} {origin} on {pa.device} "
          f"(history {h} h, leads {f} h, buffer {b} deg, variable {v})", flush=True)
    run_one(e, label, frac, origin, fn, save_fields=save_fields)


def forecast(region, stations, origin, season, out):
    """One forecast for any origin inside the downloaded months."""
    exp = [e for e in experiments(season) if e["region"] == region][0]
    label, frac = ("all", None) if stations >= 100 else (f"s{int(stations):02d}", stations / 100.0)
    origin = str(pd.Timestamp(origin))
    fn = task_file(out, exp, label, origin)
    return run_one(exp, label, frac, origin, fn, save_fields=True)


# ----------------------------------------------------------------------------- self-test
def make_synthetic(folder, mountain=True):
    """Small ERA5-like files in which theta is advected exactly by a uniform wind (Q = 0)."""
    import xarray as xr
    from pinn_atmos import KAPPA, LEVELS
    lats = np.arange(41.0, 30.75, -0.25)              # descending, as ERA5
    lons = np.arange(-96.0, -85.75, 0.25)
    times = pd.date_range("2026-07-01", periods=72, freq="h")
    lat0 = 35.5                                         # centre of the training domain used below
    x = (lons + 91.0) * 111.0 * np.cos(np.radians(lat0))
    y = (lats - lat0) * 111.0
    hrs = np.arange(len(times), dtype=float)
    u, v = 30.0, -12.0                                  # km/h
    Tt, Pp, Yy, Xx = np.meshgrid(hrs, LEVELS, y, x, indexing="ij")
    L = 600.0
    xs, ys = Xx - u * Tt, Yy - v * Tt
    theta = 305.0 + 0.02 * (925.0 - Pp) + 3.0 * np.sin(2 * np.pi * xs / L) * np.cos(2 * np.pi * ys / L)
    T = theta * (Pp / 1000.0) ** KAPPA
    q = 0.01 + 0.002 * np.cos(2 * np.pi * xs / L)
    dims = ("valid_time", "pressure_level", "latitude", "longitude")
    ds = xr.Dataset({"t": (dims, T), "u": (dims, np.full(T.shape, u / 3.6)),
                     "v": (dims, np.full(T.shape, v / 3.6)), "w": (dims, np.zeros(T.shape)),
                     "q": (dims, q)},
                    coords={"valid_time": times, "pressure_level": LEVELS, "latitude": lats, "longitude": lons})
    sp = np.full((len(times), len(lats), len(lons)), 101300.0)
    if mountain:
        LA, LO = np.meshgrid(lats, lons, indexing="ij")
        sp -= 20000.0 * np.exp(-((LA - 37.5) ** 2 + (LO + 91.0) ** 2) / 2.0)
    dsp = xr.Dataset({"sp": (("valid_time", "latitude", "longitude"), sp)},
                     coords={"valid_time": times, "latitude": lats, "longitude": lons})
    folder.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(folder / "syn_pressure.nc")
    dsp.to_netcdf(folder / "syn_surface.nc")
    return folder / "syn_pressure.nc", folder / "syn_surface.nc"


def selftest(quick_factor=0.02):
    import torch
    import pinn_atmos as pa
    ok = True
    pf, sf = make_synthetic(HERE / "selftest_data")
    D = pa.Domain(pf, sf, (34.0, 37.0), (-93.0, -89.0))

    # 1. PDE residual of a manufactured linear field
    class Lin(torch.nn.Module):
        def forward(self, c):
            return 300 + 0.01 * c[:, 0] - 0.02 * c[:, 1] + 0.003 * c[:, 2] + 0.4 * c[:, 3]

    class Cst:
        def source_b(self, c, b):
            p = c[:, 2]
            return torch.full_like(p, 0.4 + 25 * 0.01 - 10 * (-0.02) + 4 * 0.003)
    b = {"coords": torch.tensor([[0., 0., 850., 1.], [100., 50., 925., 2.5]], device=pa.device),
         "u": torch.full((2,), 25., device=pa.device), "v": torch.full((2,), -10., device=pa.device),
         "w": torch.full((2,), 4., device=pa.device)}
    r = pa.pde_residual(Lin().to(pa.device), Cst(), b).abs().max().item()
    print(f"[1] manufactured residual max |r| = {r:.2e}", "OK" if r < 1e-4 else "FAILED")
    ok &= r < 1e-4

    # 2. solver against the exact advected field (Q = 0), inner domain
    oi = D.tidx("2026-07-02 12:00:00")
    th0 = np.stack([D.THETA[oi, k] for k in range(3)])
    G = pa.sl_solve(D, th0, oi, None)
    err = [np.sqrt(np.mean((G[h - 1][:, D.INNER] - D.THETA[oi + h][:, D.INNER]) ** 2)) for h in (1, 2, 3)]
    pers = [np.sqrt(np.mean((th0[:, D.INNER] - D.THETA[oi + h][:, D.INNER]) ** 2)) for h in (1, 2, 3)]
    print(f"[2] solver RMSE +1/+2/+3 h: {np.round(err, 4)} K vs persistence {np.round(pers, 3)} K",
          "OK" if err[2] < 1e-3 else "FAILED")
    ok &= err[2] < 1e-3

    # 3. stations: nested and terrain-valid
    oidx = [D.tidx(o) for o in ["2026-07-02 12:00:00", "2026-07-02 18:00:00"]]
    m25, _ = pa.sensor_masks(D, oidx, 0.25, max_fraction=0.25)
    m10, _ = pa.sensor_masks(D, oidx, 0.10, max_fraction=0.25)
    nested = bool(np.all(m25[m10]))
    valid = all(np.all(D.valid(it, p)[m25[k]]) for it in range(oidx[0] - pa.HISTORY_HOURS, oidx[1] + 1)
                for k, p in enumerate(D.levels))
    print(f"[3] stations nested: {nested}, terrain-valid: {valid}", "OK" if nested and valid else "FAILED")
    ok &= nested and valid

    # 4. end-to-end with short training, all points and 10% stations
    pa.STEP_FACTOR = quick_factor
    for name, masks in [("all points", None), ("10% stations", m10)]:
        t = time.time()
        df = pd.DataFrame(pa.run_origin(D, "2026-07-02 12:00:00", masks, seeds=(101,), log=lambda s: None))
        cols = [f"{k}_RMSE_K" for k in pa.METHODS]
        good = bool(np.isfinite(df[cols].values).all() and len(df) == 3)
        print(f"[4] {name}: {len(df)} rows, finite={good}, {time.time() - t:.0f} s; +3 h RMSE (K):",
              {k: round(float(df[k + '_RMSE_K'].iloc[-1]), 3) for k in pa.METHODS})
        ok &= good
    pa.STEP_FACTOR = 1.0
    print("SELFTEST PASSED" if ok else "SELFTEST FAILED")
    return ok


def selftest2(quick_factor=0.02):
    """Checks of the version-2 code: 24-h history and 6-h leads, cropping, split files,
    humidity mode, and that future target values cannot reach any forecast."""
    import pinn_atmos as pa
    ok = True
    pf, sf = make_synthetic(HERE / "selftest_data")
    origin = "2026-07-02 12:00:00"
    la, lo = (34.0, 37.0), (-93.0, -89.0)

    # 5. solver exactness with the new protocol, before and after cropping the grid
    for buf in (3.0, 2.0):
        pa.configure(history=24, leads=6, buffer=buf, variable="theta")
        D = pa.Domain(pf, sf, la, lo)
        oi = D.tidx(origin)
        th0 = np.stack([D.THETA[oi, k] for k in range(3)])
        G = pa.sl_solve(D, th0, oi, None)
        err = np.sqrt(np.mean((G[-1][:, D.INNER] - D.THETA[oi + 6][:, D.INNER]) ** 2))
        if buf == 3.0:
            good = err < 2e-3
            print(f"[5] buffer {buf:g} (cropped): grid {D.ny}x{D.nx}, solver +6 h RMSE {err:.1e} K",
                  "OK" if good else "FAILED")
            ok &= good
        else:   # information only: too narrow a buffer lets inflow from the edge reach the domain
            print(f"[5] buffer {buf:g}: grid {D.ny}x{D.nx}, solver +6 h RMSE {err:.1e} K "
                  "(larger, as expected: edge inflow reaches the evaluation area)")

    # 6. the same window read from two files split in time equals the single file
    import xarray as xr
    ds, dsp = xr.open_dataset(pf), xr.open_dataset(sf)
    d = HERE / "selftest_data"
    cut = pd.Timestamp("2026-07-02 06:00")
    ds.sel(valid_time=slice(None, cut)).to_netcdf(d / "a_p.nc")
    ds.sel(valid_time=slice(cut + pd.Timedelta(hours=1), None)).to_netcdf(d / "b_p.nc")
    dsp.sel(valid_time=slice(None, cut)).to_netcdf(d / "a_s.nc")
    dsp.sel(valid_time=slice(cut + pd.Timedelta(hours=1), None)).to_netcdf(d / "b_s.nc")
    pa.configure(buffer=3.0)
    win = (pd.Timestamp(origin) - pd.Timedelta(hours=25), pd.Timestamp(origin) + pd.Timedelta(hours=6))
    D1 = pa.Domain([d / "a_p.nc", d / "b_p.nc"], [d / "a_s.nc", d / "b_s.nc"], la, lo, window=win)
    D0 = pa.Domain(pf, sf, la, lo)
    i0, i1 = D0.tidx(origin), D1.tidx(origin)
    same = np.allclose(D1.THETA[i1 - 24:i1 + 7], D0.THETA[i0 - 24:i0 + 7]) and len(D1.times) == 32
    print(f"[6] split files + time window: {len(D1.times)} hours, identical fields: {same}", "OK" if same else "FAILED")
    ok &= same

    # 7. end to end, temperature and humidity: finite scores for all six leads, and forecasts
    #    unchanged when every future value of the target (and, for q, of humidity) is replaced
    pa.STEP_FACTOR = quick_factor
    for var in ("theta", "q"):
        pa.configure(history=24, leads=6, buffer=3.0, variable=var)
        preds = []
        for spoil in (False, True):
            D = pa.Domain(pf, sf, la, lo)
            oi = D.tidx(origin)
            if spoil:
                D.THETA[oi + 1:] += 50.0
                if var == "q":
                    D.Q[oi + 1:] += 0.5
            f = d / f"pred_{var}_{int(spoil)}.npz"
            rows = pa.run_origin(D, origin, None, seeds=(101,), log=lambda s: None, save=str(f))
            z = np.load(f)
            preds.append({k: z[f"pred_{k}"] for k in pa.METHODS})
        df = pd.DataFrame(rows)
        finite = bool(np.isfinite(df[[f"{k}_RMSE_K" for k in pa.METHODS]].values).all()) and len(df) == 6
        noleak = all(np.allclose(preds[0][k], preds[1][k], atol=1e-5) for k in pa.METHODS)
        print(f"[7] {var}: {len(df)} leads, finite={finite}, forecasts independent of future values={noleak}",
              "OK" if finite and noleak else "FAILED")
        ok &= finite and noleak
    # 8. protocol of the paper: fixed network time scale, history-stage steps scaled with
    #    the history; finite scores and no use of future values
    pa.configure(history=24, leads=6, buffer=3.0, variable="theta", tau_scale=12, scale_stage_a=True)
    preds = []
    for spoil in (False, True):
        D = pa.Domain(pf, sf, la, lo)
        oi = D.tidx(origin)
        if spoil:
            D.THETA[oi + 1:] += 50.0
        f = d / f"pred_rev_{int(spoil)}.npz"
        rows = pa.run_origin(D, origin, None, seeds=(101,), log=lambda s: None, save=str(f))
        z = np.load(f)
        preds.append({k: z[f"pred_{k}"] for k in pa.METHODS})
    df = pd.DataFrame(rows)
    good = (len(df) == 6 and bool(np.isfinite(df[[f"{k}_RMSE_K" for k in pa.METHODS]].values).all())
            and all(np.allclose(preds[0][k], preds[1][k], atol=1e-5) for k in pa.METHODS))
    print(f"[8] protocol of the paper end to end: finite, no future values used: {good}; "
          f"stage-A steps {int(df.StageA_steps[0])}, time scale {df.Tau_scale_h[0]:g} h", "OK" if good else "FAILED")
    ok &= good
    pa.STEP_FACTOR = 1.0
    pa.configure(history=12, leads=3, buffer=4.0, variable="theta", tau_scale=None,
                 scale_stage_a=False)
    print("SELFTEST2 PASSED" if ok else "SELFTEST2 FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "selftest2", "download", "count", "list", "task", "forecast"])
    ap.add_argument("--season", default="summer", choices=SEASON_CHOICES)
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results" / "raw"))
    ap.add_argument("--stride", type=int, default=6, help="hours between forecast origins")
    ap.add_argument("--save-fields", action="store_true", help="also save forecast fields (.npz) for maps")
    ap.add_argument("--quick", type=float, default=0.0, help="multiply training steps (short test run)")
    ap.add_argument("--region", choices=list(REGIONS), default="OK")
    ap.add_argument("--stations", type=float, default=10, help="station percentage; 100 = all points")
    ap.add_argument("--origin", default="2026-08-08 18:00")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    if a.quick:
        import pinn_atmos as pa
        pa.STEP_FACTOR = a.quick
    if a.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    if a.cmd == "selftest2":
        sys.exit(0 if selftest2() else 1)
    elif a.cmd == "download":
        sys.exit(0 if download(a.season) else 1)
    elif a.cmd == "count":
        print(len(tasks(a.season, a.stride)))
    elif a.cmd == "list":
        for i, (e, (label, _), o) in enumerate(tasks(a.season, a.stride)):
            print(i, e["region"], label, o)
    elif a.cmd in ("task", "forecast"):
        try:
            if a.cmd == "task":
                run_task(a.season, a.task, a.out, a.stride, a.save_fields)
            else:
                forecast(a.region, a.stations, a.origin, a.season, a.out)
        except Exception:
            traceback.print_exc()
            print("TASK FAILED")
            sys.exit(1)


if __name__ == "__main__":
    main()
