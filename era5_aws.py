"""Download one year (2025) of hourly ERA5 from the public cloud copy of ERA5
(Earthmover Icechunk store on the Registry of Open Data on AWS; no account and no queue).

    python era5_aws.py explore          # list groups, variables and coordinates
    python era5_aws.py fetch            # write data/year/era5_<R>_2025-MM_{pressure,surface}.nc
    python era5_aws.py fetch --regions OK

Files have the same layout as the Copernicus downloads (valid_time, pressure_level,
latitude, longitude; t, u, v, w, q in pressure files; sp in surface files), so run.py
uses them unchanged. Each variable is read for the whole year at once and split into months.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

LEVELS = [700, 850, 925]
PRESSURE_VARS = {"t": ["t", "temperature", "air_temperature"],
                 "u": ["u", "u_component_of_wind", "eastward_wind"],
                 "v": ["v", "v_component_of_wind", "northward_wind"],
                 "w": ["w", "vertical_velocity", "lagrangian_tendency_of_air_pressure"],
                 "q": ["q", "specific_humidity"]}
SURFACE_VARS = {"sp": ["sp", "surface_pressure", "surface_air_pressure"]}
COORDS = {"time": ["valid_time", "time"], "level": ["pressure_level", "level", "isobaricInhPa", "plev"],
          "lat": ["latitude", "lat"], "lon": ["longitude", "lon"]}


def open_group(group):
    import icechunk
    import xarray as xr
    st = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="icechunkV2",
                             region="us-east-1", anonymous=True)
    session = icechunk.Repository.open(st).readonly_session("main")
    return xr.open_zarr(session.store, group=group, consolidated=False, chunks=None)


def pick(names, avail, what):
    for n in names:
        if n in avail:
            return n
    raise KeyError(f"no {what} among {sorted(avail)}")


def explore():
    for g in ["single/temporal", "pressure/temporal", "single/spatial", "pressure/spatial"]:
        try:
            ds = open_group(g)
        except Exception as e:                                  # noqa: BLE001
            print(f"{g}: cannot open ({e})")
            continue
        print(f"\n== {g}")
        print("coords:", {k: (ds[k].size, str(ds[k].values[:2]), str(ds[k].values[-1:])) for k in ds.coords
                          if ds[k].ndim == 1})
        print("variables:", sorted(ds.data_vars))
        v = next(iter(ds.data_vars))
        print("chunks of", v, ":", ds[v].encoding.get("chunks"))


def region_box(region, buf):
    la, lo = run.REGIONS[region]
    return (la[0] - buf, la[1] + buf), (lo[0] - buf, lo[1] + buf)


def subset(ds, var, region, buf, year, level_name=None):
    """One variable, one region, the whole year, as a numpy-backed DataArray."""
    t = pick(COORDS["time"], ds.coords, "time")
    a = pick(COORDS["lat"], ds.coords, "latitude")
    o = pick(COORDS["lon"], ds.coords, "longitude")
    (la0, la1), (lo0, lo1) = region_box(region, buf)
    lat, lon = ds[a].values, ds[o].values
    lon360 = lon.min() >= 0
    l0, l1 = (lo0 % 360, lo1 % 360) if lon360 else (lo0, lo1)
    eps = 1e-6
    ilat = np.where((lat >= la0 - eps) & (lat <= la1 + eps))[0]
    ilon = np.where((lon >= l0 - eps) & (lon <= l1 + eps))[0]
    sel = {a: ilat, o: ilon}
    times = pd.DatetimeIndex(ds[t].values)
    it = np.where((times >= pd.Timestamp(f"{year}-01-01")) & (times < pd.Timestamp(f"{year + 1}-01-01")))[0]
    sel[t] = it
    da = ds[var]
    if level_name:
        levs = ds[level_name].values
        il = [int(np.argmin(np.abs(levs - L))) for L in LEVELS]
        if not np.allclose(levs[il], LEVELS):
            raise ValueError(f"levels {LEVELS} not all in {levs}")
        sel[level_name] = il
    da = da.isel(sel).load()
    ren = {t: "valid_time", a: "latitude", o: "longitude"}
    if level_name:
        ren[level_name] = "pressure_level"
    da = da.rename(ren)
    if lon360:
        da = da.assign_coords(longitude=((da.longitude.values + 180.0) % 360.0) - 180.0)
    return da.sortby("latitude").sortby("longitude").astype(np.float32)


def fetch(regions, year, buf, overwrite):
    import xarray as xr
    dp, ds_ = open_group("pressure/temporal"), open_group("single/temporal")
    lev = pick(COORDS["level"], dp.coords, "pressure level")
    pvars = {k: pick(v, dp.data_vars, k) for k, v in PRESSURE_VARS.items()}
    svars = {k: pick(v, ds_.data_vars, k) for k, v in SURFACE_VARS.items()}
    print("pressure variables:", pvars, "| surface:", svars, "| level coordinate:", lev, flush=True)
    for region in regions:
        todo = [m for m in range(1, 13)
                if overwrite or not all(f.exists() for f in run.month_files(region, m))]
        if not todo:
            print(f"{region}: all 12 months present", flush=True)
            continue
        print(f"{region}: reading {year} (buffer {buf:g} deg) ...", flush=True)
        tmp = run.DATA / "year" / f"_tmp_{region}"
        tmp.mkdir(parents=True, exist_ok=True)
        for k, n in list(pvars.items()) + list(svars.items()):
            if (tmp / f"{k}_12.nc").exists():
                continue
            da = subset(dp if k in pvars else ds_, n, region, buf, year, lev if k in pvars else None)
            print(f"  {k}: {dict(da.sizes)}", flush=True)
            for m in range(1, 13):
                a = pd.Timestamp(f"{year}-{m:02d}-01")
                b = a + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)
                da.sel(valid_time=slice(a, b)).rename(k).to_dataset().to_netcdf(tmp / f"{k}_{m:02d}.nc")
            del da
        for m in todo:
            pf, sf = run.month_files(region, m)
            pf.parent.mkdir(parents=True, exist_ok=True)
            p = xr.merge([xr.load_dataset(tmp / f"{k}_{m:02d}.nc") for k in pvars]).load()
            s = xr.load_dataset(tmp / f"sp_{m:02d}.nc").load()
            nh = p.sizes["valid_time"]
            if nh < 24 * pd.Timestamp(f"{year}-{m:02d}-01").days_in_month:
                raise RuntimeError(f"{region} {year}-{m:02d}: only {nh} hours")
            p.to_netcdf(str(pf) + ".part")
            s.to_netcdf(str(sf) + ".part")
            Path(str(pf) + ".part").replace(pf)
            Path(str(sf) + ".part").replace(sf)
            print(f"ok {pf.name} ({nh} h), {sf.name}", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    print("DOWNLOAD DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["explore", "fetch"])
    ap.add_argument("--regions", nargs="*", default=["OK", "AL", "MT"])
    ap.add_argument("--year", type=int, default=run.YEAR)
    ap.add_argument("--buffer", type=float, default=run.YEAR_DOWNLOAD_BUFFER)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    explore() if a.cmd == "explore" else fetch(a.regions, a.year, a.buffer, a.overwrite)
