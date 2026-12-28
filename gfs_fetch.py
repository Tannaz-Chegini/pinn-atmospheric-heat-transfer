"""Download the GFS forecast forcing (u, v, w, q at 700/850/925 hPa, +1..+L h) for every origin of a
campaign from the public NOAA GFS archive on AWS (bucket noaa-gfs-bdp-pds, 0.25 degree, no account).
Only the needed GRIB messages are read (HTTP byte ranges from the .idx files).

    python gfs_fetch.py check                  # one origin: download, decode and compare with ERA5
    python gfs_fetch.py --season yearG         # all origins -> data/gfs/gfs_<R>_<YYYYMMDDHH>.nc
    python gfs_fetch.py --season yearG --analysis   # analysis (+0 h) -> data/gfs0/gfs0_<R>_<YYYYMMDDHH>.nc
"""
import argparse
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

BASE = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
VARS = {"UGRD": "u", "VGRD": "v", "VVEL": "w", "SPFH": "q"}
LEVELS = [700, 850, 925]
PAD = 1.0                                   # degrees beyond the training domain
DECODE_LOCK = threading.Lock()              # the GRIB decoder is not thread-safe


def url(origin, fh):
    t = pd.Timestamp(origin)
    return f"{BASE}/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f{fh:03d}"


def byte_ranges(idx_text):
    """(start, end) byte ranges of the wanted messages, from the text of a .idx file."""
    lines = [ln.split(":") for ln in idx_text.strip().splitlines() if ln.strip()]
    offs = [int(p[1]) for p in lines]
    out = []
    for k, p in enumerate(lines):
        var, lev = p[3], p[4]
        if var in VARS and lev in {f"{L} mb" for L in LEVELS}:
            end = offs[k + 1] - 1 if k + 1 < len(lines) else None
            out.append((var, lev, offs[k], end))
    return out


def get(session, u, rng=None, tries=5):
    for a in range(tries):
        try:
            h = {"Range": f"bytes={rng[0]}-{'' if rng[1] is None else rng[1]}"} if rng else {}
            r = session.get(u, headers=h, timeout=60)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(u)
        except FileNotFoundError:
            raise
        except Exception:                                        # noqa: BLE001
            pass
        time.sleep(2 * (a + 1))
    raise RuntimeError(f"download failed: {u}")


def boxes():
    out = {}
    for r, (la, lo) in run.REGIONS.items():
        b = run.YEAR_DOWNLOAD_BUFFER + PAD
        out[r] = ((la[0] - b, la[1] + b), (lo[0] - b, lo[1] + b))
    return out


def fetch_origin(session, origin, leads, regions, steps=None):
    """Returns {region: xarray.Dataset(step, pressure_level, latitude, longitude)}."""
    import xarray as xr
    per_step = []
    for fh in (steps if steps is not None else range(1, leads + 1)):
        u = url(origin, fh)
        rngs = byte_ranges(get(session, u + ".idx").decode())
        want = ["SPFH"] if fh == 0 else list(VARS)          # the analysis is needed for humidity only
        rngs = [x for x in rngs if x[0] in want]
        if len(rngs) != len(want) * len(LEVELS):
            raise RuntimeError(f"{u}: found {len(rngs)} of {len(want) * len(LEVELS)} messages")
        blob = b"".join(get(session, u, (s, e)) for _, _, s, e in rngs)
        with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as f:
            f.write(blob)
            fn = f.name
        try:
            with DECODE_LOCK:
                ds = xr.open_dataset(fn, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
        finally:
            Path(fn).unlink(missing_ok=True)
        ds = ds.rename({"isobaricInhPa": "pressure_level"})[[VARS[v] for v in want]]
        ds = ds.drop_vars([c for c in ds.coords if c not in ("pressure_level", "latitude", "longitude")])
        ds = ds.assign_coords(longitude=((ds.longitude + 180.0) % 360.0) - 180.0).sortby("longitude").sortby("latitude")
        per_step.append(ds.expand_dims(step=[fh]))
    full = xr.concat(per_step, "step")
    out = {}
    for r, ((la0, la1), (lo0, lo1)) in boxes().items():
        if r in regions:
            out[r] = full.sel(latitude=slice(la0, la1), longitude=slice(lo0, lo1)).astype(np.float32)
    return out


def campaign_origins(season):
    regs = {}
    for e, _, o in run.tasks(season):
        regs.setdefault(pd.Timestamp(o), set()).add(e["region"])
    return regs


def fetch_all(season, workers, analysis=False):
    import requests
    leads = run.CAMPAIGNS[season]["protocol"][1]
    target = run.gfs0_file if analysis else run.gfs_file
    steps = [0] if analysis else None
    todo = []
    for o, regs in sorted(campaign_origins(season).items()):
        need = [r for r in regs if not target(r, o).exists()]
        if need:
            todo.append((o, need))
    print(f"{len(todo)} origins to download ({'analysis only' if analysis else f'{leads} forecast hours each'})",
          flush=True)
    target(next(iter(run.REGIONS)), "2025-01-01").parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    done = 0

    def job(o, need):
        res = fetch_origin(session, o, leads, need, steps)
        for r, ds in res.items():
            f = target(r, o)
            with DECODE_LOCK:                   # netCDF writing is not thread-safe either
                ds.to_netcdf(str(f) + ".part")
            Path(str(f) + ".part").replace(f)
        return o

    failed = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, o, need): o for o, need in todo}
        for fu in as_completed(futs):
            try:
                fu.result()
                done += 1
                if done % 20 == 0 or done == len(todo):
                    print(f"  {done}/{len(todo)} origins", flush=True)
            except Exception as err:                             # noqa: BLE001
                failed.append(futs[fu])
                print(f"  failed {futs[fu]}: {str(err)[-200:]}", flush=True)
    print("GFS DONE" if not failed else f"GFS finished with {len(failed)} failures; run the command again",
          flush=True)


def check():
    """One origin: download, decode, and compare GFS +1 h winds with ERA5 at the same hour."""
    import requests
    import xarray as xr
    o = pd.Timestamp("2025-03-10 12:00")
    res = fetch_origin(requests.Session(), o, 3, ["OK"])["OK"]
    print(res)
    pf = run.month_files("OK", 3)[0]
    e = xr.open_dataset(pf).sortby("latitude").sortby("longitude")
    e = e.sel(valid_time=o + pd.Timedelta(hours=1), pressure_level=850)
    g = res.sel(step=1, pressure_level=850).sel(latitude=e.latitude, longitude=e.longitude,
                                                  method="nearest", tolerance=0.01)
    for k in ("u", "v", "q"):
        d = (g[k] - e[k]).values
        print(f"{k} at 850 hPa, +1 h: mean ERA5 {float(e[k].mean()):.4g}, mean GFS {float(g[k].mean()):.4g}, "
              f"RMS difference {float(np.sqrt(np.nanmean(d ** 2))):.4g}")
    print("CHECK DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="fetch", choices=["fetch", "check"])
    ap.add_argument("--season", default="yearG")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analysis", action="store_true", help="download the analysis (+0 h) instead")
    a = ap.parse_args()
    check() if a.cmd == "check" else fetch_all(a.season, a.workers, a.analysis)
