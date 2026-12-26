"""Figure 7: one typical 12-h forecast per region at 850 hPa (PINN and Tendency NN errors, ERA5 contours).

The field files in results/maps come from run.py task --season yearL --save-fields for these origins.
"""
import numpy as np, glob, matplotlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
matplotlib.use("Agg"); import matplotlib.pyplot as plt
CASES = [("OK", "Oklahoma", "2025-03-11T180000", "11 Mar 2025 18 UTC"),
         ("AL", "Alabama", "2025-08-26T060000", "26 Aug 2025 06 UTC"),
         ("MT", "Montana", "2025-11-18T000000", "18 Nov 2025 00 UTC")]
LEAD, LI = 12, 1
cases = [c for c in CASES if glob.glob(f"{RES}/maps/yearL_{c[0]}__s10__{c[2]}_fields.npz")]
plt.rcParams.update({"font.size": 8})
f, ax = plt.subplots(2, len(cases), figsize=(2.6 * len(cases) + 0.8, 4.4), constrained_layout=True, squeeze=False)
vmax = 5.0
for j, (reg, name, tag, when) in enumerate(cases):
    z = np.load(glob.glob(f"{RES}/maps/yearL_{reg}__s10__{tag}_fields.npz")[0])
    m = z["meta"]; tau = np.rint(z["coords"][:, 3]).astype(int); lats, lons = z["lats"], z["lons"]
    sel = (tau == LEAD) & (m[:, 1] == LI); iy, ix = m[sel, 2], m[sel, 3]
    def grid(v):
        G = np.full((len(lats), len(lons)), np.nan); G[iy, ix] = v[sel]; return G
    T = grid(z["T_true"]) - 273.15
    ys, xs = np.where(~np.isnan(T)); sl = (slice(ys.min() - 1, ys.max() + 2), slice(xs.min() - 1, xs.max() + 2))
    LA, LO = lats[sl[0]], lons[sl[1]]
    alls = tau == LEAD
    for i, (k, nm) in enumerate([("PINNstage", "PINN"), ("TendencyNN", "Tendency NN")]):
        a = ax[i, j]; E = np.abs(grid(z[f"pred_{k}"]) - 273.15 - T)
        im = a.pcolormesh(LO, LA, E[sl], cmap="OrRd", vmin=0, vmax=vmax, shading="nearest")
        cs = a.contour(LO, LA, T[sl], levels=8, colors="#3a3a3a", linewidths=0.6)
        a.clabel(cs, fontsize=6, fmt="%.0f")
        r = float(np.sqrt(np.mean((z[f"pred_{k}"][alls] - z["T_true"][alls]) ** 2)))
        a.set_title((f"{name}, {when}\n" if i == 0 else "") + f"{nm}: RMSE {r:.2f} K (all levels)", fontsize=8)
        a.set_aspect(1 / np.cos(np.deg2rad(LA.mean()))); a.tick_params(labelsize=6.5)
        if i == 1: a.set_xlabel("Longitude")
        if j == 0: a.set_ylabel("Latitude")
cb = f.colorbar(im, ax=ax, shrink=0.8, label="absolute error at 850 hPa (K)", extend="max")
f.savefig(RES / "figures" / "fig_map.png", dpi=200, bbox_inches="tight"); f.savefig(RES / "figures" / "fig_map.pdf", bbox_inches="tight")
print([c[0] for c in cases])
