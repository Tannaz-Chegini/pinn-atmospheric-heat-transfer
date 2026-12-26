"""Figures 2-6 of the paper from the per-forecast results (yearL) and the weather descriptors.

    python analysis/make_figures.py     # writes results/figures/
"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
OUT = RES / "figures"
def load(campaign):
    """Per-forecast results of a campaign, averaged over the two seeds (one row per origin and lead)."""
    df = pd.read_csv(RES / "per_forecast" / f"{campaign}.csv.gz"); assert (df.Status == "ok").all()
    cols = [c for c in df.columns if c.endswith("_RMSE_K") or "_RMSE_K_" in c]
    keys = [k for k in ["Region", "Setting", "Origin", "Lead_h"] if k in df.columns]
    return df.groupby(keys)[cols].mean().reset_index()
g = load("yearL"); _m = pd.to_datetime(g.Origin).dt.month
g["season"] = _m.map(lambda m: "DJF" if m in (12, 1, 2) else "MAM" if m < 6 else "JJA" if m < 9 else "SON"); g["Origin"] = pd.to_datetime(g.Origin).astype(str)
rg = pd.read_csv(RES / "regimes_yearL.csv"); rg["Origin"] = pd.to_datetime(rg.Origin).astype(str)
G = g.merge(rg, on=["Region", "Origin"])
M = ["PINNstage", "TendencyNN", "Solver", "Persistence", "NN"]
LAB = {"PINNstage": "PINN", "TendencyNN": "Tendency NN", "Solver": "Solver", "Persistence": "Persistence", "NN": "NN"}
COL = {"PINNstage": "#257de0", "TendencyNN": "#f47230", "Solver": "#00b894", "Persistence": "#f2a600", "NN": "#ee7fac"}
OTH = ["Persistence", "NN", "TendencyNN", "Solver"]
RN = {"OK": "Oklahoma", "AL": "Alabama", "MT": "Montana"}
R = lambda m: m + "_RMSE_K"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#999999", "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919"})
def gain(d):
    r = {m: d[R(m)].mean() for m in M}; b = min(OTH, key=lambda m: r[m])
    return 100 * (r[b] - r["PINNstage"]) / r[b]
figs = []
leads = range(1, 13)

# Fig 2: RMSE vs lead (s10)
f, ax = plt.subplots(1, 3, figsize=(7.5, 2.6), sharey=False)
for a, reg in zip(ax, ["OK", "AL", "MT"]):
    d = g[(g.Region == reg) & (g.Setting == "s10")].groupby("Lead_h")[[R(m) for m in M]].mean()
    for m in M[::-1]:
        a.plot(d.index, d[R(m)], color=COL[m], lw=2.4 if m == "PINNstage" else 1.6, marker="o", ms=3, label=LAB[m])
    a.set_title(RN[reg], fontsize=9.5); a.set_xlabel("Lead time (h)"); a.set_xticks([1, 3, 6, 9, 12])
ax[0].set_ylabel("RMSE (K)")
h, l = ax[0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.06))
f.tight_layout(); figs.append(("Fig2_rmse_vs_lead", f))

# Fig 2b: gain vs best other, all settings
f, ax = plt.subplots(1, 3, figsize=(7.5, 2.5), sharey=True)
for a, reg in zip(ax, ["OK", "AL", "MT"]):
    sets = ["s05", "s10", "s25", "all"] if reg == "OK" else ["s10", "all"]
    sc = {"s05": "#6a4ce2", "s10": "#257de0", "s25": "#00b894", "all": "#191919"}
    for s_ in sets:
        d = g[(g.Region == reg) & (g.Setting == s_)]
        y = [gain(d[d.Lead_h == L]) for L in leads]
        a.plot(list(leads), y, color=sc[s_], lw=1.8, marker="o", ms=3, label={"s05": "5% stations", "s10": "10%", "s25": "25%", "all": "all grid points"}[s_])
    a.axhline(0, color="#666666", lw=0.8); a.set_title(RN[reg], fontsize=9.5); a.set_xlabel("Lead time (h)"); a.set_xticks([1, 3, 6, 9, 12])
    a.legend(frameon=False, fontsize=7.5, loc="lower right")
ax[0].set_ylabel("PINN gain over best\nother method (%)")
f.tight_layout(); figs.append(("Fig3_gain_by_setting", f))

# Fig 4: distribution of paired differences (PINN - best-on-average other), s10
f, ax = plt.subplots(1, 3, figsize=(7.5, 2.6), sharey=False)
for a, reg in zip(ax, ["OK", "AL", "MT"]):
    data, wins = [], []
    for L in [1, 3, 6, 9, 12]:
        d = g[(g.Region == reg) & (g.Setting == "s10") & (g.Lead_h == L)]
        r = {m: d[R(m)].mean() for m in OTH}; b = min(r, key=r.get)
        diff = d[R(b)] - d[R("PINNstage")]
        data.append(diff.values); wins.append(100 * (diff > 0).mean())
    bp = a.boxplot(data, positions=range(5), widths=0.5, showfliers=False, patch_artist=True,
                   medianprops=dict(color="#191919"), boxprops=dict(facecolor="#cfe3f9", edgecolor="#257de0"),
                   whiskerprops=dict(color="#257de0"), capprops=dict(color="#257de0"))
    a.axhline(0, color="#666666", lw=0.8)
    a.set_xticks(range(5)); a.set_xticklabels(["1", "3", "6", "9", "12"]); a.set_xlabel("Lead time (h)")
    for i, w in enumerate(wins):
        a.text(i, 1.02, f"{w:.0f}%", transform=a.get_xaxis_transform(), ha="center", fontsize=7.5, color="#666666")
    a.set_title(RN[reg], fontsize=9.5, pad=14)
ax[0].set_ylabel("Error of best other method\nminus PINN error (K)")
f.text(0.5, -0.02, "Boxes: 25-75% of forecasts, whiskers 1.5 IQR; numbers above: share of forecasts in which the PINN is more accurate", ha="center", fontsize=7, color="#666666")
f.tight_layout(); figs.append(("Fig4_paired_differences", f))

# Fig 5: season x lead heatmap of gain (s10)
SE = ["DJF", "MAM", "JJA", "SON"]; LL = [3, 6, 9, 12]
f, ax = plt.subplots(1, 3, figsize=(7.8, 2.4))
for a, reg in zip(ax, ["OK", "AL", "MT"]):
    Z = np.array([[gain(g[(g.Region == reg) & (g.Setting == "s10") & (g.season == s_) & (g.Lead_h == L)]) for L in LL] for s_ in SE])
    im = a.imshow(Z, cmap="RdBu", vmin=-40, vmax=40, aspect="auto")
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{Z[i, j]:+.0f}", ha="center", va="center", fontsize=7.5, color="#191919" if abs(Z[i, j]) < 28 else "white")
    a.set_xticks(range(4)); a.set_xticklabels(LL); a.set_yticks(range(4))
    a.set_yticklabels(["Winter", "Spring", "Summer", "Autumn"] if reg == "OK" else [])
    a.set_xlabel("Lead time (h)"); a.set_title(RN[reg], fontsize=9.5); a.grid(False)
cb = f.colorbar(im, ax=ax, shrink=0.9, pad=0.02); cb.set_label("PINN gain (%)")
figs.append(("Fig5_season_gain", f))

# Fig 6: weather regimes (terciles) at 6 and 12 h
f, ax = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True)
for a, (var, name) in zip(ax, [("adv850", "Horizontal temperature transport at 850 hPa"), ("q850", "Humidity at 850 hPa")]):
    G["bin"] = G.groupby("Region")[var].transform(lambda x: pd.qcut(x, 3, labels=["low", "mid", "high"]))
    w = 0.12; x0 = np.arange(3)
    k = 0
    for reg, c in zip(["OK", "AL", "MT"], ["#257de0", "#f47230", "#00b894"]):
        for L, alpha in [(6, 0.55), (12, 1.0)]:
            y = [gain(G[(G.Region == reg) & (G.Setting == "s10") & (G.Lead_h == L) & (G.bin == b_)]) for b_ in ["low", "mid", "high"]]
            a.bar(x0 + (k - 2.5) * w, y, w * 0.9, color=c, alpha=alpha, label=f"{RN[reg]}, {L} h")
            k += 1
    a.axhline(0, color="#666666", lw=0.8); a.set_xticks(x0); a.set_xticklabels(["lowest third", "middle third", "highest third"])
    a.set_title(name, fontsize=9)
ax[0].set_ylabel("PINN gain (%)"); ax[1].legend(frameon=False, fontsize=7, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
f.tight_layout(); figs.append(("Fig6_weather_regimes", f))

# Fig 7: Montana by level
f, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True)
for a, lev in zip(ax, [700, 850]):
    d = g[(g.Region == "MT") & (g.Setting == "s10")].groupby("Lead_h")[[f"{m}_RMSE_K_{lev}" for m in M]].mean()
    for m in ["Persistence", "TendencyNN", "Solver", "PINNstage"]:
        a.plot(d.index, d[f"{m}_RMSE_K_{lev}"], color=COL[m], lw=2.4 if m == "PINNstage" else 1.6, marker="o", ms=3, label=LAB[m])
    a.set_title(f"Montana, {lev} hPa", fontsize=9.5); a.set_xlabel("Lead time (h)"); a.set_xticks([1, 3, 6, 9, 12])
ax[0].set_ylabel("RMSE (K)"); ax[1].legend(frameon=False, fontsize=7.5)
f.tight_layout(); figs.append(("Fig7_montana_levels", f))

with PdfPages(f"{OUT}/all_figures.pdf") as pdf:
    for n, fig in figs:
        nm = {"Fig2_rmse_vs_lead":"fig_lead","Fig4_paired_differences":"fig_dist","Fig5_season_gain":"fig_season","Fig6_weather_regimes":"fig_weather","Fig7_montana_levels":"fig_montana"}.get(n)
        if nm:   # the figures of the paper, also collected in all_figures.pdf
            pdf.savefig(fig, bbox_inches="tight"); fig.savefig(f"{OUT}/{nm}.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/{nm}.png", dpi=170, bbox_inches="tight")
print("done", [n for n, _ in figs])
