"""Tables of the paper and the Supporting Information (LaTeX) from the per-forecast results.

    python analysis/make_tables.py      # writes results/tables/tables.tex and main_stats.csv
"""
import pandas as pd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
from scipy.stats import wilcoxon
def load(campaign):
    """Per-forecast results of a campaign, averaged over the two seeds (one row per origin and lead)."""
    df = pd.read_csv(RES / "per_forecast" / f"{campaign}.csv.gz"); assert (df.Status == "ok").all()
    cols = [c for c in df.columns if c.endswith("_RMSE_K") or "_RMSE_K_" in c]
    keys = [k for k in ["Region", "Setting", "Origin", "Lead_h"] if k in df.columns]
    return df.groupby(keys)[cols].mean().reset_index()
rng = np.random.default_rng(0)
M = ["Persistence", "NN", "TendencyNN", "Solver", "PINNstage"]; OTH = M[:4]; R = lambda m: m + "_RMSE_K"
NAME = {"Persistence": "Persistence", "NN": "NN", "TendencyNN": "Tendency NN", "Solver": "Solver", "PINNstage": "PINN"}
RN = {"OK": "Oklahoma", "AL": "Alabama", "MT": "Montana"}; SL = {"all": "all", "s25": "25\\%", "s10": "10\\%", "s05": "5\\%"}
g = load("yearL"); g["week"] = pd.to_datetime(g.Origin).dt.isocalendar().week.astype(int)
LEADS = [1, 3, 6, 9, 12]
def best(d):
    r = {m: d[R(m)].mean() for m in OTH}; return min(r, key=r.get)
def I(a, b): return 100 * (1 - a.mean() / b.mean())
def boot(d, b, n=4000):
    """Week-block bootstrap of the improvement over method b (weeks resampled with replacement)."""
    wk = d.week.values; uw = np.unique(wk); idx = {w: np.where(wk == w)[0] for w in uw}
    a, c = d[R("PINNstage")].values, d[R(b)].values; out = np.empty(n)
    for k in range(n):
        s = np.concatenate([idx[w] for w in rng.choice(uw, len(uw))]); out[k] = 100 * (1 - a[s].mean() / c[s].mean())
    return np.percentile(out, [2.5, 97.5])
rows = []
for reg in ["OK", "AL", "MT"]:
    for s_ in (["all", "s25", "s10", "s05"] if reg == "OK" else ["all", "s10"]):
        for L in LEADS:
            d = g[(g.Region == reg) & (g.Setting == s_) & (g.Lead_h == L)]; b = best(d)
            lo, hi = boot(d, b); p = wilcoxon(d[R("PINNstage")], d[R(b)]).pvalue
            rows.append(dict(reg=reg, set=s_, L=L, best=b, I=I(d[R("PINNstage")], d[R(b)]), lo=lo, hi=hi,
                             win=100 * (d[R("PINNstage")] < d[R(b)]).mean(), p=p, n=len(d)))
T = pd.DataFrame(rows); T.to_csv(RES / "tables" / "main_stats.csv", index=False)
fmt = lambda x: ("$-$" if round(x) < 0 else "+") + f"{abs(round(x)):d}" if round(x) != 0 else "0"
# Table 2: main table
L2 = ["\\begin{table}[H]\\centering\\small",
      "\\caption{Reduction of the mean RMSE (\\%) of the PINN relative to the best other method at each lead, over all 291 forecast origins of 2025. Positive values mean that the PINN is more accurate. Bold: the 95\\% week-block bootstrap interval excludes zero.}",
      "\\label{tab:main}\\begin{tabular}{@{}llrrrrr@{}}\\toprule",
      "Region & Stations & +1 h & +3 h & +6 h & +9 h & +12 h\\\\\\midrule"]
for reg in ["OK", "AL", "MT"]:
    first = True
    for s_ in (["all", "s25", "s10", "s05"] if reg == "OK" else ["all", "s10"]):
        cells = []
        for L in LEADS:
            r = T[(T.reg == reg) & (T.set == s_) & (T.L == L)].iloc[0]; c = fmt(r.I)
            cells.append(f"\\textbf{{{c}}}" if (r.lo > 0 or r.hi < 0) else c)
        L2.append(f"{RN[reg] if first else ''} & {SL[s_]} & " + " & ".join(cells) + "\\\\"); first = False
    if reg != "MT": L2.append("\\addlinespace[3pt]")
L2 += ["\\bottomrule\\end{tabular}\\end{table}"]
# Table S: details at 6 and 12 h
LS = ["\\begin{table}[H]\\centering\\small",
      "\\caption{Comparison with the best other method at +6 and +12~h: improvement $I$, 95\\% week-block bootstrap interval, share of origins at which the PINN is more accurate, and Wilcoxon signed-rank $p$-value (291 origins).}",
      "\\label{tab:detail}\\begin{tabular}{@{}lllllrrr@{}}\\toprule",
      "Lead & Region & Stations & Best other & $I$ (\\%) & 95\\% interval & Wins (\\%) & $p$\\\\\\midrule"]
for L in [6, 12]:
    for _, r in T[T.L == L].iterrows():
        pv = "$<$0.001" if r.p < 1e-3 else f"{r.p:.3f}"
        LS.append(f"+{L} h & {RN[r.reg]} & {SL[r.set]} & {NAME[r.best]} & {r.I:+.1f} & [{r.lo:.1f}, {r.hi:.1f}] & {r.win:.0f} & {pv}\\\\")
    if L == 6: LS.append("\\addlinespace[3pt]")
LS += ["\\bottomrule\\end{tabular}\\end{table}"]
# Table S: full RMSE
LF = ["\\begin{longtable}{@{}lllrrrrr@{}}",
      "\\caption{Mean RMSE (K) over 291 forecast origins and two seeds. Bold: lowest value in the row.}\\label{tab:full}\\\\\\toprule",
      "Region & Stations & Lead & Persistence & NN & Tendency NN & Solver & PINN\\\\\\midrule\\endhead"]
for reg in ["OK", "AL", "MT"]:
    for s_ in (["all", "s25", "s10", "s05"] if reg == "OK" else ["all", "s10"]):
        for L in range(1, 13):
            d = g[(g.Region == reg) & (g.Setting == s_) & (g.Lead_h == L)]; v = [d[R(m)].mean() for m in M]; k = int(np.argmin(v))
            cs = [f"\\textbf{{{x:.2f}}}" if i == k else f"{x:.2f}" for i, x in enumerate(v)]
            LF.append(f"{RN[reg] if (s_ in ('all',) and L == 1) else ''} & {SL[s_] if L == 1 else ''} & +{L} & " + " & ".join(cs) + "\\\\")
        LF.append("\\addlinespace[2pt]")
LF += ["\\bottomrule\\end{longtable}"]
# Seed table at 6 and 12 h
raw = pd.read_csv(RES / "per_forecast" / "yearL.csv.gz")
LD = ["\\begin{table}[H]\\centering\\small",
      "\\caption{Sensitivity to the network initialization. Seed diff.: mean absolute difference between the PINN RMSE of the two seeds for the same origin. SD: standard deviation of the PINN RMSE across origins. $I_{101}$, $I_{202}$: improvement over the best other method with each seed alone.}",
      "\\label{tab:seed}\\begin{tabular}{@{}lllrrrr@{}}\\toprule",
      "Lead & Region & Stations & Seed diff.\\ (K) & SD (K) & $I_{101}$ (\\%) & $I_{202}$ (\\%)\\\\\\midrule"]
for L in [6, 12]:
    for reg in ["OK", "AL", "MT"]:
        for s_ in (["all", "s25", "s10", "s05"] if reg == "OK" else ["all", "s10"]):
            d = raw[(raw.Region == reg) & (raw.Setting == s_) & (raw.Lead_h == L)]
            pv = d.pivot_table(index="Origin", columns="Seed", values=R("PINNstage"))
            b = T[(T.reg == reg) & (T.set == s_) & (T.L == L)].best.iloc[0]
            Is = []
            for sd in sorted(d.Seed.unique()):
                x = d[d.Seed == sd]; Is.append(100 * (1 - x[R("PINNstage")].mean() / x[R(b)].mean()))
            dm = g[(g.Region == reg) & (g.Setting == s_) & (g.Lead_h == L)]
            LD.append(f"+{L} h & {RN[reg]} & {SL[s_]} & {(pv.iloc[:,0]-pv.iloc[:,1]).abs().mean():.3f} & {dm[R('PINNstage')].std():.2f} & {Is[0]:+.1f} & {Is[1]:+.1f}\\\\")
    if L == 6: LD.append("\\addlinespace[3pt]")
LD += ["\\bottomrule\\end{tabular}\\end{table}"]
# GFS table
G = load("yearG"); E = g[g.Setting == "s10"]
LG = ["\\begin{table}[H]\\centering\\small",
      "\\caption{Forecast forcing. Mean RMSE (K) with 10\\% stations when the future wind, vertical velocity and humidity of all methods are taken from ERA5 (as in the main experiment) or from the GFS forecast issued at the origin. Same 291 origins.}",
      "\\label{tab:gfs}\\begin{tabular}{@{}lllrrrrrr@{}}\\toprule",
      "Region & Lead & Forcing & Persistence & NN & Tendency NN & Solver & PINN & $I$ (\\%)\\\\\\midrule"]
for reg in ["OK", "AL", "MT"]:
    for L in [3, 6, 12]:
        for nm, d in [("ERA5", E), ("GFS", G)]:
            x = d[(d.Region == reg) & (d.Lead_h == L)]; v = [x[R(m)].mean() for m in M]; b = best(x)
            LG.append(f"{RN[reg] if (L == 3 and nm == 'ERA5') else ''} & {'+%d h' % L if nm == 'ERA5' else ''} & {nm} & " + " & ".join(f"{y:.2f}" for y in v) + f" & {I(x[R('PINNstage')], x[R(b)]):+.0f}\\\\")
    if reg != "MT": LG.append("\\addlinespace[3pt]")
LG += ["\\bottomrule\\end{tabular}\\end{table}"]
# History table
H = load("yearLh12")
LH = ["\\begin{table}[H]\\centering\\small",
      "\\caption{History length. Mean RMSE (K) with 10\\% stations with a 24-h history (291 origins) and a 12-h history (98 origins spread over the same year).}",
      "\\label{tab:hist}\\begin{tabular}{@{}lllrrrrr@{}}\\toprule",
      "Region & Lead & History & Persistence & NN & Tendency NN & Solver & PINN\\\\\\midrule"]
for reg in ["OK", "AL", "MT"]:
    for L in [3, 6, 12]:
        for nm, d in [("24 h", E), ("12 h", H)]:
            x = d[(d.Region == reg) & (d.Lead_h == L)]
            LH.append(f"{RN[reg] if (L == 3 and nm == '24 h') else ''} & {'+%d h' % L if nm == '24 h' else ''} & {nm} & " + " & ".join(f"{x[R(m)].mean():.2f}" for m in M) + "\\\\")
    if reg != "MT": LH.append("\\addlinespace[3pt]")
LH += ["\\bottomrule\\end{tabular}\\end{table}"]
# Humidity table
Qd = load("yearq")
LQ = ["\\begin{table}[H]\\centering\\small",
      "\\caption{Specific humidity forecasts with 10\\% stations: mean RMSE (g~kg$^{-1}$) over 97 forecast origins and two seeds. Bold: lowest value in the row. Last column: percentage of origins at which the PINN is more accurate than the Tendency NN.}",
      "\\label{tab:q}\\begin{tabular}{@{}llrrrrrr@{}}\\toprule",
      "Region & Lead & Persistence & NN & Tendency NN & Solver & PINN & PINN better than Tendency NN (\\%)\\\\\\midrule"]
for reg in ["OK", "AL"]:
    for L in [1, 3, 6]:
        x = Qd[(Qd.Region == reg) & (Qd.Lead_h == L)]; v = [x[R(m)].mean() for m in M]; k = int(np.argmin(v))
        cs = [f"\\textbf{{{y:.2f}}}" if i == k else f"{y:.2f}" for i, y in enumerate(v)]
        LQ.append(f"{RN[reg] if L == 1 else ''} & +{L} h & " + " & ".join(cs) + f" & {100 * (x[R('PINNstage')] < x[R('TendencyNN')]).mean():.0f}\\\\")
LQ += ["\\bottomrule\\end{tabular}\\end{table}"]
# timing
tm = raw[raw.Lead_h == 1][["time_PINN_s", "time_NN_s", "time_TendencyNN_s", "time_Solver_s"]].median()
doc = ["\\documentclass[10pt]{article}\\usepackage[margin=0.8in]{geometry}\\usepackage{booktabs,longtable,float,caption}\\captionsetup{font=small,labelfont=bf}\\begin{document}",
       "\\section*{Main text: Table 2}"] + L2 + ["\\clearpage\\section*{Supporting Information tables}"] + LS + LD + LG + LH + LF + LQ + [
       f"\\paragraph{{Cost.}} Median training time per origin and seed (12-h forecast): PINN {tm.time_PINN_s:.0f}~s, NN {tm.time_NN_s:.0f}~s, Tendency NN {tm.time_TendencyNN_s:.0f}~s, Solver {tm.time_Solver_s:.1f}~s.",
       "\\end{document}"]
open(RES / "tables" / "tables.tex", "w").write("\n".join(doc))
print(T[T.L.isin([6, 12])].round(2).to_string())
