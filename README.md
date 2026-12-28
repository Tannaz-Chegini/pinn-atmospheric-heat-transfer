# Sparse-Observation Atmospheric Thermal Forecasting with Physics-Informed Neural Networks

Code, per-forecast results and analysis scripts for the paper

> T. Goodarzvand Chegini, K. Geraili, B. Karimi, N. Nazemi and F. Dadgostari,
> *Sparse-Observation Atmospheric Thermal Forecasting with Physics-Informed Neural Networks*
> (full citation will be added on publication).

Version 2.2 reproduces the paper. The code of an earlier version of the study is kept under the tag `v1.0`.

## What the code does

Temperature at 700, 850 and 925 hPa is forecast 1 to 12 hours ahead from a 24-hour history of temperature
observed at a limited number of virtual stations. A physics-informed neural network (PINN) is trained for
each forecast so that it fits the station history and satisfies the thermodynamic equation

$$\frac{\partial\theta}{\partial t} + u\frac{\partial\theta}{\partial x} + v\frac{\partial\theta}{\partial y} + \omega\frac{\partial\theta}{\partial p} = Q_\theta ,$$

where $\theta$ is potential temperature and $Q_\theta$ is a source term with five bounded coefficients
(latent heating from humidity changes, a constant, a pressure term and a daily cycle). The future physics is
imposed in twelve hourly stages, and the forecast for lead $h$ is read from the network at the end of stage $h$
(column `PINNstage` in the results; this is the PINN of the paper). The PINN is compared with four methods
that receive the same information:

| Method | Short description |
|---|---|
| Persistence | the initial field is kept constant |
| NN | the same network as the PINN without the physics loss, with winds and humidity as extra inputs |
| Tendency NN | learns the temperature change over 1–12 h from pairs of hours within the 24-h history |
| Solver | semi-Lagrangian solution of the same equation with the same source term, no network |

Data: hourly ERA5 reanalysis (0.25°) for 2025, three regions (Oklahoma, Alabama, Montana), 291 forecast
origins per setting (one every 30 h, so that the start hour cycles through 00, 06, 12 and 18 UTC), with all
grid points observed or 25%, 10% or 5% of them used as stations. ERA5 is the truth; future temperature is
never used in training.

## Campaigns

| Campaign | Paper | Variable | History | Leads | Settings | Origins |
|---|---|---|---|---|---|---|
| `yearL` | main results (Sections 4.1–4.7) | temperature | 24 h | 1–12 h | all regions and settings | every 30 h (291) |
| `yearG` | SI Text S1, Table S3 | temperature, GFS forecast forcing | 24 h | 1–12 h | 10% stations | every 30 h (291) |
| `yearLh12` | SI Text S2, Table S4 | temperature | 12 h | 1–12 h | 10% stations | every 90 h (98) |
| `yearq` | SI Text S3, Table S6 | specific humidity | 24 h | 1–6 h | Oklahoma and Alabama, 10% | every 90 h (97) |

## Repository structure

```text
.
├── pinn_atmos.py          all methods: data preparation, stations, PINN, NN, Tendency NN, Solver, scoring
├── run.py                 command line: self-tests, download, one task, one forecast; campaign definitions
├── era5_aws.py            ERA5 for 2025 from the public cloud copy on AWS (no account needed)
├── gfs_fetch.py           GFS forecast forcing from the NOAA archive on AWS (campaign yearG)
├── regimes.py             weather descriptors of every origin (temperature advection, humidity, ...)
├── slurm/submit.sh        submit all tasks of a campaign as a SLURM job array
├── analysis/
│   ├── make_tables.py     Table 2 and the SI tables, bootstrap intervals and Wilcoxon tests
│   ├── make_figures.py    Figures 2–6
│   └── make_map.py        Figure 7 (map example)
├── results/
│   ├── per_forecast/      yearL, yearG, yearLh12, yearq (.csv.gz): errors of every method, origin, seed and lead
│   ├── regimes_yearL.csv  weather descriptors of the yearL origins
│   ├── maps/              forecast fields of the three origins in Figure 7
│   ├── tables/            tables.tex, main_stats.csv
│   └── figures/           figures of the paper (.pdf, .png)
├── requirements.txt
└── LICENSE
```

## Installation

Python 3.11 or newer. A GPU is recommended for the experiments but not needed for the self-tests or the analysis.

```bash
git clone https://github.com/Tannaz-Chegini/pinn-atmospheric-heat-transfer.git
cd pinn-atmospheric-heat-transfer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install "numcodecs[pcodec]"      # needed by era5_aws.py
```

## Reproduce the tables and figures from the included results (no GPU needed)

```bash
python analysis/make_tables.py      # -> results/tables/
python analysis/make_figures.py     # -> results/figures/
python analysis/make_map.py         # -> results/figures/fig_map.pdf
```

The scripts read `results/per_forecast/` and reproduce the numbers of the paper and the Supporting Information.

## Checks

```bash
python run.py selftest      # synthetic data: PDE residual, solver against an exact solution, stations, end to end
python run.py selftest2     # 24-h history, cropping, monthly files, and no use of future values
```

Both end with `PASSED` (a few minutes each on a CPU). The tests replace every future value of the forecast
variable by a wrong value and confirm that no forecast changes.

## Run the experiments

1. **Data.** `python era5_aws.py fetch` writes monthly ERA5 files for 2025 to `data/year/` (about 1 h).
   Alternatively, `python run.py download --season yearL` uses the Copernicus Climate Data Store and needs a
   personal key in `~/.cdsapirc` (never commit this file; it is listed in `.gitignore`).
   For `yearG`, also run `python gfs_fetch.py --season yearG` (forecasts, +1 to +12 h) and
   `python gfs_fetch.py --season yearG --analysis` (GFS analysis at each origin, from which the humidity
   change in the first forecast hour is computed).
2. **One forecast.**
   `python run.py forecast --season yearL --region OK --stations 10 --origin "2025-03-11 18:00"`
3. **All tasks.** `python run.py count --season yearL` gives the number of tasks (2,328 for yearL); on a SLURM cluster:
   ```bash
   ACCOUNT=<your-account> PARTITION=<gpu-partition> bash slurm/submit.sh yearL
   ```
   One task (one origin, two seeds) takes about 12 minutes on one GPU. Finished tasks are skipped, so the
   command can be repeated. `SAVE_FIELDS=1` also saves forecast fields for maps.
4. **Weather descriptors.** `python regimes.py --season yearL`.

## Output columns (`results/per_forecast/*.csv.gz`)

| Column | Meaning |
|---|---|
| `Season`, `Region`, `Setting` | campaign; OK, AL, MT; `all` (all grid points) or `s25`, `s10`, `s05` (station percentage) |
| `Origin`, `Seed`, `Lead_h` | forecast start (UTC), network initialization seed, lead time (h) |
| `<Method>_RMSE_K`, `<Method>_MAE_K` | errors over the evaluation domain (K; g/kg for yearq) |
| `<Method>_RMSE_K_<level>` | error at 700, 850 and 925 hPa |
| `PINNstage_*` | the PINN of the paper (lead h read at the end of stage h); `PINN_*` reads all leads from the final network |
| `PINN_coef_alpha, _b0, _bp, _bs, _bc` | source coefficients fitted by the PINN (also used by the Solver) |
| `IC_RMSE_K` | error of the initial field at the origin |
| `Stations_L0..L2`, `Candidates_L0..L2` | stations and eligible grid points at 700, 850, 925 hPa |
| `Forcing`, `History_h`, `Leads_h`, `Buffer_deg` | protocol of the campaign |
| `time_<Method>_s` | training or solution time on one GPU (s) |

## Main settings

| Setting | Value |
|---|---|
| Network | 4 hidden layers × 64 neurons, tanh; inputs scaled to [−1, 1] |
| Hard initial condition | θ̂ = θ₀ + (τ/12 h) s_d 𝒩(x, y, p, τ) |
| Optimizer | Adam; history stage 3,000 steps (lr 1e-3); stages 1–12 h 1,000 steps each (lr 5e-4, cosine decay to 1e-5); gradient clipping 5 |
| Loss weights | data 1, physics 1, boundary 0.05, source regularization 1e-3 |
| Source bounds | 0 < α < 2; \|b0\|, \|bp\| ≤ 0.3 K/h; \|bs\|, \|bc\| ≤ 0.5 K/h |
| Domain | evaluation domain + 8° buffer for training; a level is used where p_s ≥ p + 20 hPa |
| Stations | farthest-point sampling, one network per level, nested 5% ⊂ 10% ⊂ 25% |
| NN and Tendency NN | same network size, 15,000 Adam steps |
| Seeds | 101 and 202 for every forecast |
| Statistics | improvement over the best other method; 95% week-block bootstrap (4,000 resamples); Wilcoxon signed-rank test |

All constants are defined at the top of `pinn_atmos.py`; the campaign settings are in `run.py`.

## Data sources

- ERA5 hourly data on pressure and single levels (Hersbach et al., Copernicus Climate Change Service), read
  from the Icechunk ERA5 copy on the Registry of Open Data on AWS.
- NCEP GFS 0.25° forecasts (doi:10.5065/D65D8PWK), NOAA archive on AWS (`noaa-gfs-bdp-pds`).

## License

MIT (see `LICENSE`).
