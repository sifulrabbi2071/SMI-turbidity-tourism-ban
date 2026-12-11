"""
Saint Martin's Island — Step 3.12
Chlorophyll index (NDCI): did the restrictions change phytoplankton?
(Reviewer 1, comment 6: turbidity alone does not represent nutrient pollution)

Same counterfactual design as the turbidity analysis (Steps 3.3, 3.11):
  - response: sector median NDCI (no log; NDCI is a normalised index, -1..1)
  - predictors: offshore-control NDCI (mean of C_east and C_west and their
    east–west difference) + the same 15 environmental predictors
  - ridge regression trained on pre-restriction dates (valid fraction >= 0.30)
  - placebo years, minimum detectable change, pooled over four sectors

  N0  How strongly is NDCI tied to turbidity? (sediment also reflects at 705 nm)
  N1  Effect per sector and period (capped Nov–Jan, closed Feb–Apr)
  N2  Same, with the sector's own turbidity as an extra predictor
      (NDCI change not explained by sediment)
  N3  Pooled over the four sectors; each season separately and together

Effects are given in NDCI units and in units of the pre-restriction
standard deviation of the sector's NDCI (SD units), because a percentage of
a negative index is not meaningful.

Inputs (Google Drive):
  SMI_project/SMI_ndci_timeseries_v1.csv                 (Step 2.10)
  SMI_project/outputs/SMI_analysis_dataset_v1.csv, outputs/step3_2/tides_GOT410.csv
Outputs: SMI_project/outputs/step3_12/
Runs in 2–4 minutes.
"""
import os
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

PROJECT = os.environ.get("SMI_PROJECT", "/content/drive/MyDrive/SMI_project")
BASE = os.path.join(PROJECT, "outputs")
OUT = os.path.join(BASE, "step3_12")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)

MAIN_ZONES = ["T_north", "T_east", "T_west", "T_south"]
ENV_FEATS = ["ws10_24h", "ws10_72h", "u10_24h", "v10_24h", "swh_24h", "sst_C",
             "era5_rain_mm_catch_72h", "chirps_catch_7d", "chirps_catch_30d",
             "tide_now", "tide_range", "tide_trend", "doy_sin", "doy_cos", "sun_zenith"]
FEATS = ["ndci_ctrl", "ndci_ctrl_EW"] + ENV_FEATS
FEATS_T = FEATS + ["log_turb"]
GROUPS = {"Capped (Nov–Jan)": ("capped", [11, 12, 1]), "Closed (Feb–Apr)": ("closed", [2, 3, 4])}

# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
raw = pd.read_csv(os.path.join(BASE, "SMI_analysis_dataset_v1.csv"), parse_dates=["date"])
raw["overpass"] = pd.to_datetime(raw["date"].dt.strftime("%Y-%m-%d") + " " + raw["time_utc"])
tides = pd.read_csv(os.path.join(BASE, "step3_2", "tides_GOT410.csv"), parse_dates=["overpass"])
raw = raw.merge(tides, on="overpass", how="left")
cov_cols = ["date", "period", "ws10_24h", "ws10_72h", "u10_24h", "v10_24h", "swh_24h", "sst_C",
            "era5_rain_mm_catch_72h", "chirps_catch_7d", "chirps_catch_30d",
            "tide_now", "tide_range", "tide_trend"]
cov = raw.drop_duplicates("date")[cov_cols]

nd = pd.read_csv(os.path.join(PROJECT, "SMI_ndci_timeseries_v1.csv"), parse_dates=["date"])
nd = nd[(nd.valid_mean >= 0.30) & nd.ndci_median.notna() & (nd.turbidity_median > 0)]
ctrl = nd[nd.zone.isin(["C_east", "C_west"])].pivot_table(index="date", columns="zone",
                                                          values="ndci_median").dropna()
cf = pd.DataFrame({"ndci_ctrl": ctrl.mean(axis=1), "ndci_ctrl_EW": ctrl.C_east - ctrl.C_west})
d = (nd[nd.zone.isin(MAIN_ZONES)][["date", "zone", "ndci_median", "turbidity_median", "sun_zenith"]]
     .merge(cov, on="date").merge(cf, left_on="date", right_index=True))
doy = d.date.dt.dayofyear
d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
d["y"] = d.ndci_median
d["log_turb"] = np.log(d.turbidity_median)
d["hyear"] = np.where(d.date.dt.month >= 5, d.date.dt.year, d.date.dt.year - 1)
d["month"] = d.date.dt.month
d = d.dropna(subset=FEATS_T + ["y"])
print("Dates per sector (valid >= 0.30, control available):", d.groupby("zone").date.nunique().to_dict())


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


# ------------------------------------------------------------------
# N0  NDCI vs turbidity
# ------------------------------------------------------------------
print("\nN0  Correlation of NDCI with log turbidity (same pixels, all dates):")
print({z: round(float(np.corrcoef(d[d.zone == z].y, d[d.zone == z].log_turb)[0, 1]), 2) for z in MAIN_ZONES})


# ------------------------------------------------------------------
# Residuals (model per sector; LOYO residuals of the pre period for placebo)
# ------------------------------------------------------------------
def residuals(feats):
    post_all, pre_all, skill = [], [], []
    for z in MAIN_ZONES:
        pz = d[(d.zone == z) & (d.period == "pre")]
        m = ridge().fit(pz[feats], pz.y)
        post = d[(d.zone == z) & d.period.isin(["capped", "closed"])].copy()
        post["resid"] = post.y - m.predict(post[feats])
        post_all.append(post)
        for yr in pz.hyear.unique():
            tr, te = pz[pz.hyear != yr], pz[pz.hyear == yr].copy()
            te["resid"] = te.y - ridge().fit(tr[feats], tr.y).predict(te[feats])
            pre_all.append(te)
        pr = pd.concat(pre_all)
        pr = pr[pr.zone == z]
        skill.append({"zone": z, "n_train": len(pz), "sd_pre": pz.y.std(),
                      "R2_LOYO": 1 - (pr.resid ** 2).sum() / ((pr.y - pr.y.mean()) ** 2).sum()})
    return pd.concat(post_all), pd.concat(pre_all), pd.DataFrame(skill)


def summarise(r, r_pre, months, sd_pre, min_n=3):
    plac = r_pre[r_pre.month.isin(months)].groupby("hyear").resid.agg(["mean", "size"])
    plac = plac[plac["size"] >= min_n]["mean"]
    est, sd = r.mean(), plac.std(ddof=1)
    boot = np.array([RNG.choice(r, len(r)).mean() for _ in range(2000)])
    return {"n_dates": len(r), "effect_ndci": est,
            "boot_lo": np.percentile(boot, 2.5), "boot_hi": np.percentile(boot, 97.5),
            "plac_lo": est - 1.96 * sd, "plac_hi": est + 1.96 * sd,
            "placebo_p": (np.sum(np.abs(plac) >= abs(est)) + 1) / (len(plac) + 1),
            "MDE_ndci": 2.8 * sd, "effect_SD_units": est / sd_pre, "MDE_SD_units": 2.8 * sd / sd_pre,
            "largest_decrease_ruled_out_ndci": -(est - 1.645 * sd)}


results = {}
for label, feats in [("N1 NDCI model", FEATS), ("N2 NDCI model + own turbidity", FEATS_T)]:
    post, pre, skill = residuals(feats)
    print(f"\n{label}: leave-one-year-out skill")
    print(skill.round(3).to_string(index=False))
    rows = []
    for z in MAIN_ZONES:
        sdp = float(skill[skill.zone == z].sd_pre.iloc[0])
        for grp, (per, months) in GROUPS.items():
            rp = post[(post.zone == z) & (post.period == per) & post.month.isin(months)]
            if len(rp) >= 3:
                rows.append({"zone": z, "group": grp,
                             **summarise(rp.resid.values, pre[pre.zone == z], months, sdp)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, label.split()[0] + "_sector_effects.csv"), index=False)
    print(f"\n{label}: effect of the restrictions on NDCI (placebo 95% interval)")
    print(res[["zone", "group", "n_dates", "effect_ndci", "plac_lo", "plac_hi", "placebo_p",
               "effect_SD_units", "MDE_SD_units"]].round(3).to_string(index=False))
    results[label] = (post, pre, skill)

# ------------------------------------------------------------------
# N3  Pooled over the four sectors
# ------------------------------------------------------------------
post, pre, skill = results["N1 NDCI model"]
sd_pool = skill.sd_pre.mean()


def pooled(res):
    w = res.pivot_table(index=["date", "period", "hyear", "month"], columns="zone", values="resid")
    return w.dropna(subset=MAIN_ZONES)[MAIN_ZONES].mean(axis=1).rename("resid").reset_index()


pp, pr = pooled(post), pooled(pre)
rows = []
for name, per, months, hy in [("Capped (Nov–Jan), both seasons", "capped", [11, 12, 1], None),
                              ("Closed (Feb–Apr), both seasons", "closed", [2, 3, 4], None),
                              ("Closed (Feb–Apr), 2025 only", "closed", [2, 3, 4], 2024),
                              ("Closed (Feb–Apr), 2026 only", "closed", [2, 3, 4], 2025)]:
    rp = pp[(pp.period == per) & pp.month.isin(months)]
    if hy is not None:
        rp = rp[rp.hyear == hy]
    if len(rp) >= 3:
        rows.append({"estimate": name, **summarise(rp.resid.values, pr, months, sd_pool)})
allr = pp[pp.month.isin([11, 12, 1, 2, 3, 4])]
rows.append({"estimate": "All restriction dates, Nov–Apr",
             **summarise(allr.resid.values, pr, [11, 12, 1, 2, 3, 4], sd_pool)})
N3 = pd.DataFrame(rows)
N3.to_csv(os.path.join(OUT, "N3_pooled.csv"), index=False)
print("\nN3  Pooled over the four sectors (NDCI model):")
print(N3[["estimate", "n_dates", "effect_ndci", "plac_lo", "plac_hi", "placebo_p", "MDE_ndci",
          "effect_SD_units", "MDE_SD_units", "largest_decrease_ruled_out_ndci"]].round(3).to_string(index=False))
print(f"\nPre-restriction SD of sector NDCI (mean of the four sectors): {sd_pool:.3f}")
print("A decrease in NDCI would indicate less phytoplankton (less nutrient enrichment).")
print("\nAll outputs saved in:", OUT)
