"""
Saint Martin's Island — Step 3.11
Monsoon months, season-by-season results and pooled estimate
(Reviewer 1, comment 4; also supports comment 7)

Comment 4: "The analysis excludes most monsoon closure months and relies on
only two post-intervention seasons, limiting the strength and
generalizability of the conclusions."

  M1  Data availability by month: how many dates with all six zones usable,
      before and during the restrictions (shows which months any optical
      satellite can observe at all).
  M2  Post-monsoon closure months (September–October 2025): same
      counterfactual as the main analysis (Step 3.3).
  M3  Season by season: each restriction season (2024/25, 2025/26) estimated
      separately, to show whether the two seasons agree.
  M4  Pooled estimate: the four nearshore sectors averaged per date, and both
      seasons combined, with placebo-based 95% intervals and the minimum
      detectable effect (MDE). Also the largest reduction that the data can
      rule out (one-sided 95% bound).

Inputs (Google Drive, SMI_project/outputs):
  SMI_analysis_dataset_v1.csv, step3_2/tides_GOT410.csv
Outputs: SMI_project/outputs/step3_11/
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

BASE = os.environ.get("SMI_BASE", "/content/drive/MyDrive/SMI_project/outputs")
OUT = os.path.join(BASE, "step3_11")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)
pct = lambda v: 100 * (np.exp(v) - 1)

MAIN_ZONES = ["T_north", "T_east", "T_west", "T_south"]
CTRL_FEATS = ["log_ctrl", "ctrl_EW"]
ENV_FEATS = ["ws10_24h", "ws10_72h", "u10_24h", "v10_24h", "swh_24h", "sst_C",
             "era5_rain_mm_catch_72h", "chirps_catch_7d", "chirps_catch_30d",
             "tide_now", "tide_range", "tide_trend", "doy_sin", "doy_cos", "sun_zenith"]
FEATURES = CTRL_FEATS + ENV_FEATS                      # identical to Steps 3.2–3.3

# ------------------------------------------------------------------
# Data (same construction as Step 3.3)
# ------------------------------------------------------------------
raw = pd.read_csv(os.path.join(BASE, "SMI_analysis_dataset_v1.csv"), parse_dates=["date"])
raw["overpass"] = pd.to_datetime(raw["date"].dt.strftime("%Y-%m-%d") + " " + raw["time_utc"])
tides = pd.read_csv(os.path.join(BASE, "step3_2", "tides_GOT410.csv"), parse_dates=["overpass"])
raw = raw.merge(tides, on="overpass", how="left")

d = raw[(raw.valid_mean >= 0.30) & (raw.turbidity_median > 0)].copy()
ctrl = d[d.zone.isin(["C_east", "C_west"])].pivot_table(index="date", columns="zone",
                                                        values="turbidity_median").dropna()
cf = pd.DataFrame({"log_ctrl": np.log(ctrl).mean(axis=1), "ctrl_EW": np.log(ctrl.C_east / ctrl.C_west)})
d = d[d.zone.isin(MAIN_ZONES)].merge(cf, left_on="date", right_index=True)
doy = d.date.dt.dayofyear
d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
d["y"] = np.log(d.turbidity_median)
d["hyear"] = np.where(d.date.dt.month >= 5, d.date.dt.year, d.date.dt.year - 1)
d["month"] = d.date.dt.month
d = d.dropna(subset=FEATURES + ["y"])


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


# ------------------------------------------------------------------
# M1  Which months can be observed at all?
# ------------------------------------------------------------------
six = raw[raw.zone.isin(MAIN_ZONES + ["C_east", "C_west"]) & (raw.valid_mean >= 0.30)]
full = six.groupby("date").zone.nunique()
avail = pd.DataFrame({"date": full[full == 6].index})
avail["month"] = avail.date.dt.month
avail["year"] = avail.date.dt.year
tab = pd.crosstab(avail.year, avail.month).reindex(columns=range(1, 13), fill_value=0)
tab.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
tab.to_csv(os.path.join(OUT, "M1_usable_dates_by_month.csv"))
print("M1  Dates with all six zones usable (valid fraction >= 0.30), by year and month:")
print(tab.to_string())
mons = tab[["May", "Jun", "Jul", "Aug"]].sum().sum()
print(f"    May–August, all years together: {mons} usable dates "
      f"(June–August: {tab[['Jun', 'Jul', 'Aug']].sum().sum()}).")

# ------------------------------------------------------------------
# Residuals: one model per sector trained on pre-restriction data,
# plus leave-one-year-out residuals of the pre period (for placebo years)
# ------------------------------------------------------------------
pre_all = d[d.period == "pre"]
res_post, res_pre = [], []
for z in MAIN_ZONES:
    pz = pre_all[pre_all.zone == z]
    m = ridge().fit(pz[FEATURES], pz.y)
    post = d[(d.zone == z) & d.period.isin(["capped", "closed"])].copy()
    post["resid"] = post.y - m.predict(post[FEATURES])
    res_post.append(post)
    for yr in pz.hyear.unique():
        tr, te = pz[pz.hyear != yr], pz[pz.hyear == yr].copy()
        te["resid"] = te.y - ridge().fit(tr[FEATURES], tr.y).predict(te[FEATURES])
        res_pre.append(te)
res_post = pd.concat(res_post)
res_pre = pd.concat(res_pre)
KEEP = ["date", "zone", "period", "hyear", "month", "resid"]
res_post[KEEP].to_csv(os.path.join(OUT, "residuals_restriction_period.csv"), index=False)
res_pre[KEEP].to_csv(os.path.join(OUT, "residuals_pre_LOYO.csv"), index=False)


def summarise(r_post, r_pre, months, min_n=3):
    """Effect, bootstrap CI, placebo interval, placebo p, MDE and one-sided bound."""
    r = r_post.values
    plac = r_pre[r_pre.month.isin(months)].groupby("hyear").resid.agg(["mean", "size"])
    plac = plac[plac["size"] >= min_n]["mean"]
    est = r.mean()
    boot = np.array([RNG.choice(r, len(r)).mean() for _ in range(2000)])
    sd = plac.std(ddof=1)
    return {"n_dates": len(r), "effect_pct": pct(est),
            "boot_lo": pct(np.percentile(boot, 2.5)), "boot_hi": pct(np.percentile(boot, 97.5)),
            "plac_lo": pct(est - 1.96 * sd), "plac_hi": pct(est + 1.96 * sd),
            "placebo_p": (np.sum(np.abs(plac) >= abs(est)) + 1) / (len(plac) + 1),
            "n_placebo_years": len(plac), "MDE_pct": 100 * (1 - np.exp(-2.8 * sd)),
            "largest_reduction_ruled_out_pct": -pct(est - 1.645 * sd)}


# ------------------------------------------------------------------
# M2  Post-monsoon closure months (September–October)
# ------------------------------------------------------------------
rows = []
for z in MAIN_ZONES:
    rp = res_post[(res_post.zone == z) & (res_post.period == "closed") & res_post.month.isin([9, 10])]
    if len(rp) >= 2:
        rows.append({"zone": z, "group": "Closed (Sep–Oct)",
                     **summarise(rp.resid, res_pre[res_pre.zone == z], [9, 10], min_n=2)})
M2 = pd.DataFrame(rows)
M2.to_csv(os.path.join(OUT, "M2_post_monsoon_closure.csv"), index=False)
print("\nM2  Post-monsoon closure months, September–October 2025 (placebo years need >= 2 dates):")
print(M2[["zone", "n_dates", "effect_pct", "plac_lo", "plac_hi", "placebo_p", "n_placebo_years", "MDE_pct"]]
      .round(2).to_string(index=False))

# ------------------------------------------------------------------
# M3  Season by season
# ------------------------------------------------------------------
SEASONS = {"2024/25": 2024, "2025/26": 2025}
GROUPS = {"Capped (Nov–Jan)": ("capped", [11, 12, 1]), "Closed (Feb–Apr)": ("closed", [2, 3, 4])}
rows = []
for z in MAIN_ZONES:
    for sname, hy in SEASONS.items():
        for grp, (per, months) in GROUPS.items():
            rp = res_post[(res_post.zone == z) & (res_post.period == per) &
                          res_post.month.isin(months) & (res_post.hyear == hy)]
            if len(rp) >= 3:
                rows.append({"zone": z, "season": sname, "group": grp,
                             **summarise(rp.resid, res_pre[res_pre.zone == z], months)})
M3 = pd.DataFrame(rows)
M3.to_csv(os.path.join(OUT, "M3_season_by_season.csv"), index=False)
print("\nM3  Each restriction season separately (%, placebo 95% interval):")
M3["txt"] = M3.apply(lambda r: f"{r.effect_pct:+.1f} [{r.plac_lo:+.0f}, {r.plac_hi:+.0f}] n={r.n_dates}", axis=1)
print(M3.pivot_table(index=["group", "season"], columns="zone", values="txt", aggfunc="first")[MAIN_ZONES]
      .to_string())

# ------------------------------------------------------------------
# M4  Pooled over the four sectors (dates with all four sectors usable)
# ------------------------------------------------------------------
def pooled(res):
    w = res.pivot_table(index=["date", "period", "hyear", "month"], columns="zone", values="resid")
    w = w.dropna(subset=MAIN_ZONES)
    return w[MAIN_ZONES].mean(axis=1).rename("resid").reset_index()


pp, pr = pooled(res_post), pooled(res_pre)
rows = []
spec = [("Capped (Nov–Jan), both seasons", "capped", [11, 12, 1], None),
        ("Closed (Feb–Apr), both seasons", "closed", [2, 3, 4], None),
        ("Closed (Feb–Apr), 2025 only", "closed", [2, 3, 4], 2024),
        ("Closed (Feb–Apr), 2026 only", "closed", [2, 3, 4], 2025),
        ("Closed (Sep–Oct 2025)", "closed", [9, 10], None)]
for name, per, months, hy in spec:
    rp = pp[(pp.period == per) & pp.month.isin(months)]
    if hy is not None:
        rp = rp[rp.hyear == hy]
    if len(rp) >= 2:
        rows.append({"estimate": name, **summarise(rp.resid, pr, months,
                                                   min_n=2 if months == [9, 10] else 3)})
# all restriction dates November–April together (capped + closed)
both = pp[pp.month.isin([11, 12, 1, 2, 3, 4])]
rows.append({"estimate": "All restriction dates, Nov–Apr",
             **summarise(both.resid, pr, [11, 12, 1, 2, 3, 4])})
M4 = pd.DataFrame(rows)
M4.to_csv(os.path.join(OUT, "M4_pooled_estimates.csv"), index=False)
print("\nM4  Pooled over the four nearshore sectors (dates with all four sectors usable):")
print(M4[["estimate", "n_dates", "effect_pct", "boot_lo", "boot_hi", "plac_lo", "plac_hi",
          "placebo_p", "n_placebo_years", "MDE_pct", "largest_reduction_ruled_out_pct"]]
      .round(2).to_string(index=False))
print("\n'largest_reduction_ruled_out_pct': reductions larger than this are ruled out "
      "(one-sided 95%, placebo-based).")
print("\nAll outputs saved in:", OUT)
