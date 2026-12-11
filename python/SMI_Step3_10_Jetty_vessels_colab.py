"""
Saint Martin's Island — Step 3.10
Jetty zones and vessel counts (Reviewer 1, comment 5)

Part A  Turbidity close to the jetty (Sentinel-2, Step 2.9 export)
        Zones: J_0_300 (within 300 m of the jetty head), J_300_1000, and
        T_north_far (north sector more than 1 km from the jetty).
        A1  Same counterfactual as the main analysis (Step 3.3: ridge,
            control + environment, valid fraction >= 0.30, placebo years).
        A2  Model-free gradient check: change in log(J_0_300 / T_north_far)
            between the restriction periods and the same months before.
Part B  Vessel counts (Sentinel-1 bright objects, Step 2.9 export)
        B1  Does the radar count track tourism? Pre-restriction contrast
            between the tourist season (Nov–Mar) and the monsoon (Jun–Sep).
        B2  Change in vessel counts during the restrictions (capped
            Nov–Jan, closed Feb–Apr) relative to the same months in
            2017–2024: negative-binomial model with month and orbit-pass
            effects, plus placebo years.

Inputs (Google Drive, SMI_project):
  SMI_jetty_turbidity_v1.csv, SMI_vessel_counts_v2.csv        (Step 2.9)
  outputs/SMI_analysis_dataset_v1.csv, outputs/step3_2/tides_GOT410.csv
Outputs: SMI_project/outputs/step3_10/
Runs in 2–4 minutes.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

PROJECT = os.environ.get("SMI_PROJECT", "/content/drive/MyDrive/SMI_project")
BASE = os.path.join(PROJECT, "outputs")
OUT = os.path.join(BASE, "step3_10")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)
pct = lambda v: 100 * (np.exp(v) - 1)

CTRL_FEATS = ["log_ctrl", "ctrl_EW"]
ENV_FEATS = ["ws10_24h", "ws10_72h", "u10_24h", "v10_24h", "swh_24h", "sst_C",
             "era5_rain_mm_catch_72h", "chirps_catch_7d", "chirps_catch_30d",
             "tide_now", "tide_range", "tide_trend", "doy_sin", "doy_cos", "sun_zenith"]
FEATURES = CTRL_FEATS + ENV_FEATS                      # identical to Steps 3.2–3.3
GROUPS = {"Capped (Nov–Jan)": ("capped", [11, 12, 1]),
          "Closed (Feb–Apr)": ("closed", [2, 3, 4])}

# ==================================================================
# Part A — turbidity near the jetty
# ==================================================================
raw = pd.read_csv(os.path.join(BASE, "SMI_analysis_dataset_v1.csv"), parse_dates=["date"])
raw["overpass"] = pd.to_datetime(raw["date"].dt.strftime("%Y-%m-%d") + " " + raw["time_utc"])
tides = pd.read_csv(os.path.join(BASE, "step3_2", "tides_GOT410.csv"), parse_dates=["overpass"])
raw = raw.merge(tides, on="overpass", how="left")

# one row of predictors per date (covariates are identical for all zones of a date)
cov = raw.drop_duplicates("date")[["date", "period"] + [c for c in ENV_FEATS if c in raw.columns]
                                  + ["tide_now", "tide_range", "tide_trend"]].loc[:, lambda x: ~x.columns.duplicated()]
ok = raw[(raw.valid_mean >= 0.30) & (raw.turbidity_median > 0)]
ctrl = ok[ok.zone.isin(["C_east", "C_west"])].pivot_table(index="date", columns="zone",
                                                          values="turbidity_median").dropna()
cf = pd.DataFrame({"log_ctrl": np.log(ctrl).mean(axis=1), "ctrl_EW": np.log(ctrl.C_east / ctrl.C_west)})

jt = pd.read_csv(os.path.join(PROJECT, "SMI_jetty_turbidity_v1.csv"), parse_dates=["date"])
JZ = ["J_0_300", "J_300_1000", "T_north_far"]
print("Jetty turbidity file: %d dates; usable (valid >= 0.30):" % jt.date.nunique(),
      (jt[jt.valid_mean >= 0.30].groupby("zone").date.nunique()).to_dict())

d = jt[(jt.valid_mean >= 0.30) & (jt.turbidity_median > 0)][["date", "zone", "turbidity_median"]]
d = d.merge(cov, on="date").merge(cf, left_on="date", right_index=True)
doy = d.date.dt.dayofyear
d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
d["y"] = np.log(d.turbidity_median)
d["hyear"] = np.where(d.date.dt.month >= 5, d.date.dt.year, d.date.dt.year - 1)
d["month"] = d.date.dt.month
d = d.dropna(subset=FEATURES + ["y"])


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


def placebo_errors(pre, months):
    out = {}
    for yr in sorted(pre.hyear.unique()):
        te = pre[(pre.hyear == yr) & pre.month.isin(months)]
        if len(te) >= 3:
            m = ridge().fit(pre[pre.hyear != yr][FEATURES], pre[pre.hyear != yr].y)
            out[yr] = (te.y - m.predict(te[FEATURES])).mean()
    return pd.Series(out, dtype=float)


def effect_row(r, plac):
    est = r.mean()
    boot = np.array([RNG.choice(r, len(r)).mean() for _ in range(1000)])
    sd = plac.std(ddof=1)
    return {"n": len(r), "effect_pct": pct(est),
            "boot_lo": pct(np.percentile(boot, 2.5)), "boot_hi": pct(np.percentile(boot, 97.5)),
            "plac_lo": pct(est - 1.96 * sd), "plac_hi": pct(est + 1.96 * sd),
            "placebo_p": (np.sum(np.abs(plac) >= abs(est)) + 1) / (len(plac) + 1),
            "MDE_pct": 100 * (1 - np.exp(-2.8 * sd))}


rowsA, skill = [], []
for z in JZ:
    zz = d[d.zone == z]
    pre = zz[zz.period == "pre"]
    oof = pd.Series(np.nan, index=pre.index)
    for yr in pre.hyear.unique():
        tr, te = pre[pre.hyear != yr], pre[pre.hyear == yr]
        oof.loc[te.index] = ridge().fit(tr[FEATURES], tr.y).predict(te[FEATURES])
    res = pre.y - oof
    skill.append({"zone": z, "n_train": len(pre),
                  "R2_LOYO": 1 - (res ** 2).sum() / ((pre.y - pre.y.mean()) ** 2).sum()})
    m = ridge().fit(pre[FEATURES], pre.y)
    for grp, (per, months) in GROUPS.items():
        post = zz[(zz.period == per) & zz.month.isin(months)]
        if len(post) >= 3:
            rowsA.append({"zone": z, "group": grp,
                          **effect_row((post.y - m.predict(post[FEATURES])).values,
                                       placebo_errors(pre, months))})
A1 = pd.DataFrame(rowsA)
A1.to_csv(os.path.join(OUT, "A1_jetty_counterfactual_effects.csv"), index=False)
print("\nA1  Counterfactual skill (leave-one-year-out R²):")
print(pd.DataFrame(skill).round(2).to_string(index=False))
print("\nA1  Effect of the restrictions on turbidity near the jetty (%, placebo 95% interval):")
print(A1[["zone", "group", "n", "effect_pct", "plac_lo", "plac_hi", "placebo_p", "MDE_pct"]]
      .round(2).to_string(index=False))

# A2 model-free gradient: log(J_0_300 / T_north_far)
g = d.pivot_table(index=["date", "period", "month"], columns="zone", values="y").reset_index()
g = g.dropna(subset=["J_0_300", "T_north_far"])
g["lr"] = g.J_0_300 - g.T_north_far
rowsA2 = []
for grp, (per, months) in GROUPS.items():
    a = g[(g.period == "pre") & g.month.isin(months)].lr.values
    b = g[(g.period == per) & g.month.isin(months)].lr.values
    if len(b) >= 3:
        boot = [RNG.choice(b, len(b)).mean() - RNG.choice(a, len(a)).mean() for _ in range(2000)]
        rowsA2.append({"group": grp, "n_pre": len(a), "n_restr": len(b),
                       "ratio_pre": np.exp(a.mean()), "ratio_restr": np.exp(b.mean()),
                       "change_pct": pct(b.mean() - a.mean()),
                       "ci_lo": pct(np.percentile(boot, 2.5)), "ci_hi": pct(np.percentile(boot, 97.5))})
A2 = pd.DataFrame(rowsA2)
A2.to_csv(os.path.join(OUT, "A2_jetty_gradient.csv"), index=False)
print("\nA2  Jetty (0–300 m) / far north turbidity ratio, restrictions vs same months before:")
print(A2.round(2).to_string(index=False))

# ==================================================================
# Part B — vessel counts
# ==================================================================
v = pd.read_csv(os.path.join(PROJECT, "SMI_vessel_counts_v2.csv"), parse_dates=["date"])
# the same overpass can be covered by two adjacent frames: keep the frame covering the zone best
v = (v.sort_values("coverage", ascending=False)
       .drop_duplicates(["date", "time_utc", "zone"]))
v = v[v.coverage >= 0.90].copy()
v["month"] = v.date.dt.month
v["year"] = v.date.dt.year
v["pass_"] = v["pass"].str[:4]
covid = (v.date >= "2020-03-26") & (v.date <= "2020-10-31")
v["period"] = np.select(
    [v.date < "2024-11-01", v.month.isin([11, 12, 1]), v.month.isin([2, 3, 4])],
    ["pre", "capped", "closed"], default="other")
v.loc[covid, "period"] = "covid"
v["season_year"] = np.where(v.month >= 5, v.year, v.year - 1)     # Nov–Apr belongs to its start year
VZ = ["J_0_1000", "T_north", "T_east", "T_west", "T_south", "ferry_corridor", "C_east", "C_west"]
print("\nVessel file: %d radar overpasses with >= 90%% coverage" % v.drop_duplicates(["date", "time_utc"]).shape[0])
print("Overpasses per period:", v.drop_duplicates(["date", "time_utc"]).period.value_counts().to_dict())


def nb_effect(data, term):
    """Negative-binomial GLM; returns % change for `term` (0/1) with 95% CI."""
    fit = smf.glm(f"n_vessels ~ {term} + C(month) + C(pass_)", data=data,
                  family=sm.families.NegativeBinomial(alpha=1.0)).fit()
    b, se = fit.params[term], fit.bse[term]
    return pct(b), pct(b - 1.96 * se), pct(b + 1.96 * se), fit.pvalues[term]


# B1 validation: tourist season vs monsoon, before the restrictions
rowsB1 = []
pre = v[v.period == "pre"]
for z in VZ:
    x = pre[(pre.zone == z) & pre.month.isin([11, 12, 1, 2, 3, 6, 7, 8, 9])].copy()
    x["tourist"] = x.month.isin([11, 12, 1, 2, 3]).astype(int)
    fit = smf.glm("n_vessels ~ tourist + C(pass_)", data=x,
                  family=sm.families.NegativeBinomial(alpha=1.0)).fit()
    b, se = fit.params["tourist"], fit.bse["tourist"]
    rowsB1.append({"zone": z, "mean_tourist_season": x[x.tourist == 1].n_vessels.mean(),
                   "mean_monsoon": x[x.tourist == 0].n_vessels.mean(),
                   "difference_pct": pct(b), "ci_lo": pct(b - 1.96 * se), "ci_hi": pct(b + 1.96 * se),
                   "p": fit.pvalues["tourist"]})
B1 = pd.DataFrame(rowsB1)
B1.to_csv(os.path.join(OUT, "B1_tourist_season_vs_monsoon.csv"), index=False)
print("\nB1  Before the restrictions: vessels in the tourist season (Nov–Mar) vs monsoon (Jun–Sep):")
print(B1.round(3).to_string(index=False))

# B2 restriction effects + placebo seasons
rowsB2 = []
for z in VZ:
    zz = v[v.zone == z]
    for grp, (per, months) in GROUPS.items():
        x = zz[zz.period.isin(["pre", per]) & zz.month.isin(months)].copy()
        x["restr"] = (x.period == per).astype(int)
        if x.restr.sum() < 3:
            continue
        eff, lo, hi, p = nb_effect(x, "restr")
        # placebo: each pre-restriction season treated in turn as if restricted
        plac = []
        xp = x[x.restr == 0].copy()
        for sy in sorted(xp.season_year.unique()):
            xp["fake"] = (xp.season_year == sy).astype(int)
            if xp.fake.sum() >= 3:
                plac.append(nb_effect(xp, "fake")[0])
        plac = np.log(1 + np.array(plac) / 100)
        rowsB2.append({"zone": z, "group": grp, "n_pre": int((x.restr == 0).sum()),
                       "n_restr": int(x.restr.sum()),
                       "mean_pre": x[x.restr == 0].n_vessels.mean(),
                       "mean_restr": x[x.restr == 1].n_vessels.mean(),
                       "effect_pct": eff, "ci_lo": lo, "ci_hi": hi, "p_model": p,
                       "placebo_p": (np.sum(np.abs(plac) >= abs(np.log(1 + eff / 100))) + 1) / (len(plac) + 1),
                       "n_placebo": len(plac)})
B2 = pd.DataFrame(rowsB2)
B2.to_csv(os.path.join(OUT, "B2_vessel_restriction_effects.csv"), index=False)
print("\nB2  Change in vessel counts during the restrictions vs same months 2017–2024 (%):")
print(B2.round(3).to_string(index=False))

# figure: monthly mean vessel count near the jetty, by season year
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, z in zip(axes, ["J_0_1000", "T_north"]):
    zz = v[(v.zone == z) & v.month.isin([11, 12, 1, 2, 3, 4])]
    mm = zz.groupby(["season_year", "month"]).n_vessels.mean().unstack(0)
    mm = mm.reindex([11, 12, 1, 2, 3, 4])
    for sy in mm.columns:
        restr = sy >= 2024
        ax.plot(range(6), mm[sy], marker="o", ms=3, lw=2 if restr else 0.8,
                color=("#d7191c" if sy == 2025 else "#fdae61") if restr else "grey",
                label=f"{sy}/{str(sy + 1)[-2:]}" if restr else None)
    ax.plot(range(6), mm[[c for c in mm.columns if c < 2024]].mean(axis=1), color="k", lw=2,
            label="2017–2024 mean")
    ax.set_xticks(range(6)); ax.set_xticklabels(["Nov", "Dec", "Jan", "Feb", "Mar", "Apr"])
    ax.set_title(z); ax.set_ylabel("Mean vessels per radar image"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_vessels_by_season.png"), dpi=200)
print("\nAll outputs saved in:", OUT)
