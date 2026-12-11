"""
Saint Martin's Island — Step 3.9
Further checks of the counterfactual model (Reviewer 1, comment 3)

The main counterfactual (Step 3.3, Ridge, valid fraction >= 0.30) predicts
nearshore turbidity from offshore control turbidity plus environmental
drivers. This script tests whether the conclusion depends on

  C1  the offshore control predictors
        a) model WITHOUT log_ctrl / ctrl_EW (environmental drivers + season only)
        b) control-only ratio model (log nearshore = log control + constant)
  C2  the control zones themselves being affected by the restrictions
        effect of the restrictions on C_east / C_west, estimated from
        environmental drivers only
  C3  extrapolation outside the conditions seen during training
        share of restriction-period observations with any predictor outside
        the pre-restriction range of the same season, Mahalanobis distance,
        and effects re-estimated on in-range observations only
  C4  drift of the model error over time
        (a) leave-one-year-out residuals by year and season, with a trend test
        (b) forward-in-time validation: train on earlier years only, predict
            each later pre-restriction season
  C5  hazy dates (Feb–Apr only): dates that ACOLITE masked almost completely
        (Step 3.8: valid fraction < 0.05 in all four nearshore sectors) removed

Inputs (Google Drive, SMI_project/outputs):
  SMI_analysis_dataset_v1.csv               (Step 3.1)
  step3_2/tides_GOT410.csv                  (Step 3.2)
  step3_8/acolite_zone_medians.csv          (Step 3.8, for C5)
Outputs: SMI_project/outputs/step3_9/
Runs in about 2–4 minutes; no downloads needed.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

BASE = os.environ.get("SMI_BASE", "/content/drive/MyDrive/SMI_project/outputs")
OUT = os.path.join(BASE, "step3_9")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)

MAIN_ZONES = ["T_north", "T_east", "T_west", "T_south"]
CTRL_FEATS = ["log_ctrl", "ctrl_EW"]
ENV_FEATS = ["ws10_24h", "ws10_72h", "u10_24h", "v10_24h", "swh_24h", "sst_C",
             "era5_rain_mm_catch_72h", "chirps_catch_7d", "chirps_catch_30d",
             "tide_now", "tide_range", "tide_trend", "doy_sin", "doy_cos", "sun_zenith"]
FEATURES = CTRL_FEATS + ENV_FEATS                       # identical to Steps 3.2–3.3
GROUPS = {"Capped (Nov–Jan)": ("capped", [11, 12, 1]),
          "Closed (Feb–Apr)": ("closed", [2, 3, 4])}

# ------------------------------------------------------------------
# Data (same construction as Step 3.3)
# ------------------------------------------------------------------
raw = pd.read_csv(os.path.join(BASE, "SMI_analysis_dataset_v1.csv"), parse_dates=["date"])
raw["overpass"] = pd.to_datetime(raw["date"].dt.strftime("%Y-%m-%d") + " " + raw["time_utc"])
tides = pd.read_csv(os.path.join(BASE, "step3_2", "tides_GOT410.csv"), parse_dates=["overpass"])
raw = raw.merge(tides, on="overpass", how="left")


def build_table(zones, valid_min=0.30, drop_dates=()):
    d = raw[(raw.valid_mean >= valid_min) & (raw.turbidity_median > 0)].copy()
    d = d[~d.date.isin(pd.to_datetime(list(drop_dates)))]
    ctrl = d[d.zone.isin(["C_east", "C_west"])].pivot_table(
        index="date", columns="zone", values="turbidity_median").dropna()
    cf = pd.DataFrame({"log_ctrl": np.log(ctrl).mean(axis=1),
                       "ctrl_EW": np.log(ctrl.C_east / ctrl.C_west)})
    d = d[d.zone.isin(zones)].merge(cf, left_on="date", right_index=True)
    doy = d.date.dt.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    d["y"] = np.log(d.turbidity_median)
    d["hyear"] = np.where(d.date.dt.month >= 5, d.date.dt.year, d.date.dt.year - 1)
    d["month"] = d.date.dt.month
    return d.dropna(subset=FEATURES + ["y"])


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))


class RatioModel:
    """Control-only baseline: log y = log control + constant (fitted on pre data)."""
    def fit(self, X, y):
        self.c = float((y - X["log_ctrl"]).mean()); return self
    def predict(self, X):
        return X["log_ctrl"].values + self.c


def make(kind):
    return RatioModel() if kind == "ratio" else ridge()


def placebo_errors(pre, feats, kind, months):
    out = {}
    for yr in sorted(pre.hyear.unique()):
        te = pre[(pre.hyear == yr) & pre.month.isin(months)]
        if len(te) < 3:
            continue
        tr = pre[pre.hyear != yr]
        m = make(kind).fit(tr[feats], tr.y)
        out[yr] = (te.y - m.predict(te[feats])).mean()
    return pd.Series(out, dtype=float)


def effect_row(r, plac):
    est = r.mean()
    boot = np.array([RNG.choice(r, len(r)).mean() for _ in range(1000)])
    sd = plac.std(ddof=1)
    pct = lambda v: 100 * (np.exp(v) - 1)
    return {"n": len(r), "effect_pct": pct(est),
            "boot_lo": pct(np.percentile(boot, 2.5)), "boot_hi": pct(np.percentile(boot, 97.5)),
            "plac_lo": pct(est - 1.96 * sd), "plac_hi": pct(est + 1.96 * sd),
            "placebo_p": (np.sum(np.abs(plac) >= abs(est)) + 1) / (len(plac) + 1),
            "n_placebo_years": len(plac)}


def estimate(d, zones, feats, kind="ridge", post_filter=None):
    rows = []
    for zone in zones:
        z = d[d.zone == zone]
        pre = z[z.period == "pre"]
        m = make(kind).fit(pre[feats], pre.y)
        for grp, (per, months) in GROUPS.items():
            post = z[(z.period == per) & z.month.isin(months)]
            if post_filter is not None:
                post = post_filter(post, pre, months)
            if len(post) < 3:
                continue
            r = (post.y - m.predict(post[feats])).values
            rows.append({"zone": zone, "group": grp,
                         **effect_row(r, placebo_errors(pre, feats, kind, months))})
    return pd.DataFrame(rows)


def show(df, title, cols=("n", "effect_pct", "plac_lo", "plac_hi", "placebo_p")):
    print("\n" + title)
    print(df[["zone", "group", *cols]].round(2).to_string(index=False))


main = build_table(MAIN_ZONES)

# ------------------------------------------------------------------
# C1  Dependence on the offshore control predictors
# ------------------------------------------------------------------
specs = {"Main (Ridge, control + environment)": (FEATURES, "ridge"),
         "C1a No control predictors (environment only)": (ENV_FEATS, "ridge"),
         "C1b Control-only ratio model": (FEATURES, "ratio")}
res = []
for name, (feats, kind) in specs.items():
    e = estimate(main, MAIN_ZONES, feats, kind)
    e.insert(0, "spec", name)
    res.append(e)

# predictive skill of each specification (leave-one-year-out, pre data)
skill = []
for name, (feats, kind) in specs.items():
    for zone in MAIN_ZONES:
        pre = main[(main.zone == zone) & (main.period == "pre")]
        oof = pd.Series(np.nan, index=pre.index)
        for yr in pre.hyear.unique():
            tr, te = pre[pre.hyear != yr], pre[pre.hyear == yr]
            oof.loc[te.index] = make(kind).fit(tr[feats], tr.y).predict(te[feats])
        r = pre.y - oof
        skill.append({"spec": name, "zone": zone,
                      "R2": 1 - (r ** 2).sum() / ((pre.y - pre.y.mean()) ** 2).sum(),
                      "RMSE_log": np.sqrt((r ** 2).mean())})
skill = pd.DataFrame(skill)
skill.to_csv(os.path.join(OUT, "C1_skill.csv"), index=False)
print("\nC1  Leave-one-year-out skill on pre-restriction data:")
print(skill.pivot_table(index="spec", columns="zone", values="R2", sort=False)[MAIN_ZONES].round(2))

# ------------------------------------------------------------------
# C2  Were the control zones themselves affected?
# ------------------------------------------------------------------
ctrl_tab = build_table(["C_east", "C_west"])
c2 = estimate(ctrl_tab, ["C_east", "C_west"], ENV_FEATS, "ridge")
c2.to_csv(os.path.join(OUT, "C2_control_zone_effects.csv"), index=False)
show(c2, "C2  Effect of the restrictions on the CONTROL zones (environment-only model):")

# ------------------------------------------------------------------
# C3  Extrapolation: are restriction-period conditions inside the training range?
# ------------------------------------------------------------------
CONT = [f for f in FEATURES if f not in ("doy_sin", "doy_cos")]   # season is matched separately
ext_rows = []
for zone in MAIN_ZONES:
    z = main[main.zone == zone]
    pre_all = z[z.period == "pre"]
    for grp, (per, months) in GROUPS.items():
        pre = pre_all[pre_all.month.isin(months)]                    # same season
        post = z[(z.period == per) & z.month.isin(months)]
        lo, hi = pre[CONT].min(), pre[CONT].max()
        out = (post[CONT] < lo) | (post[CONT] > hi)
        mu, cov = pre[CONT].mean(), np.cov(pre[CONT].T)
        dx = (post[CONT] - mu).values
        md2 = np.einsum("ij,jk,ik->i", dx, np.linalg.pinv(cov), dx)
        thr = stats.chi2.ppf(0.975, len(CONT))
        row = {"zone": zone, "group": grp, "n_post": len(post),
               "share_any_outside_range": out.any(axis=1).mean(),
               "share_mahalanobis_gt_chi2_975": (md2 > thr).mean(),
               "share_pre_mahalanobis_gt_chi2_975": np.mean(
                   np.einsum("ij,jk,ik->i", (pre[CONT] - mu).values, np.linalg.pinv(cov),
                             (pre[CONT] - mu).values) > thr)}
        for f in CONT:
            row["out_" + f] = out[f].mean()
        ext_rows.append(row)
ext = pd.DataFrame(ext_rows)
ext.to_csv(os.path.join(OUT, "C3_extrapolation.csv"), index=False)
print("\nC3  Restriction-period observations outside the pre-restriction range of the same season:")
print(ext[["zone", "group", "n_post", "share_any_outside_range",
           "share_mahalanobis_gt_chi2_975", "share_pre_mahalanobis_gt_chi2_975"]].round(2).to_string(index=False))
outcols = [c for c in ext.columns if c.startswith("out_")]
worst = ext[outcols].mean().sort_values(ascending=False).head(5)
print("Predictors most often outside the range (mean share):")
print((worst.rename(lambda s: s[4:])).round(2).to_string())


def in_range(post, pre_all, months):
    pre = pre_all[pre_all.month.isin(months)]
    lo, hi = pre[CONT].min(), pre[CONT].max()
    return post[((post[CONT] >= lo) & (post[CONT] <= hi)).all(axis=1)]


e = estimate(main, MAIN_ZONES, FEATURES, "ridge", post_filter=in_range)
e.insert(0, "spec", "C3 In-range observations only")
res.append(e)

# ------------------------------------------------------------------
# C4  Stability of the model error over time
# ------------------------------------------------------------------
stab = []
for zone in MAIN_ZONES:
    pre = main[(main.zone == zone) & (main.period == "pre")]
    for grp, (_, months) in GROUPS.items():
        pl = placebo_errors(pre, FEATURES, "ridge", months)
        for yr, v in pl.items():
            stab.append({"zone": zone, "season": grp.split("(")[1].rstrip(")"),
                         "hyear": yr, "loyo_resid_pct": 100 * (np.exp(v) - 1)})
stab = pd.DataFrame(stab)
trend = []
for (zone, s), g in stab.groupby(["zone", "season"]):
    lr = stats.linregress(g.hyear, np.log(1 + g.loyo_resid_pct / 100))
    trend.append({"zone": zone, "season": s, "n_years": len(g),
                  "trend_pct_per_year": 100 * (np.exp(lr.slope) - 1), "p": lr.pvalue})
trend = pd.DataFrame(trend)

fwd = []
for zone in MAIN_ZONES:
    pre = main[(main.zone == zone) & (main.period == "pre")]
    for yr in range(2019, 2024):
        tr = pre[pre.hyear < yr]
        m = ridge().fit(tr[FEATURES], tr.y)
        for grp, (_, months) in GROUPS.items():
            te = pre[(pre.hyear == yr) & pre.month.isin(months)]
            if len(te) >= 3:
                fwd.append({"zone": zone, "season": grp.split("(")[1].rstrip(")"),
                            "test_season": f"{yr}/{yr + 1}", "n_train_years": tr.hyear.nunique(),
                            "n": len(te),
                            "forward_resid_pct": 100 * (np.exp((te.y - m.predict(te[FEATURES])).mean()) - 1)})
fwd = pd.DataFrame(fwd)
stab.to_csv(os.path.join(OUT, "C4a_loyo_residuals_by_year.csv"), index=False)
trend.to_csv(os.path.join(OUT, "C4a_residual_trend.csv"), index=False)
fwd.to_csv(os.path.join(OUT, "C4b_forward_validation.csv"), index=False)
print("\nC4a Leave-one-year-out mean residual (%) by year:")
print(stab.pivot_table(index=["season", "zone"], columns="hyear", values="loyo_resid_pct").round(1))
print("\nC4a Linear trend of the yearly residual:")
print(trend.round(3).to_string(index=False))
print("\nC4b Forward-in-time validation (train on earlier years only), mean residual (%):")
print(fwd.pivot_table(index=["season", "zone"], columns="test_season", values="forward_resid_pct").round(1))

# ------------------------------------------------------------------
# C5  Hazy dates removed (Feb–Apr, from the ACOLITE run of Step 3.8)
# ------------------------------------------------------------------
ac_file = os.path.join(BASE, "step3_8", "acolite_zone_medians.csv")
if os.path.exists(ac_file):
    ac = pd.read_csv(ac_file).drop_duplicates(["date", "zone"], keep="last")
    t = ac[ac.zone.isin(MAIN_ZONES)].groupby("date").valid_fraction.max()
    hazy = sorted(t[t < 0.05].index)
    print("\nC5  Dates removed as hazy (ACOLITE valid fraction < 0.05 in all four sectors):", ", ".join(hazy))
    d5 = build_table(MAIN_ZONES, drop_dates=hazy)
    e = estimate(d5, MAIN_ZONES, FEATURES, "ridge")
    e = e[e.group == "Closed (Feb–Apr)"]
    e.insert(0, "spec", "C5 Hazy dates removed")
    res.append(e)
else:
    print("\nC5 skipped: step3_8/acolite_zone_medians.csv not found")

# ------------------------------------------------------------------
# Summary of effects
# ------------------------------------------------------------------
allres = pd.concat(res, ignore_index=True)
allres.to_csv(os.path.join(OUT, "effects_all_checks.csv"), index=False)
print("\nEFFECT OF THE RESTRICTIONS (%) — placebo-based 95% interval in brackets")
tab = allres.assign(txt=allres.apply(
    lambda r: f"{r.effect_pct:+.1f} [{r.plac_lo:+.0f}, {r.plac_hi:+.0f}] n={r.n}", axis=1))
for grp in GROUPS:
    print(f"\n{grp}")
    print(tab[tab.group == grp].pivot_table(index="spec", columns="zone", values="txt",
                                            aggfunc="first", sort=False)[MAIN_ZONES].to_string())

# figure: effects by specification
specs_order = list(dict.fromkeys(allres.spec))
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
for ax, grp in zip(axes, GROUPS):
    yt, yl = [], []
    for i, zone in enumerate(MAIN_ZONES):
        for j, s in enumerate(specs_order):
            r = allres[(allres.spec == s) & (allres.zone == zone) & (allres.group == grp)]
            if r.empty:
                continue
            r = r.iloc[0]
            yv = i * (len(specs_order) + 1) + j
            ax.plot([r.plac_lo, r.plac_hi], [yv, yv], color="lightgrey", lw=3)
            ax.plot(r.effect_pct, yv, "o", color="k" if j == 0 else "#2c7bb6", ms=4)
            yt.append(yv); yl.append(f"{zone.replace('T_', '')}: {s.split(' (')[0]}")
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6)
    ax.invert_yaxis(); ax.axvline(0, color="red", lw=0.8)
    ax.set_title(grp); ax.set_xlabel("Effect on turbidity (%)"); ax.grid(alpha=0.3, axis="x")
fig.suptitle("Counterfactual checks (bar = placebo-based 95% interval)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_checks.png"), dpi=200); plt.close(fig)
print("\nAll outputs saved in:", OUT)
