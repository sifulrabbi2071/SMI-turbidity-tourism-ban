"""
Saint Martin's Island – Step 3.8: does the atmospheric correction change the
closure result? (ACOLITE vs Sen2Cor, February–April)

Reviewer 1, comment 2: the Dogliotti et al. (2015) algorithm was applied to
Sen2Cor surface reflectance without a dedicated aquatic atmospheric correction.

This script re-processes the February–April Sentinel-2 dates of
    - the closure seasons (2025 and 2026), and
    - the two seasons before the restrictions (2023 and 2024),
with ACOLITE (dark spectrum fitting) and computes, for every date and zone, the
median TUR_Dogliotti2015 – the same statistic as Step 2.3. Only dates on which
all six zones were usable in the Sen2Cor analysis (valid fraction >= 0.30) are
used, so both corrections are compared on exactly the same dates.

It then compares the change in nearshore-to-control turbidity ratio
(closure vs pre-restriction) obtained with ACOLITE and with Sen2Cor. If the two
agree, the choice of atmospheric correction does not affect the conclusion.

The script is RESUMABLE: results are appended to a CSV in Google Drive after
every date, and dates already done are skipped. Each date needs ~5–8 minutes
(download ~700 MB + ACOLITE), so the whole set (~48 dates) takes several
hours. MAX_DATES_PER_RUN limits each run; simply run the cell again (in the
same or a new Colab session, after mounting Drive) until it reports that all
dates are done. The analysis at the end always uses all dates processed so far.

Needs in Google Drive, folder SMI_project:
    SMI_turbidity_timeseries_v2.csv   (Step 2.3 output, Sen2Cor values)
    SMI_zones_v2_geojson.geojson      (study zones)
Outputs in SMI_project/outputs/step3_8/:
    acolite_zone_medians.csv          one row per date x zone (appended)
    acolite_vs_sen2cor_summary.csv    final comparison table
    acolite_vs_sen2cor_scatter.png    zone medians, ACOLITE vs Sen2Cor
    acolite_settings.txt
"""
import os, glob, sys, json, shutil, zipfile, getpass, subprocess
import numpy as np
import pandas as pd
import requests

PROJECT = "/content/drive/MyDrive/SMI_project"
OUT = os.path.join(PROJECT, "outputs", "step3_8")
WORK = "/content/acolite_work"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)

PRE_YEARS = [2023, 2024]            # pre-restriction seasons used for comparison
CLOSURE_YEARS = [2025, 2026]
MONTHS = [2, 3, 4]                  # February–April
MAX_DATES_PER_RUN = 15              # run the cell again to continue
LIMIT = [20.51, 92.24, 20.70, 92.41]            # S, W, N, E crop: covers all six zones
ZONES6 = ["T_north", "T_east", "T_west", "T_south", "C_east", "C_west"]
TREAT = ["T_north", "T_east", "T_west", "T_south"]

RESULTS = os.path.join(OUT, "acolite_zone_medians.csv")

# ---------------------------------------------------------------------------
# 0. Dates to process (all six zones usable in the Sen2Cor analysis)
# ---------------------------------------------------------------------------
ts = pd.read_csv(os.path.join(PROJECT, "SMI_turbidity_timeseries_v2.csv"), parse_dates=["date"])
ts6 = ts[ts.zone.isin(ZONES6) & ts.date.dt.month.isin(MONTHS) &
         ts.date.dt.year.isin(PRE_YEARS + CLOSURE_YEARS)]
ok = ts6[ts6.valid_mean >= 0.30].groupby("date").zone.nunique()
DATES = sorted(d.strftime("%Y-%m-%d") for d in ok[ok == 6].index)
FLAGS = {"f_swir": 0, "f_cirrus": 1, "f_toa": 2, "f_negative": 3, "f_mixed": 5}   # ACOLITE l2_flags bits
COLS = ["date", "tile", "zone", "n_zone", "n_valid", "valid_fraction", "acolite_median"] + list(FLAGS)
if os.path.exists(RESULTS):
    old = pd.read_csv(RESULTS).reindex(columns=COLS)      # adds flag columns to rows of earlier runs
    old.to_csv(RESULTS, index=False)
    # a date counts as done if all six zones have a value, or if its flag diagnostics were recorded;
    # dates with gaps from the first run (no flag information) are processed once more
    g = old.drop_duplicates(["date", "zone"], keep="last").groupby("date")
    done = set(d for d, x in g if x.acolite_median.notna().all() or x.f_swir.notna().all())
else:
    done = set()
todo = [d for d in DATES if d not in done]
print(f"Dates selected: {len(DATES)}  | already done: {len(DATES) - len(todo)}  | to do: {len(todo)}")

# ---------------------------------------------------------------------------
# 1. Zones (point-in-polygon on the ACOLITE grid)
# ---------------------------------------------------------------------------
from matplotlib.path import Path
with open(os.path.join(PROJECT, "SMI_zones_v2_geojson.geojson")) as f:
    gj = json.load(f)
ZONE_POLYS = {}
for feat in gj["features"]:
    name = feat["properties"].get("zone")
    if name not in ZONES6:
        continue
    g = feat["geometry"]
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    ZONE_POLYS[name] = [[Path(np.asarray(r)[:, :2]) for r in p] for p in polys]

def zone_mask(lon, lat, name):
    pts = np.column_stack([lon.ravel(), lat.ravel()])
    inside = np.zeros(len(pts), bool)
    for rings in ZONE_POLYS[name]:
        m = rings[0].contains_points(pts)
        for hole in rings[1:]:
            m &= ~hole.contains_points(pts)
        inside |= m
    return inside.reshape(lon.shape)

# ---------------------------------------------------------------------------
# 2. ACOLITE
# ---------------------------------------------------------------------------
if not os.path.isdir("/content/acolite"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/acolite/acolite.git", "/content/acolite"], check=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                "netCDF4", "pyproj", "scikit-image", "h5py"], check=True)
ACOLITE_COMMIT = subprocess.run(["git", "-C", "/content/acolite", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
print("ACOLITE version (git commit):", ACOLITE_COMMIT)

SETTINGS = {
    "limit": ",".join(str(v) for v in LIMIT),
    "s2_target_res": 20,
    "aerosol_correction": "dark_spectrum",
    "dsf_aot_estimate": "fixed",
    "dsf_residual_glint_correction": "True",
    "l2w_parameters": "TUR_Dogliotti2015",
    "ancillary_data": "False",
    "l2w_export_geotiff": "False",
    "rgb_rhot": "False", "rgb_rhos": "False", "map_l2w": "False",
}
with open(os.path.join(OUT, "acolite_settings.txt"), "w") as f:
    f.write(f"ACOLITE git commit: {ACOLITE_COMMIT}\n")
    for k, v in SETTINGS.items():
        f.write(f"{k}={v}\n")

def run_acolite(safe_dir, outdir):
    os.makedirs(outdir, exist_ok=True)
    sfile = os.path.join(outdir, "settings.txt")
    with open(sfile, "w") as f:
        f.write(f"inputfile={safe_dir}\noutput={outdir}\n")
        for k, v in SETTINGS.items():
            f.write(f"{k}={v}\n")
    subprocess.run([sys.executable, "/content/acolite/launch_acolite.py", "--cli",
                    f"--settings={sfile}"], check=True)
    l2w = sorted(glob.glob(os.path.join(outdir, "*_L2W.nc")))
    if not l2w:
        raise RuntimeError("ACOLITE produced no L2W file")
    return l2w[-1]

# ---------------------------------------------------------------------------
# 3. Copernicus Data Space download
# ---------------------------------------------------------------------------
def get_token(user, pw):
    r = requests.post(
        "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
        data={"client_id": "cdse-public", "username": user, "password": pw, "grant_type": "password"},
        timeout=60)
    if r.status_code != 200:
        raise SystemExit("Login failed: " + r.text[:300])
    return r.json()["access_token"]

def find_l1c(date):
    d1 = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    flt = ("Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL1C') and "
           "OData.CSC.Intersects(area=geography'SRID=4326;POINT(92.3356 20.6256)') and "
           f"ContentDate/Start gt {date}T00:00:00.000Z and ContentDate/Start lt {d1}T00:00:00.000Z")
    r = requests.get("https://catalogue.dataspace.copernicus.eu/odata/v1/Products",
                     params={"$filter": flt, "$top": 20}, timeout=60)
    r.raise_for_status()
    prods = [(p["Id"], p["Name"]) for p in r.json()["value"]]
    prods.sort(key=lambda x: ("T46QDH" not in x[1], x[1]))   # prefer tile T46QDH
    return prods

def download(token, pid, name):
    target = os.path.join(WORK, "scene.zip")
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}"})
    url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({pid})/$value"
    resp = s.get(url, allow_redirects=False, stream=True, timeout=600)
    while resp.status_code in (301, 302, 303, 307):
        url = resp.headers["Location"]
        resp.close()
        resp = s.get(url, allow_redirects=False, stream=True, timeout=600)
    resp.raise_for_status()
    with resp as r, open(target, "wb") as f:
        for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
            f.write(chunk)
    with zipfile.ZipFile(target) as z:
        z.extractall(WORK)
    os.remove(target)
    return glob.glob(os.path.join(WORK, name.replace(".SAFE", "") + "*.SAFE"))[0]

# ---------------------------------------------------------------------------
# 4. Process the dates still to do
# ---------------------------------------------------------------------------
from netCDF4 import Dataset

if todo:
    user = input("Copernicus Data Space e-mail: ")
    pw = getpass.getpass("Copernicus Data Space password: ")
    get_token(user, pw)                      # checks the login once at the start
    for k, date in enumerate(todo[:MAX_DATES_PER_RUN], 1):
        print(f"\n[{k}/{min(len(todo), MAX_DATES_PER_RUN)}] {date}")
        try:
            prods = find_l1c(date)
            if not prods:
                print("  no Level-1C product found – skipped")
                continue
            pid, name = prods[0]
            safe = download(get_token(user, pw), pid, name)   # fresh token for every scene
            outdir = os.path.join(WORK, "acolite_" + date)
            l2w = run_acolite(safe, outdir)
            with Dataset(l2w) as nc:
                lat = np.ma.filled(nc.variables["lat"][:].astype(float), np.nan)
                lon = np.ma.filled(nc.variables["lon"][:].astype(float), np.nan)
                tur = np.ma.filled(nc.variables["TUR_Dogliotti2015"][:].astype(float), np.nan)
                fl = np.ma.filled(nc.variables["l2_flags"][:], 0).astype(np.int64)
            rows = []
            for z in ZONES6:
                m = zone_mask(lon, lat, z)
                v = tur[m & np.isfinite(tur)]
                row = {"date": date, "tile": [p for p in name.split("_") if p.startswith("T") and len(p) == 6][0],
                       "zone": z, "n_zone": int(m.sum()), "n_valid": int(v.size),
                       "valid_fraction": v.size / m.sum() if m.sum() else np.nan,
                       "acolite_median": float(np.median(v)) if v.size else np.nan}
                for key, bit in FLAGS.items():          # share of zone pixels removed by each mask
                    row[key] = float(((fl[m] >> bit) & 1).mean()) if m.sum() else np.nan
                rows.append(row)
            pd.DataFrame(rows, columns=COLS).to_csv(RESULTS, mode="a",
                                                    header=not os.path.exists(RESULTS), index=False)
            print("  saved:", ", ".join(f"{r['zone']} {r['acolite_median']:.2f}" for r in rows))
            if any(np.isnan(r["acolite_median"]) or r["valid_fraction"] < 0.30 for r in rows):
                print("  masked share (swir/cirrus/high-TOA/negative/mixed): " + "; ".join(
                    f"{r['zone']} " + "/".join(f"{r[k]:.2f}" for k in FLAGS) for r in rows))
        except Exception as e:
            print("  FAILED:", repr(e)[:300])
        finally:
            for p in glob.glob(os.path.join(WORK, "*.SAFE")) + glob.glob(os.path.join(WORK, "acolite_*")):
                shutil.rmtree(p, ignore_errors=True)
    del pw                                    # password is kept in memory only during the run

# ---------------------------------------------------------------------------
# 5. Compare ACOLITE and Sen2Cor on the same dates
# ---------------------------------------------------------------------------
if not os.path.exists(RESULTS):
    raise SystemExit("No results yet.")
ac = pd.read_csv(RESULTS, parse_dates=["date"]).drop_duplicates(["date", "zone"], keep="last")
s2c = ts[ts.zone.isin(ZONES6)][["date", "zone", "turbidity_median"]].rename(
    columns={"turbidity_median": "sen2cor_median"})
d = ac.merge(s2c, on=["date", "zone"], how="inner")
d = d[(d.valid_fraction >= 0.30) & (d.acolite_median > 0) & (d.sen2cor_median > 0)]
d["period"] = np.where(d.date.dt.year.isin(CLOSURE_YEARS), "closure", "pre")

# keep dates on which all six zones are valid for both corrections
full = d.groupby("date").zone.nunique()
d = d[d.date.isin(full[full == 6].index)]
remaining = len(DATES) - ac.date.nunique()
print(f"\nDates processed: {ac.date.nunique()} of {len(DATES)}"
      f"{'  -> run the cell again to continue' if remaining > 0 else '  (all done)'}")
print(f"Dates with all six zones valid in both corrections: {d.date.nunique()} "
      f"(pre {d[d.period=='pre'].date.nunique()}, closure {d[d.period=='closure'].date.nunique()})")

# (a) agreement of zone medians
lr = np.log(d.acolite_median / d.sen2cor_median)
r = np.corrcoef(np.log(d.acolite_median), np.log(d.sen2cor_median))[0, 1]
print(f"\nZone medians, ACOLITE / Sen2Cor: median ratio {np.exp(np.median(lr)):.2f} "
      f"(IQR {np.exp(lr.quantile(.25)):.2f}–{np.exp(lr.quantile(.75)):.2f}); "
      f"correlation of log values r = {r:.2f}; n = {len(d)}")

# Sen2Cor values on dates that ACOLITE masked completely (possible haze / thin cirrus)
gone = ac.groupby("date").acolite_median.apply(lambda x: x.isna().all())
gone = gone[gone].index
if len(gone):
    print("\nDates fully masked by ACOLITE, with Sen2Cor zone medians (FNU):")
    print(s2c[s2c.date.isin(gone)].pivot_table(index="date", columns="zone",
          values="sen2cor_median")[ZONES6].round(1).to_string())

# (b) change in nearshore/control ratio, closure vs pre, for both corrections
n_per = d.groupby("period").date.nunique()
if n_per.get("pre", 0) < 3 or n_per.get("closure", 0) < 3:
    raise SystemExit("\nNot enough dates in both periods yet for the closure comparison "
                     "- run the cell again to process more dates.")
rows = []
for col, lab in [("sen2cor_median", "Sen2Cor"), ("acolite_median", "ACOLITE")]:
    w = d.pivot_table(index=["date", "period"], columns="zone", values=col).reset_index()
    ctrl = np.exp((np.log(w["C_east"]) + np.log(w["C_west"])) / 2)
    for t in TREAT:
        w["lr"] = np.log(w[t] / ctrl)
        pre, clo = w[w.period == "pre"].lr, w[w.period == "closure"].lr
        diff = clo.mean() - pre.mean()
        se = np.sqrt(clo.var(ddof=1) / len(clo) + pre.var(ddof=1) / len(pre))
        rows.append({"correction": lab, "sector": t, "n_pre": len(pre), "n_closure": len(clo),
                     "ratio_pre": np.exp(pre.mean()), "ratio_closure": np.exp(clo.mean()),
                     "change_pct": 100 * (np.exp(diff) - 1),
                     "ci95_low_pct": 100 * (np.exp(diff - 1.96 * se) - 1),
                     "ci95_high_pct": 100 * (np.exp(diff + 1.96 * se) - 1)})
summ = pd.DataFrame(rows)
summ.to_csv(os.path.join(OUT, "acolite_vs_sen2cor_summary.csv"), index=False)
pd.set_option("display.width", 200)
print("\nChange in nearshore/control turbidity ratio, closure (Feb–Apr 2025–26) vs pre (Feb–Apr 2023–24):")
print(summ.round(2).to_string(index=False))

# (c) scatter plot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for p, mk in [("pre", "o"), ("closure", "^")]:
    q = d[d.period == p]
    ax.scatter(q.sen2cor_median, q.acolite_median, s=18, marker=mk, alpha=.7, label=p)
lim = [0.3, max(d.sen2cor_median.max(), d.acolite_median.max()) * 1.2]
ax.plot(lim, lim, "k--", lw=1, label="1:1")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Sen2Cor + Dogliotti, zone median (FNU)")
ax.set_ylabel("ACOLITE TUR_Dogliotti2015, zone median (FNU)")
ax.legend(); ax.set_title("February–April zone medians")
fig.savefig(os.path.join(OUT, "acolite_vs_sen2cor_scatter.png"), dpi=200, bbox_inches="tight")
print("\nSaved in:", OUT)
