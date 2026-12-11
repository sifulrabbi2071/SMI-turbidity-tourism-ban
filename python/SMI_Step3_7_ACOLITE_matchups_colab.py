"""
Saint Martin's Island – Step 3.7: ACOLITE turbidity at the CTD stations

Purpose
    Reviewer 1 asked (i) for validation against field data and (ii) whether
    applying the Dogliotti et al. (2015) algorithm to Sen2Cor surface
    reflectance, without a dedicated aquatic atmospheric correction, biases
    turbidity. This script processes the Sentinel-2 Level-1C scenes of
    14 and 19 October 2025 with ACOLITE (dark spectrum fitting, the aquatic
    atmospheric correction of Vanhellemont and Ruddick) and extracts
    TUR_Dogliotti2015 at the six CTD stations, in the same 3x3 (60 m) and
    5x5 (100 m) windows as the Earth Engine match-ups (Step 2.7).

What you need
    1. A free Copernicus Data Space Ecosystem account
       (https://dataspace.copernicus.eu). The script asks for the e-mail and
       password when it runs; they are not stored anywhere.
    2. SMI_field_matchups_v1.csv (from Step 2.7) in Google Drive,
       folder SMI_project. It is used to add the Earth Engine (Sen2Cor)
       values to the output table.

How to run in Colab
    Cell 1:  from google.colab import drive; drive.mount('/content/drive')
    Cell 2:  paste this script and run it. Downloading two L1C tiles takes
             about 5-15 minutes; ACOLITE then needs a few minutes per scene.

Outputs (Google Drive, SMI_project/outputs/step3_7/)
    SMI_acolite_matchups_v1.csv   one row per station x date x window
    acolite_turbidity_<date>.png  map of ACOLITE turbidity with the stations
    acolite_settings.txt          the ACOLITE settings used
"""
import os, glob, sys, shutil, zipfile, getpass, subprocess
import numpy as np
import pandas as pd
import requests

PROJECT = "/content/drive/MyDrive/SMI_project"
OUT = os.path.join(PROJECT, "outputs", "step3_7")
WORK = "/content/acolite_work"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)

DATES = ["2025-10-14", "2025-10-19"]          # Sentinel-2 dates with match-ups
LIMIT = [20.55, 92.25, 20.70, 92.42]           # S, W, N, E (crop around the island)
POINT = (92.3356, 20.6256)                     # lon, lat used to find the tiles

# CTD stations (decimal degrees; 14 Oct latitude corrected from 21° to 20°)
# field_T_1m: turbidity at 1 m (FTU); negative values = below the sensor zero offset
STATIONS = pd.DataFrame([
    ("S13", "2025-10-13", "08:25", 20.624986, 92.338503,  1.2),
    ("S14", "2025-10-14", "10:02", 20.625567, 92.335631,  2.9),
    ("S15", "2025-10-15", "07:43", 20.625330, 92.335900,  0.5),
    ("S16", "2025-10-16", "19:09", 20.623958, 92.340607, -0.7),
    ("S17", "2025-10-17", "19:14", 20.623958, 92.340607, -0.8),
    ("S18", "2025-10-18", "12:46", 20.623918, 92.336736, -0.7),
], columns=["station", "field_date", "field_time_local", "lat", "lon", "field_T_1m"])

# ---------------------------------------------------------------------------
# 1. Install ACOLITE
# ---------------------------------------------------------------------------
if not os.path.isdir("/content/acolite"):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/acolite/acolite.git", "/content/acolite"], check=True)
subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                "netCDF4", "pyproj", "scikit-image", "h5py"], check=True)
ACOLITE_COMMIT = subprocess.run(["git", "-C", "/content/acolite", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
print("ACOLITE version (git commit):", ACOLITE_COMMIT)

# ---------------------------------------------------------------------------
# 2. Download the Level-1C scenes from the Copernicus Data Space Ecosystem
# ---------------------------------------------------------------------------
user = input("Copernicus Data Space e-mail: ")
pw = getpass.getpass("Copernicus Data Space password: ")
tok = requests.post(
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token",
    data={"client_id": "cdse-public", "username": user, "password": pw, "grant_type": "password"},
    timeout=60)
tok.raise_for_status()
token = tok.json()["access_token"]
del pw

def find_l1c(date):
    d0 = date + "T00:00:00.000Z"
    d1 = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") + "T00:00:00.000Z"
    flt = ("Collection/Name eq 'SENTINEL-2' and contains(Name,'MSIL1C') and "
           f"OData.CSC.Intersects(area=geography'SRID=4326;POINT({POINT[0]} {POINT[1]})') and "
           f"ContentDate/Start gt {d0} and ContentDate/Start lt {d1}")
    r = requests.get("https://catalogue.dataspace.copernicus.eu/odata/v1/Products",
                     params={"$filter": flt, "$top": 20}, timeout=60)
    r.raise_for_status()
    return [(p["Id"], p["Name"]) for p in r.json()["value"]]

def download(pid, name):
    target = os.path.join(WORK, name.replace(".SAFE", "") + ".zip")
    safe_dir = os.path.join(WORK, name if name.endswith(".SAFE") else name + ".SAFE")
    if os.path.isdir(safe_dir):
        return safe_dir
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}"})
    url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({pid})/$value"
    resp = s.get(url, allow_redirects=False, stream=True, timeout=600)
    while resp.status_code in (301, 302, 303, 307):
        url = resp.headers["Location"]
        resp.close()
        resp = s.get(url, allow_redirects=False, stream=True, timeout=600)
    resp.raise_for_status()
    print("Downloading", name, "...")
    with resp as r, open(target, "wb") as f:
        for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
            f.write(chunk)
    with zipfile.ZipFile(target) as z:
        z.extractall(WORK)
    os.remove(target)
    found = glob.glob(os.path.join(WORK, name.replace(".SAFE", "") + "*.SAFE"))
    return found[0]

scenes = []
for date in DATES:
    prods = find_l1c(date)
    print(date, "->", [n for _, n in prods])
    for pid, name in prods:
        scenes.append((date, name, download(pid, name)))
if not scenes:
    raise SystemExit("No Level-1C scenes found – check the dates and the account.")

# ---------------------------------------------------------------------------
# 3. Run ACOLITE (dark spectrum fitting) on each scene
# ---------------------------------------------------------------------------
SETTINGS = {
    "limit": ",".join(str(v) for v in LIMIT),
    "s2_target_res": 20,
    "aerosol_correction": "dark_spectrum",
    "dsf_aot_estimate": "fixed",
    "dsf_residual_glint_correction": "True",
    "l2w_parameters": "TUR_Dogliotti2015,rhow_*",
    "ancillary_data": "False",
    "l2w_export_geotiff": "False",
    "rgb_rhot": "False", "rgb_rhos": "False", "map_l2w": "False",
}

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
        raise RuntimeError(f"ACOLITE produced no L2W file for {safe_dir}")
    return l2w[-1]

with open(os.path.join(OUT, "acolite_settings.txt"), "w") as f:
    f.write(f"ACOLITE git commit: {ACOLITE_COMMIT}\n")
    for k, v in SETTINGS.items():
        f.write(f"{k}={v}\n")

# ---------------------------------------------------------------------------
# 4. Extract turbidity at the stations
# ---------------------------------------------------------------------------
from netCDF4 import Dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def window(arr, i, j, half):
    sub = arr[max(i - half, 0): i + half + 1, max(j - half, 0): j + half + 1]
    v = sub[np.isfinite(sub)]
    return v

rows = []
for date, name, safe_dir in scenes:
    tile = [p for p in name.split("_") if p.startswith("T") and len(p) == 6][0]
    l2w = run_acolite(safe_dir, os.path.join(WORK, f"acolite_{date}_{tile}"))
    with Dataset(l2w) as nc:
        lat = np.ma.filled(nc.variables["lat"][:].astype(float), np.nan)
        lon = np.ma.filled(nc.variables["lon"][:].astype(float), np.nan)
        tur = np.ma.filled(nc.variables["TUR_Dogliotti2015"][:].astype(float), np.nan)
        red_name = [v for v in nc.variables if v.startswith("rhow_") and v.split("_")[1].isdigit() and 655 <= int(v.split("_")[1]) <= 675]
        red = np.ma.filled(nc.variables[red_name[0]][:].astype(float), np.nan) if red_name else None
    for _, st in STATIONS.iterrows():
        d2 = (lat - st.lat) ** 2 + ((lon - st.lon) * np.cos(np.radians(st.lat))) ** 2
        i, j = np.unravel_index(np.nanargmin(d2), d2.shape)
        dist_m = float(np.sqrt(d2[i, j]) * 111320)
        dt_h = (pd.Timestamp(date + " 04:33") -
                (pd.Timestamp(st.field_date + " " + st.field_time_local) - pd.Timedelta(hours=6))
                ).total_seconds() / 3600
        if abs(dt_h) > 72:
            continue
        for half, label in [(1, "3x3 (60 m)"), (2, "5x5 (100 m)")]:
            v = window(tur, i, j, half)
            rv = window(red, i, j, half) if red is not None else np.array([])
            rows.append({
                "station": st.station, "field_date": st.field_date,
                "field_time_local": st.field_time_local, "field_T_1m": st.field_T_1m,
                "s2_date": date, "tile": tile, "dt_hours_approx": round(dt_h, 1),
                "window": label, "nearest_pixel_m": round(dist_m, 1),
                "n": int(v.size), "acolite_T_median": np.median(v) if v.size else np.nan,
                "acolite_T_mean": v.mean() if v.size else np.nan,
                "acolite_T_sd": v.std(ddof=1) if v.size > 1 else np.nan,
                "acolite_rhow_red_median": np.median(rv) if rv.size else np.nan,
            })

    # map for visual checking
    fig, ax = plt.subplots(figsize=(7, 7))
    m = ax.pcolormesh(lon, lat, tur, vmin=0, vmax=15, cmap="RdYlBu_r", shading="auto")
    ax.scatter(STATIONS.lon, STATIONS.lat, s=25, c="k", marker="o", label="CTD stations")
    ax.set_xlim(92.29, 92.37); ax.set_ylim(20.59, 20.66)
    ax.set_aspect(1 / np.cos(np.radians(20.62)))
    plt.colorbar(m, ax=ax, label="ACOLITE TUR_Dogliotti2015 (FNU)")
    ax.set_title(f"ACOLITE turbidity, {date} ({tile})")
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(OUT, f"acolite_turbidity_{date}_{tile}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

res = pd.DataFrame(rows)

# add the Earth Engine (Sen2Cor) values from Step 2.7, if available
gee_file = os.path.join(PROJECT, "SMI_field_matchups_v1.csv")
if os.path.exists(gee_file):
    gee = pd.read_csv(gee_file)[["station", "s2_date", "window", "T_median", "n"]]
    gee = gee.rename(columns={"T_median": "sen2cor_T_median", "n": "sen2cor_n"})
    res = res.merge(gee, on=["station", "s2_date", "window"], how="left")
else:
    print("NOTE: SMI_field_matchups_v1.csv not found in", PROJECT, "- Sen2Cor columns not added.")

res.to_csv(os.path.join(OUT, "SMI_acolite_matchups_v1.csv"), index=False)

pd.set_option("display.width", 200)
cols = [c for c in ["station", "s2_date", "tile", "dt_hours_approx", "window", "n",
                    "field_T_1m", "acolite_T_median", "sen2cor_T_median"] if c in res.columns]
print("\nMatch-ups (field at 1 m, FTU; satellite, FNU):")
print(res[cols].round(2).to_string(index=False))
print("\nSaved in:", OUT)
