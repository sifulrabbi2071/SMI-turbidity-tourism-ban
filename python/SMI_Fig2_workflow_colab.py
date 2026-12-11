"""
Saint Martin's Island — Fig. 2: workflow diagram
Revised version (Regional Studies in Marine Science, 2026).
No input files are needed.
Run in Google Colaboratory after mounting Google Drive. Figures are written to
SMI_project/outputs/figures/.
"""
import os
DATA = os.environ.get("SMI_DATA", "/content/drive/MyDrive/SMI_project")       # files of data/
BASE = os.environ.get("SMI_BASE", os.path.join(DATA, "outputs"))             # files of outputs/
OUT = os.path.join(BASE, "figures"); os.makedirs(OUT, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams["font.family"] = "DejaVu Sans"
W, H = 760, 660
fig = plt.figure(figsize=(7.0, 7.0 * (H - 36) / (W - 32)))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(20, W - 12); ax.set_ylim(H, 36); ax.axis("off")
EDGE = "#555555"; INK = "#111111"; QUIET = "#333333"; ACC = "#0072B2"


def box(x, y, w, h, name, lines, accent=False, fs=7.1, tfs=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8",
                                fc=("#e6f1f8" if accent else "white"), ec=(ACC if accent else EDGE),
                                lw=(1.4 if accent else 0.8)))
    ax.text(x + w / 2, y + 21, name, ha="center", va="baseline", fontsize=tfs, fontweight="bold", color=INK)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + 37 + 15.5 * i, l, ha="center", va="baseline", fontsize=fs, color=QUIET)


def path(pts, arrow=True):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    ax.plot(xs, ys, color=EDGE, lw=0.8, solid_capstyle="butt")
    if arrow:
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=EDGE, lw=0.8,
                                     shrinkA=0, shrinkB=0))


# row 1: data sources
box(36, 56, 160, 72, "Sentinel-2 MSI L2A", ["615 scenes, 609 dates", "Jan 2017 – Sep 2026"])
box(212, 56, 160, 72, "ERA5 and CHIRPS", ["wind, waves, SST", "Naf catchment rain"])
box(388, 56, 160, 72, "GOT4.10 tides", ["height at overpass", "24-h range, trend"])
box(564, 56, 160, 72, "VIIRS night lights", ["monthly composites", "island and Teknaf"])
# row 2
box(36, 172, 216, 104, "Study zones", ["MNDWI shoreline (dry season)", "0–1 km: N, E, W, S sectors",
                                       "3–6 km controls: E, W", "jetty: 0–300 m, 300–1000 m"])
box(272, 172, 216, 104, "Turbidity and NDCI", ["Cloud Score+ ≥ 0.60, MNDWI > 0", "Dogliotti et al. (2015)",
                                               "NDCI: (B5 − B4)/(B5 + B4)", "zone median; valid ≥ 30%"])
box(508, 172, 216, 104, "Predictors (17)", ["same-day control turbidity", "(control NDCI in NDCI models)",
                                            "ERA5 wind, waves, SST, rain", "tides, season, sun zenith"])
# row 3
box(36, 316, 216, 88, "Train: pre-restriction", ["Jan 2017 – Oct 2024", "COVID-2020 window excluded",
                                                  "4 models per treatment sector"])
box(272, 316, 216, 88, "Leave-one-year-out CV", ["May–Apr years held out", "ridge regression selected",
                                                  "R² 0.88–0.93 (log turbidity)"])
box(508, 316, 216, 88, "Predict counterfactual", ["Nov 2024 – Sep 2026", "effect = observed − predicted",
                                                   "turbidity in %, NDCI in units"])
# row 4
box(36, 444, 160, 120, "Uncertainty", ["bootstrap 95% CI", "placebo years (7)", "minimum detectable effect",
                                       "pooled four sectors", "largest reduction excluded"])
box(212, 444, 160, 120, "Robustness checks", ["pixel QC at 10% and 50%", "Nov–Apr training window",
                                              "XGBoost; deep sectors", "red reflectance",
                                              "known-effect injection"])
box(388, 444, 160, 120, "Supplementary analyses", ["in situ CTD comparison", "ACOLITE; red-band zeros",
                                                     "counterfactual checks", "jetty zones; vessels",
                                                     "seasons and monsoon"], tfs=7.6)
box(564, 444, 160, 120, "Manipulation check", ["island night lights", "vs counterfactual from",
                                               "Teknaf, trend, month"])
# row 5
box(36, 588, 688, 56, "Restriction effects on nearshore water quality",
    ["turbidity (primary) and NDCI (secondary): capped seasons (Nov–Jan) and closures (Feb–Apr), "
     "each judged against placebo years"], accent=True)
# connectors
path([(116, 128), (116, 172)])
path([(176, 128), (176, 148), (330, 148), (330, 172)])
path([(352, 128), (352, 150), (540, 150)], arrow=False)
path([(540, 128), (540, 172)])
path([(252, 224), (272, 224)]); path([(488, 224), (508, 224)])
path([(380, 276), (380, 296)], arrow=False)
path([(616, 276), (616, 296), (144, 296), (144, 316)])
path([(252, 360), (272, 360)]); path([(488, 360), (508, 360)])
path([(616, 404), (616, 424), (116, 424), (116, 444)])
path([(292, 424), (292, 444)]); path([(468, 424), (468, 444)])
path([(724, 92), (742, 92), (742, 504), (724, 504)])
for x in (116, 292, 468, 644):
    path([(x, 564), (x, 588)])
fig.savefig(f"{OUT}/Fig2_workflow.png", dpi=600); fig.savefig(f"{OUT}/Fig2_workflow.pdf")
print("ok")
