"""
Saint Martin's Island — Figs 6 and 7: effects by sector, pooled estimates and robustness
Revised version (Regional Studies in Marine Science, 2026).
Inputs: outputs of Steps 3.2, 3.3, 3.9 and 3.11.
Run in Google Colaboratory after mounting Google Drive. Figures are written to
SMI_project/outputs/figures/.
"""
import os
DATA = os.environ.get("SMI_DATA", "/content/drive/MyDrive/SMI_project")       # files of data/
BASE = os.environ.get("SMI_BASE", os.path.join(DATA, "outputs"))             # files of outputs/
OUT = os.path.join(BASE, "figures"); os.makedirs(OUT, exist_ok=True)
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
G = BASE; IN = BASE
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#222", "xtick.color": "#333", "ytick.color": "#333"})
SEC = ["T_north", "T_east", "T_west", "T_south"]; LAB = {"T_north": "North", "T_east": "East", "T_west": "West", "T_south": "South"}
COL = {"T_north": "#D55E00", "T_east": "#E69F00", "T_west": "#CC79A7", "T_south": "#009E73"}
GRID = "#e6e6e6"
GR = [("Capped (Nov–Jan)", "(a) Capped seasons (Nov–Jan)"), ("Closed (Feb–Apr)", "(b) Closures (Feb–Apr)")]
rb = pd.read_csv(G + "/step3_3/robustness_effects.csv")
e2 = pd.read_csv(G + "/step3_2/effects.csv"); e2 = e2[e2.model == "M1_Ridge"]
m4 = pd.read_csv(IN + "/step3_11/M4_pooled_estimates.csv").set_index("estimate")
POOL = {"Capped (Nov–Jan)": "Capped (Nov–Jan), both seasons", "Closed (Feb–Apr)": "Closed (Feb–Apr), both seasons"}
main = rb[rb.spec.str.startswith("Main")]

# ---------------- Fig 6: effects by sector and pooled ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
YP = -4.6
for ax, (grp, title) in zip(axs, GR):
    for i, z in enumerate(SEC):
        r = main[(main.zone == z) & (main.group == grp)].iloc[0]
        mde = float(e2[(e2.zone == z) & (e2.group == grp)].MDE_pct.iloc[0]); mred = 100 * mde / (100 + mde)
        yv = -i
        ax.plot([r.plac_lo, r.plac_hi], [yv, yv], color="#d9d9d9", lw=7, solid_capstyle="butt", zorder=1)
        ax.plot([r.boot_lo, r.boot_hi], [yv, yv], color="#444", lw=1.4, zorder=2)
        ax.plot(r.effect_pct, yv, "o", ms=6, color=COL[z], mec="white", mew=0.8, zorder=3)
        ax.plot([-mred, -mred], [yv - 0.28, yv + 0.28], color="#0072B2", lw=1.2, zorder=2)
    p = m4.loc[POOL[grp]]
    ax.plot([p.plac_lo, p.plac_hi], [YP, YP], color="#d9d9d9", lw=7, solid_capstyle="butt", zorder=1)
    ax.plot([p.boot_lo, p.boot_hi], [YP, YP], color="#444", lw=1.4, zorder=2)
    ax.plot(p.effect_pct, YP, "D", ms=6, color="#222", mec="white", mew=0.8, zorder=3)
    ax.plot([-p.MDE_pct, -p.MDE_pct], [YP - 0.28, YP + 0.28], color="#0072B2", lw=1.2, zorder=2)
    ax.axhline(-3.8, color="#bbb", lw=0.5, ls=(0, (3, 2)))
    ax.axvline(0, color="#555", lw=0.7)
    ax.set_title(title, fontsize=8, loc="left"); ax.set_xlabel("Effect on turbidity (%)")
    ax.set_xlim(-35, 35); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axs[0].set_yticks([0, -1, -2, -3, YP]); axs[0].set_yticklabels([LAB[z] for z in SEC] + ["Pooled"])
axs[0].get_yticklabels()[-1].set_fontweight("bold")
h = [Line2D([0], [0], marker="o", color="none", mfc="#777", mec="white", ms=6, label="Sector estimate"),
     Line2D([0], [0], marker="D", color="none", mfc="#222", mec="white", ms=6, label="Pooled estimate"),
     Line2D([0], [0], color="#444", lw=1.4, label="Bootstrap 95% CI"),
     Line2D([0], [0], color="#d9d9d9", lw=7, label="Placebo-based 95% interval"),
     Line2D([0], [0], color="#0072B2", lw=1.2, label="Minimum detectable reduction")]
fig.legend(handles=h, ncol=3, fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.9, columnspacing=1.8, handlelength=2.0)
fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(f"{OUT}/Fig6_effects.png", dpi=600)
fig.savefig(f"{OUT}/Fig6_effects.pdf"); plt.close(fig)

# ---------------- Fig 7: robustness and counterfactual checks ----------------
ch = pd.read_csv(IN + "/step3_9/effects_all_checks.csv")
specs = [("rb", "Main (valid≥0.30, Ridge)", "Main analysis", "o"),
         ("rb", "valid≥0.10", "Valid fraction ≥ 0.10", "^"),
         ("rb", "valid≥0.50", "Valid fraction ≥ 0.50", "v"),
         ("rb", "Train Nov–Apr only", "Training on Nov–Apr", "s"),
         ("rb", "XGBoost", "XGBoost", "D"),
         ("deep", None, "Deep sectors (300–1000 m)", "P"),
         ("rb", "Red reflectance (B4)", "Red reflectance", "X"),
         ("ch", "C1b Control-only ratio model", "Control-only ratio model", "<"),
         ("ch", "C3 In-range observations only", "In-range observations only", "h"),
         ("ch", "C5 Hazy dates removed", "Hazy dates removed", "*")]
n = len(specs)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
for ax, (grp, title) in zip(axs, GR):
    for i, z in enumerate(SEC):
        for j, (src, sp, lab, mk) in enumerate(specs):
            if src == "deep":
                q = e2[(e2.zone == z + "_deep") & (e2.group == grp)]
            elif src == "rb":
                q = rb[(rb.spec == sp) & (rb.zone == z) & (rb.group == grp)]
            else:
                q = ch[(ch.spec == sp) & (ch.zone == z) & (ch.group == grp)]
            if q.empty:
                continue
            val = float(q.effect_pct.iloc[0])
            yv = -i - (j - (n - 1) / 2) * 0.085
            ax.plot(val, yv, mk, ms=(5.5 if j == 0 else (5.2 if mk == "*" else 4.0)), color=COL[z],
                    mec=("#222" if j == 0 else "white"), mew=(0.6 if j == 0 else 0.4), alpha=1 if j == 0 else 0.85,
                    zorder=3 if j == 0 else 2)
    ax.axvline(0, color="#555", lw=0.7); ax.set_xlim(-12, 20)
    ax.set_title(title, fontsize=8, loc="left"); ax.set_xlabel("Effect on turbidity (%)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axs[0].set_yticks([0, -1, -2, -3]); axs[0].set_yticklabels([LAB[z] for z in SEC])
h = [Line2D([0], [0], marker=mk, color="none", mfc="#888", mec=("#222" if j == 0 else "white"),
            ms=(9 if mk == "*" else 5.5), label=l) for j, (_, _, l, mk) in enumerate(specs)]
fig.legend(handles=h, ncol=4, fontsize=6.3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.15, 1, 1)); fig.savefig(f"{OUT}/Fig7_robustness.png", dpi=600)
fig.savefig(f"{OUT}/Fig7_robustness.pdf"); plt.close(fig)

# print values used, for checking against tables
print(main[["zone", "group", "effect_pct"]].round(1).to_string())
print(m4.loc[list(POOL.values()), ["effect_pct", "boot_lo", "boot_hi", "plac_lo", "plac_hi", "MDE_pct"]].round(1))
