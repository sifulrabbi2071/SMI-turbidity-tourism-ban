"""
Saint Martin's Island — Supplementary Figs S2–S5
Revised version (Regional Studies in Marine Science, 2026).
Inputs: outputs of Steps 3.7–3.10 (including the PNG maps written by Step 3.7
and the vessel figure written by Step 3.10) and data/SMI_turbidity_timeseries_v2.csv.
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
from PIL import Image, ImageDraw, ImageFont
IN=BASE
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.linewidth":0.6,"xtick.major.width":0.6,"ytick.major.width":0.6,
 "axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#222","xtick.color":"#333","ytick.color":"#333"})
GRID="#e6e6e6"
SEC={"T_north":"North","T_east":"East","T_west":"West","T_south":"South"}

# ---------- Fig S3: ACOLITE vs Sen2Cor ----------
ac=pd.read_csv(IN+"/step3_8/acolite_zone_medians.csv",parse_dates=["date"]).drop_duplicates(["date","zone"],keep="last")
ts=pd.read_csv(os.path.join(DATA,"SMI_turbidity_timeseries_v2.csv"),parse_dates=["date"])
Z=["T_north","T_east","T_west","T_south","C_east","C_west"]
s=ts[ts.zone.isin(Z)][["date","zone","turbidity_median"]].rename(columns={"turbidity_median":"s2c"})
d=ac.merge(s,on=["date","zone"]); d=d[(d.valid_fraction>=.3)&(d.acolite_median>0)&(d.s2c>0)]
f=d.groupby("date").zone.nunique(); d=d[d.date.isin(f[f==6].index)]
d["closure"]=d.date.dt.year>=2025
assert len(d)==168
summ=pd.read_csv(IN+"/step3_8/acolite_vs_sen2cor_summary.csv")
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,3.2),gridspec_kw={"width_ratios":[1,1.15]})
for cl,mk,c,lab in [(False,"o","#0072B2","Before restrictions (2023–2024)"),(True,"^","#D55E00","Closure (2025–2026)")]:
    q=d[d.closure==cl]; a.loglog(q.s2c,q.acolite_median,mk,ms=3.2,color=c,alpha=0.75,mew=0,label=lab)
lim=[0.3,60]; a.plot(lim,lim,"--",color="#555",lw=0.7,label="1:1 line"); a.set_xlim(lim); a.set_ylim(lim)
a.set_xlabel("Sen2Cor-based turbidity, zone median (FNU)"); a.set_ylabel("ACOLITE turbidity, zone median (FNU)")
a.grid(color=GRID,lw=0.5); a.set_axisbelow(True); a.legend(fontsize=6.5,frameon=False,loc="upper left")
a.text(0.97,0.04,"n = 168 zone–dates (28 dates)\nmedian ratio 0.35, r = 0.76",transform=a.transAxes,ha="right",va="bottom",fontsize=6.5)
a.set_title("(a) Zone medians, February–April",fontsize=8,loc="left")
y=np.arange(4)
for k,(corr,c,mk,off) in enumerate([("Sen2Cor","#0072B2","o",0.13),("ACOLITE","#D55E00","s",-0.13)]):
    q=summ[summ.correction==corr].set_index("sector").loc[list(SEC)]
    b.errorbar(q.change_pct,y+off,xerr=[q.change_pct-q.ci95_low_pct,q.ci95_high_pct-q.change_pct],fmt=mk,ms=4,color=c,
               ecolor=c,elinewidth=1,capsize=0,label=corr)
b.axvline(0,color="#555",lw=0.6); b.set_yticks(y); b.set_yticklabels(list(SEC.values())); b.invert_yaxis()
b.set_xlabel("Change in nearshore/control ratio,\nclosure vs 2023–2024 (%)"); b.grid(axis="x",color=GRID,lw=0.5); b.set_axisbelow(True)
b.legend(fontsize=6.5,frameon=False,loc="lower right"); b.set_title("(b) Closure effect on the turbidity ratio",fontsize=8,loc="left")
fig.tight_layout(); fig.savefig(OUT+"/FigS3_acolite_sen2cor.png",dpi=300); plt.close(fig)

# ---------- Fig S4: counterfactual checks ----------
e=pd.read_csv(IN+"/step3_9/effects_all_checks.csv")
SPEC=[("Main (Ridge, control + environment)","Main analysis","black","o"),
      ("C1a No control predictors (environment only)","C1a Environment only","#999999","v"),
      ("C1b Control-only ratio model","C1b Ratio model","#0072B2","s"),
      ("C3 In-range observations only","C3 In-range only","#009E73","D"),
      ("C5 Hazy dates removed","C5 Hazy dates removed","#D55E00","^")]
fig,axs=plt.subplots(1,2,figsize=(7.0,4.2),sharey=True)
for ax,(grp,title) in zip(axs,[("Capped (Nov–Jan)","(a) Capped seasons (November–January)"),("Closed (Feb–Apr)","(b) Closures (February–April)")]):
    for i,z in enumerate(SEC):
        for j,(sp,lab,c,mk) in enumerate(SPEC):
            r=e[(e.spec==sp)&(e.zone==z)&(e.group==grp)]
            yy=i*6+j
            if r.empty: continue
            r=r.iloc[0]
            ax.plot([r.plac_lo,r.plac_hi],[yy,yy],color=c,lw=1.0,alpha=0.55,solid_capstyle="butt")
            ax.plot(r.effect_pct,yy,mk,ms=4,color=c,mec="white",mew=0.4,label=lab if i==0 else None)
    ax.axvline(0,color="#555",lw=0.6); ax.grid(axis="x",color=GRID,lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("Effect on turbidity (%)"); ax.set_title(title,fontsize=8,loc="left")
    ax.set_xscale("symlog",linthresh=50) if False else None
axs[0].set_yticks([i*6+2 for i in range(4)]); axs[0].set_yticklabels(list(SEC.values())); axs[0].invert_yaxis()
axs[0].tick_params(axis="y",length=0)
h0,l0=axs[0].get_legend_handles_labels(); h1,l1=axs[1].get_legend_handles_labels()
for hh,ll in zip(h1,l1):
    if ll not in l0: h0.append(hh); l0.append(ll)
fig.legend(h0,l0,ncol=5,fontsize=6.3,frameon=False,loc="lower center",bbox_to_anchor=(0.5,0.0),handletextpad=0.3,columnspacing=1.0)
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(OUT+"/FigS4_checks.png",dpi=300); plt.close(fig)

# ---------- Fig S2: ACOLITE maps ----------
ims=[Image.open(IN+f"/step3_7/acolite_turbidity_2025-10-{dd}_T46QDH.png").convert("RGB") for dd in ("14","19")]
w=sum(i.width for i in ims); h=max(i.height for i in ims)
canvas=Image.new("RGB",(w,h+20),"white"); x=0
font=ImageFont.truetype(os.path.join(matplotlib.get_data_path(),"fonts/ttf/DejaVuSans-Bold.ttf"),34)
for k,im in enumerate(ims):
    canvas.paste(im,(x,20)); ImageDraw.Draw(canvas).text((x+15,10),"(a)" if k==0 else "(b)",fill="black",font=font); x+=im.width
canvas.save(OUT+"/FigS2_acolite_maps.png",dpi=(300,300))

# ---------- Fig S5: vessels (relabel titles of the analysis figure) ----------
im=Image.open(IN+"/step3_10/fig_vessels_by_season.png").convert("RGB")
dr=ImageDraw.Draw(im); W,H=im.size
f2=ImageFont.truetype(os.path.join(matplotlib.get_data_path(),"fonts/ttf/DejaVuSans.ttf"),30)
dr.rectangle([0,0,W,66],fill="white")
dr.text((110,18),"(a) Water within 1 km of the jetty head",fill="black",font=f2)
dr.text((1200,18),"(b) Northern sector",fill="black",font=f2)
im.save(OUT+"/FigS5_vessels.png",dpi=(300,300))
print("ok", W,H)
