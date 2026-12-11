"""
Saint Martin's Island — Fig. 1: study area, study zones and jetty zones
Revised version (Regional Studies in Marine Science, 2026).
Needs geopandas (pre-installed in Colab).
Run in Google Colaboratory after mounting Google Drive. Figures are written to
SMI_project/outputs/figures/.
"""
import os
DATA = os.environ.get("SMI_DATA", "/content/drive/MyDrive/SMI_project")       # files of data/
BASE = os.environ.get("SMI_BASE", os.path.join(DATA, "outputs"))             # files of outputs/
OUT = os.path.join(BASE, "figures"); os.makedirs(OUT, exist_ok=True)
import numpy as np, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
src=os.path.join(DATA,"SMI_zones_v2_geojson.geojson")
g=gpd.read_file(src).set_crs(4326, allow_override=True)
utm=g.to_crs(32646)
U={r.zone:r.geometry for r in utm.itertuples()}
isl=U["island_land"]
ring=isl.buffer(6000).difference(isl.buffer(3000))
geo=lambda geom: gpd.GeoSeries([geom],crs=32646).to_crs(4326)
corr=geo(U["ferry_corridor"].intersection(ring))
line300=geo(isl.buffer(300).boundary)
Z={k:geo(v) for k,v in U.items()}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8})
fig,ax=plt.subplots(figsize=(5.6,6.2))
col={"T_north":"#D55E00","T_east":"#E69F00","T_west":"#CC79A7","T_south":"#009E73","C_east":"#56B4E9","C_west":"#0072B2"}
for z in ["C_east","C_west"]:
    Z[z].plot(ax=ax,color=col[z],alpha=0.35,edgecolor=col[z],linewidth=0.6)
corr.plot(ax=ax,facecolor="none",edgecolor="0.45",hatch="////",linewidth=0.5)
for z in ["T_north","T_east","T_west","T_south"]:
    Z[z].plot(ax=ax,color=col[z],alpha=0.85,edgecolor="white",linewidth=0.4)
line300.plot(ax=ax,color="k",linewidth=0.4,linestyle=(0,(2,2)))
# jetty zones (Section 3.2): head of the main jetty, located on high-resolution imagery
from shapely.geometry import Point
JET=gpd.GeoSeries([Point(92.329421,20.632416)],crs=4326).to_crs(32646).iloc[0]
geo(JET.buffer(1000).boundary).plot(ax=ax,color="k",linewidth=0.7,linestyle=(0,(4,1.5)))
geo(JET.buffer(300).boundary).plot(ax=ax,color="k",linewidth=0.7)
Z["island_land"].plot(ax=ax,color="0.82",edgecolor="0.35",linewidth=0.4,zorder=4)
ax.plot(92.329421,20.632416,marker="*",ms=7,color="k",mec="white",mew=0.4,zorder=6)
tb=gpd.GeoSeries([U["C_east"].union(U["C_west"])],crs=32646).to_crs(4326).total_bounds
pad=0.006
ax.set_xlim(tb[0]-pad,tb[2]+pad); ax.set_ylim(tb[1]-pad,tb[3]+pad)
ax.set_aspect(1/np.cos(np.deg2rad(20.6)))
ib=Z["island_land"].total_bounds; cx=(ib[0]+ib[2])/2; cy=(ib[1]+ib[3])/2
def callout(z,xy,txt,c):
    p=Z[z].iloc[0].representative_point()
    ax.annotate(txt,xy=(p.x,p.y),xytext=xy,fontsize=7.5,fontweight="bold",color=c,ha="center",va="center",
                arrowprops=dict(arrowstyle="-",color="0.3",lw=0.5))
callout("T_north",(cx-0.030,ib[3]+0.015),"T-north",col["T_north"])
callout("T_east",(ib[2]+0.025,cy+0.008),"T-east","#9a6a00")
callout("T_west",(ib[0]-0.025,cy+0.008),"T-west",col["T_west"])
callout("T_south",(cx+0.025,ib[1]-0.016),"T-south",col["T_south"])
ax.text(tb[2]-0.024,cy-0.035,"C-east\n(control)",ha="center",fontsize=8,color="#0b4f75",fontweight="bold")
ax.text(tb[0]+0.024,cy-0.035,"C-west\n(control)",ha="center",fontsize=8,color="#0b4f75",fontweight="bold")
ax.set_xticks([92.25,92.30,92.35,92.40]); ax.set_xticklabels([f"{x:.2f}°E" for x in [92.25,92.30,92.35,92.40]])
ax.set_yticks([20.55,20.60,20.65]); ax.set_yticklabels([f"{y:.2f}°N" for y in [20.55,20.60,20.65]])
ax.tick_params(labelsize=7,direction="out",length=3); ax.set_xlabel(""); ax.set_ylabel("")
for s in ax.spines.values(): s.set_linewidth(0.6)
km=1/(111.32*np.cos(np.deg2rad(20.6)))
sx=tb[0]+0.004; sy=tb[1]+0.002
ax.plot([sx,sx+2*km],[sy,sy],color="k",lw=2,solid_capstyle="butt"); ax.text(sx+km,sy+0.003,"2 km",ha="center",fontsize=7)
nx=tb[2]-0.002; ny=tb[3]-0.018
ax.annotate("",xy=(nx,ny+0.012),xytext=(nx,ny),arrowprops=dict(arrowstyle="-|>",color="k",lw=0.8)); ax.text(nx,ny+0.0145,"N",ha="center",fontsize=8,fontweight="bold")
handles=[Patch(facecolor="white",edgecolor="0.3",label="Nearshore treatment sectors, 0–1 km (labelled)"),
 Line2D([0],[0],color="k",lw=0.6,ls=(0,(2,2)),label="300 m from shore (inner edge of deep variants)"),
 Patch(facecolor=col["C_west"],alpha=0.35,edgecolor=col["C_west"],label="Offshore control sectors, 3–6 km"),
 Patch(facecolor="none",edgecolor="0.45",hatch="////",label="Ferry corridor (excluded from controls)"),
 Patch(facecolor="0.82",edgecolor="0.35",label="Island (dry-season Sentinel-2 shoreline)"),
 Line2D([0],[0],marker="*",color="none",mfc="k",mec="white",ms=8,label="Head of the main jetty"),
 Line2D([0],[0],color="k",lw=0.7,label="300 m from the jetty head"),
 Line2D([0],[0],color="k",lw=0.7,ls=(0,(4,1.5)),label="1 km from the jetty head")]
ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(0.5,-0.06),ncol=2,fontsize=6.6,frameon=False,handlelength=2.2,columnspacing=1.2)
fig.savefig(OUT+"/Fig1_study_area.png",dpi=600,bbox_inches="tight",pad_inches=0.05)
fig.savefig(OUT+"/Fig1_study_area.pdf",bbox_inches="tight",pad_inches=0.05)
print(tb)
