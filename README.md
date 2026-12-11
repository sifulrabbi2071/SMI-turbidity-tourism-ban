# Tourism closures and nearshore turbidity at Saint Martin's Island

Code and data for the article *Tourism closures did not detectably reduce nearshore turbidity at Saint Martin's Island, Bay of Bengal: a Sentinel-2 counterfactual analysis*.

Md Siful Islam Rabbi, Afshana Parven

Department of Fisheries and Marine Science, Noakhali Science and Technology University, Noakhali 3814, Bangladesh

Archived versions (Zenodo):
- v2.0 (revised article, Regional Studies in Marine Science): https://doi.org/10.5281/zenodo.25102065
- v1.0: https://doi.org/10.5281/zenodo.23237200

## About the study

From November 2024, Bangladesh capped visitor numbers at Saint Martin's Island, its only coral-bearing island, and closed it to tourists from February to October in 2025 and again from February 2026. This study tested whether these restrictions reduced nearshore turbidity, with a chlorophyll index (NDCI) as a secondary indicator of nutrient enrichment. Turbidity was retrieved from 609 Sentinel-2 acquisition dates (2017–2026) for four nearshore and two offshore control sectors. Ridge regression models trained on pre-restriction data predicted the turbidity expected without the restrictions (the counterfactual). VIIRS night-time lights and Sentinel-1 vessel counts were used to check whether human activity had in fact declined.

## What is new in version 2.0

Version 2.0 accompanies the revised article and adds the supplementary analyses (Supplementary Sections S3–S8):

- comparison of satellite turbidity with in situ CTD profiles (Steps 2.7 and 3.7);
- reprocessing of February–April images with the ACOLITE aquatic atmospheric correction (Step 3.8);
- red-band censoring by Sen2Cor (Step 2.8);
- checks of the assumptions of the counterfactual (Step 3.9);
- turbidity near the main jetty and Sentinel-1 vessel counts (Steps 2.5, 2.9 and 3.10);
- season-by-season, post-monsoon and pooled estimates, including the largest reduction ruled out (Step 3.11);
- the chlorophyll index NDCI (Steps 2.10 and 3.12);
- updated figure scripts (Figs 1, 2, 6 and 7 and Supplementary Figs S2–S5).

All files of version 1.0 are retained unchanged, except the figure script for Fig. 2, which was updated.

## Repository structure

```
gee/       Google Earth Engine (JavaScript) scripts, Steps 2.1–2.10
python/    Python scripts for Google Colaboratory, Steps 3.1–3.12, and figure scripts
data/      inputs exported from Earth Engine (CSV and GeoJSON)
outputs/   analysis outputs of Steps 3.1–3.12 (CSV and text files)
```

Figures are not included, because their copyright is transferred to the publisher on publication. All figures can be regenerated with the scripts.

## Workflow

| Step | Script | What it does | Main output |
|---|---|---|---|
| 2.1 | gee/SMI_Step2_1_StudyArea.js | Dry-season shoreline (MNDWI), 0–1 km and 3–6 km rings | SMI_zones_v1 |
| 2.2 | gee/SMI_Step2_2_Sectors.js | Treatment sectors (N, E, W, S), control sectors (E, W), ferry corridor | data/SMI_zones_v2_geojson.geojson |
| 2.3 | gee/SMI_Step2_3_Turbidity.js | Sentinel-2 turbidity (Dogliotti et al., 2015) and red reflectance per zone and date | data/SMI_turbidity_timeseries_v2.csv |
| 2.4 | gee/SMI_Step2_4_Covariates.js | ERA5 wind, waves, SST and rainfall; CHIRPS rainfall | data/SMI_covariates_v1.csv |
| 2.5 | gee/SMI_Step2_5_Vessels.js | Part 1 only: static mask of permanent bright objects on Sentinel-1 images (2019–2022), used by Step 2.9 | Earth Engine asset SMI_S1_static_mask_v1 |
| 2.6 | gee/SMI_Step2_6_NightLights.js | VIIRS monthly night lights, island and Teknaf | data/SMI_night_lights_v1.csv |
| 2.7 | gee/SMI_Step2_7_Field_matchups.js | Sentinel-2 (Sen2Cor-based) turbidity at the CTD stations, 3 × 3 and 5 × 5 pixel windows | data/SMI_field_matchups_v1.csv |
| 2.8 | gee/SMI_Step2_8_Red_zero_censoring.js | Pixels removed because Sen2Cor set red reflectance to zero, per zone and date | data/SMI_red_zero_censoring_v1.csv |
| 2.9 | gee/SMI_Step2_9_Jetty_and_vessels.js | Turbidity in the jetty zones; bright-object (vessel) counts on every Sentinel-1 image | data/SMI_jetty_turbidity_v1.csv, data/SMI_vessel_counts_v2.csv |
| 2.10 | gee/SMI_Step2_10_NDCI.js | NDCI per zone and date (same pixels as Step 2.3) | data/SMI_ndci_timeseries_v1.csv |
| 3.1 | python/SMI_Step3_1_QC_EDA_colab.py | Quality control and merging | outputs/SMI_analysis_dataset_v1.csv |
| 3.2 | python/SMI_Step3_2_Counterfactual_colab.py | GOT4.10 tides, four models, leave-one-year-out cross-validation, effects | outputs/step3_2/ |
| 3.3 | python/SMI_Step3_3_Robustness_colab.py | Placebo intervals, robustness checks (incl. red reflectance), injection test, permutation importance, COVID-19 dates | outputs/step3_3/ |
| 3.4 | python/SMI_Step3_4_NightLights_colab.py | Night-light counterfactual (manipulation check) | outputs/step3_4/ |
| 3.5 | python/SMI_Step3_5_Manuscript_numbers_colab.py | Manuscript numbers and tables of version 1.0 | outputs/step3_5/ |
| 3.6 | python/SMI_Step3_6_Supplementary_colab.py | Supplementary Tables S1–S8 of version 1.0 (see the table of correspondence below) | outputs/step3_6/ |
| 3.7 | python/SMI_Step3_7_ACOLITE_matchups_colab.py | ACOLITE turbidity at the CTD stations, 14 and 19 October 2025 | outputs/step3_7/ |
| 3.8 | python/SMI_Step3_8_ACOLITE_FebApr_colab.py | ACOLITE reprocessing of 48 February–April dates (2023–2026) and comparison with Sen2Cor | outputs/step3_8/ |
| 3.9 | python/SMI_Step3_9_Counterfactual_checks_colab.py | Checks C1–C5 of the counterfactual | outputs/step3_9/ |
| 3.10 | python/SMI_Step3_10_Jetty_vessels_colab.py | Jetty-zone effects and vessel-count analysis | outputs/step3_10/ |
| 3.11 | python/SMI_Step3_11_Seasons_monsoon_pooled_colab.py | Usable dates by month, post-monsoon closure, season-by-season and pooled estimates | outputs/step3_11/ |
| 3.12 | python/SMI_Step3_12_NDCI_counterfactual_colab.py | Counterfactual analysis of NDCI | outputs/step3_12/ |
| Fig. 1 | python/SMI_Fig1_map_v2_colab.py | Study area, study zones and jetty zones | outputs/figures/ |
| Fig. 2 | python/SMI_Fig2_workflow_colab.py | Workflow diagram | outputs/figures/ |
| Figs 6–7 | python/SMI_Figs6_7_v2_colab.py | Effects by sector and pooled; robustness and counterfactual checks | outputs/figures/ |
| Figs S2–S5 | python/SMI_Supplementary_figs_v2_colab.py | Supplementary figures of Sections S3–S6 | outputs/figures/ |
| GA | python/SMI_Graphical_abstract_colab.py | Graphical abstract (version 1.0) | outputs/figures/ |

Figs 3–5 and Supplementary Fig. S1 are unchanged from version 1.0 and are produced by Step 3.5.

## Correspondence with the tables of the revised article

| Table in the revised article | Source file |
|---|---|
| Table 6 (cross-validation) | outputs/step3_2/cv_metrics.csv; outputs/step3_5/table5_cv.csv |
| Table 7 (effects; pooled rows) | outputs/step3_3/robustness_effects.csv (main specification); outputs/step3_2/effects.csv (MDE); outputs/step3_11/M4_pooled_estimates.csv (pooled rows) |
| Table 8 (robustness) | outputs/step3_3/robustness_effects.csv; outputs/step3_2/effects.csv (deep sectors); outputs/step3_9/effects_all_checks.csv (last three rows) |
| Tables S1–S4 | outputs/step3_6/TableS1–TableS4 |
| Tables S5–S7 | outputs/step3_6/TableS6–TableS8 (renumbered) |
| Table S8 | data/SMI_field_matchups_v1.csv; outputs/step3_7/SMI_acolite_matchups_v1.csv |
| Table S9 | CTD profiles of Rahman et al. (2026); not included (see below) |
| Table S10 | outputs/step3_8/acolite_vs_sen2cor_summary.csv |
| Table S11 | data/SMI_red_zero_censoring_v1.csv |
| Tables S12–S17 | outputs/step3_9/ (C1_skill, effects_all_checks, C2_control_zone_effects, C3_extrapolation, C4a_residual_trend, C4b_forward_validation) |
| Table S18 | outputs/step3_10/A1_jetty_counterfactual_effects.csv (and A2_jetty_gradient.csv, reported in the text) |
| Tables S19–S20 | outputs/step3_10/B1_tourist_season_vs_monsoon.csv, B2_vessel_restriction_effects.csv |
| Tables S21–S22 | outputs/step3_12/N1_sector_effects.csv, N2_sector_effects.csv, N3_pooled.csv |
| Tables S23–S25 | outputs/step3_11/M1_usable_dates_by_month.csv, M2_post_monsoon_closure.csv, M3_season_by_season.csv |

Table S5 of version 1.0 (monsoon closure, bootstrap only) is superseded by Table S24 of the revised article. The comparison with field values in Step 3.5 refers to version 1.0 and is superseded by Steps 2.7 and 3.7.

## How to reproduce

**Earth Engine (Steps 2.1–2.10).** Open each script in the Earth Engine Code Editor and replace the placeholder `YOUR_PROJECT_ID` with your own Google Cloud project ID. The sector polygons of Step 2.2 (north, south, west and ferry corridor) were digitised by hand in the Code Editor; the resulting zones are provided in `data/SMI_zones_v2_geojson.geojson`, so the later steps can be reproduced exactly without redrawing them. Steps 2.5 and 2.8–2.10 read the zones from an Earth Engine asset (`SMI_zones_v2`); upload the GeoJSON file as a table asset with this name first. Before Step 2.9, run Part 1 of Step 2.5 (set `RUN_PART = 1`) to create the static mask of permanent bright objects.

**Python (Steps 3.1–3.12 and figures).** The scripts were written for Google Colaboratory with Google Drive.

1. In your Google Drive, create the folder `SMI_project/` and copy all files of `data/` into it.
2. To start from the archived outputs instead of rerunning everything, also copy the folder `outputs/` into `SMI_project/`.
3. In Colab, mount Drive in a first cell (`from google.colab import drive; drive.mount('/content/drive')`), then paste a script into a second cell and run it.
4. Run the steps in the order of the table above.

Steps 3.7 and 3.8 download Sentinel-2 Level-1C scenes from the Copernicus Data Space Ecosystem and process them with ACOLITE. They need a free Copernicus Data Space account; the e-mail address and password are requested when the script runs and are not stored. ACOLITE is installed from GitHub; the commits used are recorded in `outputs/step3_7/acolite_settings.txt` (929063a) and `outputs/step3_8/acolite_settings.txt` (91f6a63). Step 3.8 processes about 48 scenes and can be run in several sessions; it resumes where it stopped.

Paths are set at the top of each script. The scripts also accept the environment variables `SMI_DATA` (input folder), `SMI_BASE` (output folder) and, for Steps 3.10 and 3.12, `SMI_PROJECT` (project folder).

## In situ data

Steps 2.7 and 3.7 compare satellite turbidity with CTD profiles recorded at six stations east of the island on 13–18 October 2025 (Rahman et al., 2026). Only the turbidity at 1 m depth at each station is used; these six values are written in the two scripts and appear in the match-up files. The full CTD profiles are not included in this archive and are available from the original authors on request.

## Software

The main analyses (Steps 3.1–3.6) were run in Google Colaboratory in September–October 2026 with Python 3.13.16, pandas 2.2.3, NumPy 2.1.3, scikit-learn 1.6.1, xgboost 3.4.1 and pyTMD 3.0.9. The supplementary analyses (Steps 3.7–3.12) were run with Python 3.13.18, pandas 2.2.3, NumPy 2.4.6, scikit-learn 1.6.1, statsmodels 0.15.0 and ACOLITE (Python version; commits 929063a and 91f6a63). All random processes use a fixed seed (42). Step 3.2 downloads the GOT4.10 tide model through pyTMD on first use and caches the predictions in `outputs/step3_2/tides_GOT410.csv`.

## Input data sources

All inputs are openly available. Except for the tide model and the Level-1C scenes, they were accessed through Google Earth Engine:

- Sentinel-2 MSI Level-2A surface reflectance (`COPERNICUS/S2_SR_HARMONIZED`; European Space Agency, Copernicus programme)
- Sentinel-2 MSI Level-1C top-of-atmosphere reflectance (Copernicus Data Space Ecosystem), for ACOLITE
- Cloud Score+ (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`)
- Sentinel-1 C-band SAR Ground Range Detected (`COPERNICUS/S1_GRD`; European Space Agency, Copernicus programme)
- JRC Global Surface Water (`JRC/GSW1_4/GlobalSurfaceWater`; European Commission Joint Research Centre)
- ERA5 hourly reanalysis (`ECMWF/ERA5/HOURLY`; European Centre for Medium-Range Weather Forecasts, Copernicus Climate Change Service)
- CHIRPS daily rainfall (`UCSB-CHG/CHIRPS/DAILY`; Climate Hazards Center, University of California, Santa Barbara)
- VIIRS Day/Night Band monthly composites (`NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG`; Earth Observation Group, Payne Institute for Public Policy, Colorado School of Mines)
- GOT4.10 ocean tide model (NASA Goddard Space Flight Center), accessed with pyTMD

## Licence

Code and data are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0); see `LICENSE`. The six in situ turbidity values described above remain the data of their original authors and should be cited as Rahman et al. (2026).

## How to cite

Please cite the article and this archive:

Rabbi, M.S.I., Parven, A., 2026. Code and data for: Tourism closures did not detectably reduce nearshore turbidity at Saint Martin's Island, Bay of Bengal: a Sentinel-2 counterfactual analysis (v2.0). Zenodo. https://doi.org/10.5281/zenodo.25102065

Rahman, R., Azam Chowdhury, K.M., Kibria, M.G., Capuano, T.A., 2026. Assessing the impact of tourism ban on ecosystem recovery in Saint Martin Marine Protected Area, Bangladesh. J. Environ. Manag. Tour. 17(2), 164–180. https://doi.org/10.14505/jemt.v17.2(82).06

## Contact

Md Siful Islam Rabbi (siful0216@student.nstu.edu.bd; sifulrabbi2871@gmail.com)
