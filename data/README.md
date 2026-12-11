# data/

Inputs exported from Google Earth Engine.

| File | Created by | Content |
|---|---|---|
| SMI_zones_v2_geojson.geojson | gee/SMI_Step2_2_Sectors.js | Study zones: island land, nearshore treatment sectors (0–1 km; N, E, W, S), offshore control sectors (3–6 km; E, W) and ferry corridor |
| SMI_turbidity_timeseries_v2.csv | gee/SMI_Step2_3_Turbidity.js | Zonal turbidity (FNU) and red reflectance per zone and Sentinel-2 date, with valid-pixel fraction |
| SMI_covariates_v1.csv | gee/SMI_Step2_4_Covariates.js | ERA5 wind, waves, sea-surface temperature and rainfall; CHIRPS catchment rainfall |
| SMI_night_lights_v1.csv | gee/SMI_Step2_6_NightLights.js | Monthly VIIRS night-time radiance, Saint Martin's Island and Teknaf |
| SMI_field_matchups_v1.csv | gee/SMI_Step2_7_Field_matchups.js | Sentinel-2 (Sen2Cor-based) turbidity in 3 × 3 and 5 × 5 pixel windows at the six CTD stations, 14 and 19 October 2025, with the in situ turbidity at 1 m (Rahman et al., 2026) |
| SMI_red_zero_censoring_v1.csv | gee/SMI_Step2_8_Red_zero_censoring.js | Per zone and date: pixels passing all quality tests except the red test, and those removed because red reflectance was zero |
| SMI_jetty_turbidity_v1.csv | gee/SMI_Step2_9_Jetty_and_vessels.js | Zonal turbidity for water 0–300 m and 300–1,000 m from the jetty head and for the northern sector beyond 1 km |
| SMI_vessel_counts_v2.csv | gee/SMI_Step2_9_Jetty_and_vessels.js | Bright-object (vessel) counts, bright pixels and coverage per Sentinel-1 image and zone |
| SMI_ndci_timeseries_v1.csv | gee/SMI_Step2_10_NDCI.js | Zonal normalised difference chlorophyll index (NDCI) per zone and Sentinel-2 date |
