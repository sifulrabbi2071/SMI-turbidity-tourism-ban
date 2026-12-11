/**** Saint Martin's Island – Step 2.7: Sentinel-2 match-ups with CTD field turbidity
 *
 * Purpose
 *   Extract Sentinel-2 turbidity at the exact positions of the CTD casts of
 *   13–18 October 2025 (raw data of Rahman et al., 2026), using EXACTLY the
 *   same pixel tests and Dogliotti et al. (2015) algorithm as Step 2.3, so the
 *   field values can be compared with pixel values instead of sector medians.
 *
 * What it does
 *   1. Defines the six CTD stations (decimal degrees; the 14 Oct latitude is
 *      written 21°37'32.04" in the data sheet and is taken as 20°37'32.04").
 *   2. Finds every Sentinel-2 L2A date between 10 and 22 October 2025,
 *      mosaics same-date tiles and applies the Step 2.3 masks and algorithm.
 *   3. For every station x date pair, computes statistics in a 3x3-pixel
 *      (60 m) and a 5x5-pixel (100 m) window at 20 m resolution.
 *   4. Exports one CSV to Google Drive (folder SMI_project):
 *      SMI_field_matchups_v1.csv
 *
 * How to run
 *   Paste into the Earth Engine Code Editor and press Run, then open the
 *   Tasks tab and click RUN next to "SMI_field_matchups_v1".
 ****/

// ---------------------------------------------------------------------------
// 1. CTD stations
//    T_1m    : turbidity at 1 m (FTU)
//    T_1to2m : mean of the 1 m and 2 m readings (FTU)
//    The 0 m readings (22–89 FTU) are not used: they are taken before the
//    sensor is fully submerged. Negative values are kept as recorded.
// ---------------------------------------------------------------------------
function station(id, lon, lat, date, timeLocal, t1, t12, zone, distShore) {
  return ee.Feature(ee.Geometry.Point([lon, lat]), {
    station: id, field_date: date, field_time_local: timeLocal,
    field_T_1m: t1, field_T_1to2m: t12,
    zone: zone, dist_shore_m: distShore,
    field_datetime_utc: ee.Date(date + 'T' + timeLocal + ':00', 'Asia/Dhaka').millis()
  });
}

var stations = ee.FeatureCollection([
  station('S13', 92.338503, 20.624986, '2025-10-13', '08:25',  1.2,  1.15, 'outside (T_east edge)', 1143),
  station('S14', 92.335631, 20.625567, '2025-10-14', '10:02',  2.9,  3.20, 'T_north / T_east edge',  856),
  station('S15', 92.335900, 20.625330, '2025-10-15', '07:43',  0.5,  0.45, 'T_east',                 879),
  station('S16', 92.340607, 20.623958, '2025-10-16', '19:09', -0.7, -0.65, 'outside (east)',        1356),
  station('S17', 92.340607, 20.623958, '2025-10-17', '19:14', -0.8, -0.75, 'outside (east)',        1356),
  station('S18', 92.336736, 20.623918, '2025-10-18', '12:46', -0.7, -0.70, 'T_east',                 953)
]);

// ---------------------------------------------------------------------------
// 2. Sentinel-2 L2A + Cloud Score+  (same tests as Step 2.3)
// ---------------------------------------------------------------------------
var START = '2025-10-10', END = '2025-10-23';
var aoi = stations.geometry().buffer(2000);

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate(START, END)
  .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf']);

function prep(img) {
  var s = img.select(['B3', 'B4', 'B8A', 'B11']).divide(10000);
  var red = s.select('B4'), nir = s.select('B8A'), swir = s.select('B11');
  var mndwi = s.normalizedDifference(['B3', 'B11']);
  var ok = img.select('cs_cdf').gte(0.60)
    .and(mndwi.gt(0))
    .and(swir.lt(0.03))
    .and(red.gt(0)).and(red.lt(0.15))
    .and(nir.lt(0.15));
  // Dogliotti et al. (2015), Eq. 1-2 of the manuscript
  var tRed = red.multiply(228.1).divide(ee.Image(1).subtract(red.divide(0.1641)));
  var tNir = nir.multiply(3078.9).divide(ee.Image(1).subtract(nir.divide(0.2112)));
  var w = red.subtract(0.05).divide(0.02).clamp(0, 1);
  var t = tRed.multiply(ee.Image(1).subtract(w)).add(tNir.multiply(w)).rename('T');
  var good = t.addBands(red.rename('rho_red')).updateMask(ok);
  var footprint = ee.Image(1).updateMask(red.mask()).rename('n_total');
  return ee.Image(good.addBands(footprint).copyProperties(img, ['system:time_start', 'SPACECRAFT_NAME']));
}

// one mosaic per acquisition date
var dates = ee.List(s2.aggregate_array('system:time_start'))
  .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct().sort();

var CRS = 'EPSG:32646', SCALE = 20;

function windowStats(img, halfWidth, label) {
  var regions = stations.map(function (f) {
    return f.setGeometry(f.geometry().buffer(halfWidth).bounds());
  });
  var reducer = ee.Reducer.median().setOutputs(['median'])
    .combine(ee.Reducer.mean().setOutputs(['mean']), null, true)
    .combine(ee.Reducer.stdDev().setOutputs(['sd']), null, true)
    .combine(ee.Reducer.count().setOutputs(['n']), null, true);
  var stats = img.select(['T', 'rho_red']).reduceRegions({
    collection: regions, reducer: reducer, scale: SCALE, crs: CRS
  });
  var tot = img.select('n_total').reduceRegions({
    collection: regions, reducer: ee.Reducer.count().setOutputs(['n_total']), scale: SCALE, crs: CRS
  });
  var totList = tot.aggregate_array('n_total');
  return ee.FeatureCollection(stats.toList(100).zip(totList).map(function (pair) {
    pair = ee.List(pair);
    return ee.Feature(pair.get(0)).set('n_total', pair.get(1), 'window', label);
  }));
}

var matchups = ee.FeatureCollection(dates.map(function (d) {
  d = ee.Date(d);
  var day = s2.filterDate(d, d.advance(1, 'day'));
  var img = ee.ImageCollection(day.map(prep)).mosaic();
  var t0 = ee.Number(day.aggregate_min('system:time_start'));
  var craft = ee.String(day.first().get('SPACECRAFT_NAME'));
  var both = windowStats(img, 30, '3x3 (60 m)').merge(windowStats(img, 50, '5x5 (100 m)'));
  return both.map(function (f) {
    var dtH = ee.Number(t0).subtract(ee.Number(f.get('field_datetime_utc'))).divide(3600000);
    return f.set({
      s2_date: d.format('YYYY-MM-dd'),
      s2_time_utc: ee.Date(t0).format('HH:mm'),
      spacecraft: craft,
      dt_hours: dtH,
      abs_dt_days: dtH.abs().divide(24)
    }).setGeometry(null);
  });
})).flatten();

// keep pairs within +-3 days (all others are not useful match-ups)
matchups = matchups.filter(ee.Filter.lte('abs_dt_days', 3));

var COLS = ['station', 'zone', 'dist_shore_m', 'field_date', 'field_time_local',
  'field_T_1m', 'field_T_1to2m', 's2_date', 's2_time_utc', 'spacecraft', 'dt_hours',
  'window', 'n', 'n_total', 'T_median', 'T_mean', 'T_sd', 'rho_red_median'];

// rename reducer outputs to clearer column names
matchups = matchups.map(function (f) {
  return f.set({
    T_median: f.get('T_median'), T_mean: f.get('T_mean'), T_sd: f.get('T_sd'),
    n: f.get('T_n'), rho_red_median: f.get('rho_red_median')
  });
});

// ---------------------------------------------------------------------------
// 3. Checks in the Console and on the map
// ---------------------------------------------------------------------------
print('Sentinel-2 dates found (10–22 Oct 2025):', dates);
print('Match-ups within ±3 days (first 60 rows):', matchups.select(COLS).limit(60));

Map.centerObject(stations, 15);
var tc = s2.filterDate('2025-10-14', '2025-10-15').mosaic().select(['B4', 'B3', 'B2']);
Map.addLayer(tc, {min: 0, max: 1500}, 'Sentinel-2 true colour, 14 Oct 2025');
var t14 = ee.ImageCollection(s2.filterDate('2025-10-14', '2025-10-15').map(prep)).mosaic().select('T');
Map.addLayer(t14, {min: 0, max: 15, palette: ['0b2a5b', '2c7fb8', '7fcdbb', 'edf8b1', 'fdae61', 'd7191c']},
  'Turbidity (FNU), 14 Oct 2025');
Map.addLayer(stations, {color: 'red'}, 'CTD stations');

// ---------------------------------------------------------------------------
// 4. Export
// ---------------------------------------------------------------------------
Export.table.toDrive({
  collection: matchups,
  description: 'SMI_field_matchups_v1',
  folder: 'SMI_project',
  fileNamePrefix: 'SMI_field_matchups_v1',
  fileFormat: 'CSV',
  selectors: COLS
});
