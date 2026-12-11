/**************************************************************
 * Saint Martin's Island — Step 2.10
 * Chlorophyll index (NDCI) time series for every zone
 * (Reviewer 1, comment 6: turbidity alone does not represent nutrient
 *  pollution and ecosystem effects)
 *
 * NDCI (Normalised Difference Chlorophyll Index; Mishra & Mishra, 2012,
 * Remote Sensing of Environment 117: 394–406):
 *     NDCI = (R708 - R665) / (R708 + R665)  =  (B5 - B4) / (B5 + B4)
 * Higher NDCI = more chlorophyll-a (phytoplankton), the usual satellite
 * proxy for nutrient enrichment. It is a band ratio, so it is less
 * sensitive to atmospheric-correction errors than single-band values.
 *
 * EXACTLY the same images, pixel tests, daily mosaics, zones and 20 m
 * scale as Step 2.3 (turbidity); one extra test: B5 > 0.
 * The turbidity of the same pixels is exported too, so the two
 * indicators can be compared directly.
 *
 * Output (Google Drive, folder SMI_project): SMI_ndci_timeseries_v1.csv
 * HOW TO RUN: Run -> Tasks tab -> RUN next to SMI_ndci_timeseries_v1
 *             (about 20–60 minutes).
 **************************************************************/

var PROJECT_ID = 'YOUR_PROJECT_ID';
var START = '2017-01-01';
var END   = '2026-10-01';               // same period as Step 2.3

var CLEAR_THRESHOLD = 0.60, SWIR_MAX = 0.03, RED_MAX = 0.15, SCALE = 20;
var A_RED = 228.1,  C_RED = 0.1641, A_NIR = 3078.9, C_NIR = 0.2112;
var BLEND_LOW = 0.05, BLEND_HIGH = 0.07;

// ---------------------------------------------------------------
// 1. Zones (four nearshore sectors + two offshore controls)
// ---------------------------------------------------------------
var zones = ee.FeatureCollection('projects/' + PROJECT_ID + '/assets/SMI_zones_v2')
  .filter(ee.Filter.inList('type', ['treatment', 'control']));
var aoi = zones.geometry().bounds();
print('Zones used (should be 6):', zones.aggregate_array('zone'));

// ---------------------------------------------------------------
// 2. Sentinel-2 preparation (Step 2.3 tests + B5 > 0)
// ---------------------------------------------------------------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate(START, END)
  .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf']);

function prep(img) {
  var r = img.select(['B3', 'B4', 'B5', 'B8A', 'B11']).divide(10000);
  var red = r.select('B4'), re = r.select('B5'), nir = r.select('B8A');
  var valid = img.select('cs_cdf').gte(CLEAR_THRESHOLD)
    .and(r.normalizedDifference(['B3', 'B11']).gt(0))
    .and(r.select('B11').lt(SWIR_MAX))
    .and(red.gt(0)).and(red.lt(RED_MAX))
    .and(nir.lt(RED_MAX))
    .and(re.gt(0));
  var ndci = re.subtract(red).divide(re.add(red)).rename('ndci');
  var tRed = red.multiply(A_RED).divide(ee.Image(1).subtract(red.divide(C_RED)));
  var tNir = nir.multiply(A_NIR).divide(ee.Image(1).subtract(nir.divide(C_NIR)));
  var w = red.subtract(BLEND_LOW).divide(BLEND_HIGH - BLEND_LOW).clamp(0, 1);
  var turb = tRed.multiply(ee.Image(1).subtract(w)).add(tNir.multiply(w)).rename('turbidity');
  return ee.Image(ndci.addBands(turb).addBands(re.rename('rho_re')).updateMask(valid)
    .copyProperties(img, ['system:time_start', 'SPACECRAFT_NAME', 'MEAN_SOLAR_ZENITH_ANGLE']));
}
var prepped = s2.map(prep);

// ---------------------------------------------------------------
// 3. Daily mosaics (as Step 2.3)
// ---------------------------------------------------------------
var dates = prepped.aggregate_array('system:time_start')
  .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct();
var daily = ee.ImageCollection.fromImages(dates.map(function (d) {
  var start = ee.Date.parse('YYYY-MM-dd', d);
  var col = prepped.filterDate(start, start.advance(1, 'day'));
  var first = ee.Image(col.first());
  return col.mosaic().set({date: d, 'system:time_start': first.get('system:time_start'),
    spacecraft: first.get('SPACECRAFT_NAME'), sun_zenith: first.get('MEAN_SOLAR_ZENITH_ANGLE'),
    n_tiles: col.size()});
}));
print('Number of acquisition dates:', dates.size());

// ---------------------------------------------------------------
// 4. Zonal statistics
// ---------------------------------------------------------------
var MAX_BUCKETS = 10000;
var reducer = ee.Reducer.median(MAX_BUCKETS)
  .combine(ee.Reducer.mean(), '', true)
  .combine(ee.Reducer.percentile([25, 75], null, MAX_BUCKETS), '', true)
  .combine(ee.Reducer.count(), '', true);

var rows = daily.map(function (img) {
  var valid = img.select('ndci').mask().rename('valid');
  var stats = img.select(['ndci', 'turbidity', 'rho_re']).addBands(valid).reduceRegions({
    collection: zones, reducer: reducer, scale: SCALE, tileScale: 4});
  return stats.map(function (f) {
    return ee.Feature(null, f.toDictionary()).set({
      date: img.get('date'), time_utc: ee.Date(img.get('system:time_start')).format('HH:mm'),
      spacecraft: img.get('spacecraft'), sun_zenith: img.get('sun_zenith'), n_tiles: img.get('n_tiles')});
  });
}).flatten();
print('Preview of first 3 rows:', rows.limit(3));

// ---------------------------------------------------------------
// 5. Map preview (one clear winter day)
// ---------------------------------------------------------------
var ex = ee.Image(s2.filterDate('2024-01-01', '2024-02-01').sort('CLOUDY_PIXEL_PERCENTAGE').first());
Map.centerObject(zones, 11);
Map.setOptions('SATELLITE');
Map.addLayer(prep(ex).select('ndci'), {min: -0.2, max: 0.2,
  palette: ['08306b', '2171b5', '6baed6', 'c7e9c0', '74c476', '238b45', '00441b']}, 'NDCI example, Jan 2024');
Map.addLayer(ee.Image().byte().paint(zones, 1, 1), {palette: ['ffffff']}, 'Zones');
print('Example image date:', ee.Date(ex.get('system:time_start')).format('YYYY-MM-dd'));

// ---------------------------------------------------------------
// 6. Export
// ---------------------------------------------------------------
Export.table.toDrive({
  collection: rows, description: 'SMI_ndci_timeseries_v1', folder: 'SMI_project', fileFormat: 'CSV',
  selectors: ['date', 'time_utc', 'spacecraft', 'sun_zenith', 'n_tiles', 'zone', 'type', 'area_km2',
              'valid_mean', 'valid_count', 'ndci_median', 'ndci_mean', 'ndci_p25', 'ndci_p75', 'ndci_count',
              'turbidity_median', 'rho_re_median']
});
