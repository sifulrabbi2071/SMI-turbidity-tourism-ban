/**** Saint Martin's Island – Step 2.8: how often were clear-water pixels removed
 *    because Sen2Cor set red reflectance (B4) to zero?
 *
 * Background
 *   On 19 Oct 2025 the CTD stations were cloud- and glint-free (cs_cdf 0.88,
 *   B11 ~0) but every pixel failed the Step 2.3 test "0 < B4 < 0.15", because
 *   Sen2Cor returned B4 = 0 in very clear water. Such pixels are excluded from
 *   the zone medians, which could bias medians upwards on clear days and drop
 *   dates below the 30% valid-fraction threshold. This script quantifies the
 *   problem for every zone and date used in the analysis.
 *
 * For every acquisition date (same-date tiles mosaicked) and every zone it counts,
 *   n_total : pixels inside the image footprint
 *   n_water : pixels passing ALL Step 2.3 tests EXCEPT the red test
 *             (cs_cdf >= 0.60, MNDWI > 0, B11 < 0.03, B8A < 0.15)
 *   n_red0  : of these, pixels with B4 <= 0   (removed only because of red = 0)
 *   n_valid : of these, pixels with 0 < B4 < 0.15 (the pixels actually used)
 *   n_redhigh: of these, pixels with B4 >= 0.15
 *
 * Output (Google Drive, folder SMI_project): SMI_red_zero_censoring_v1.csv
 *
 * BEFORE RUNNING: set ZONES_ASSET to the zone asset used in Step 2.3
 *   (Assets tab, left panel -> the table with the zones; click it and copy
 *   the "Table ID", e.g. projects/YOUR_PROJECT_ID/assets/SMI_zones_v2).
 ****/

var ZONES_ASSET = 'projects/YOUR_PROJECT_ID/assets/SMI_zones_v2';
var START = '2017-01-01', END = '2026-10-01';     // same period as Step 2.3

var zones = ee.FeatureCollection(ZONES_ASSET)
  .filter(ee.Filter.neq('zone', 'island_land'))
  .filter(ee.Filter.neq('zone', 'ferry_corridor'));
var aoi = zones.geometry().bounds();

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate(START, END)
  .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf']);

function flags(img) {
  var s = img.select(['B3', 'B4', 'B8A', 'B11']).divide(10000);
  var red = s.select('B4');
  var water = img.select('cs_cdf').gte(0.60)
    .and(s.normalizedDifference(['B3', 'B11']).gt(0))
    .and(s.select('B11').lt(0.03))
    .and(s.select('B8A').lt(0.15));
  return ee.Image(ee.Image.cat([
    red.mask().rename('n_total'),
    water.rename('n_water'),
    water.and(red.lte(0)).rename('n_red0'),
    water.and(red.gt(0)).and(red.lt(0.15)).rename('n_valid'),
    water.and(red.gte(0.15)).rename('n_redhigh')
  ]).unmask(0).updateMask(red.mask())
    .copyProperties(img, ['system:time_start', 'SPACECRAFT_NAME']));
}

var dates = ee.List(s2.aggregate_array('system:time_start'))
  .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct().sort();

var table = ee.FeatureCollection(dates.map(function (d) {
  d = ee.Date(d);
  var day = s2.filterDate(d, d.advance(1, 'day'));
  var img = ee.ImageCollection(day.map(flags)).max();     // mosaic of 0/1 flags
  var stats = img.reduceRegions({
    collection: zones,
    reducer: ee.Reducer.sum().unweighted(),
    scale: 20, crs: 'EPSG:32646'
  });
  return stats.map(function (f) {
    return f.set({date: d.format('YYYY-MM-dd'),
                  spacecraft: day.first().get('SPACECRAFT_NAME')}).setGeometry(null);
  });
})).flatten();

print('Number of acquisition dates:', dates.size());
print('Example rows (first 20):', table.limit(20));

Export.table.toDrive({
  collection: table,
  description: 'SMI_red_zero_censoring_v1',
  folder: 'SMI_project',
  fileNamePrefix: 'SMI_red_zero_censoring_v1',
  fileFormat: 'CSV',
  selectors: ['date', 'spacecraft', 'zone', 'type', 'n_total', 'n_water', 'n_red0', 'n_valid', 'n_redhigh']
});
