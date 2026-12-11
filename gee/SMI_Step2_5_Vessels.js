/**************************************************************
 * Saint Martin's Island — Step 2.5
 * Vessel counts from Sentinel-1 radar (SAR) — "was the tourism
 * restriction actually reflected in boat activity?"
 *
 * Method (simple CFAR-type detection):
 *   a pixel is a possible vessel if it is (i) bright in VV
 *   (> ABS_DB) and (ii) much brighter than the surrounding sea
 *   (> local background + DIFF_DB). Adjacent bright pixels are
 *   joined into one object; objects >= MIN_PIX pixels are counted.
 *   Permanent bright objects (jetty, rocks, fixed fishing stakes)
 *   are removed with a "static mask" (PART 1).
 *
 * HOW TO USE
 *   PART 1: set RUN_PART = 1 → Run → Tasks → RUN export of the
 *           static mask (may take 30–90 min). Wait until finished.
 *   PART 2: set RUN_PART = 2 → Run → check map + Console →
 *           Tasks → RUN export of the vessel counts CSV.
 *
 * Version : 1.1 (October 2026) — example image now covers the whole
 *           island; RUN_PART set to 2
 **************************************************************/

// ============================================================
// 0. SETTINGS
// ============================================================
var RUN_PART = 2;                       // <-- 1 first, then 2 (static mask already done)

var PROJECT_ID = 'YOUR_PROJECT_ID';
var START = '2017-01-01';
var END   = '2026-10-01';

var ABS_DB       = -10;   // vessel pixel must be brighter than this (dB, VV)
var DIFF_DB      = 8;     // ... and this much brighter than local sea (dB)
var BG_RADIUS    = 250;   // m, size of the local "sea background" window
var MIN_PIX      = 2;     // minimum object size (10 m pixels)
var SHORE_BUFFER = 60;    // m, ignore breaking waves right at the shoreline
var STATIC_FREQ  = 0.30;  // pixel bright in >30% of images = permanent object

var STATIC_ASSET = 'projects/' + PROJECT_ID + '/assets/SMI_S1_static_mask_v1';

// ============================================================
// 1. ZONES AND SEA MASK
// ============================================================
var zones = ee.FeatureCollection('projects/' + PROJECT_ID + '/assets/SMI_zones_v2');
var island = zones.filter(ee.Filter.eq('zone', 'island_land')).geometry();
var countZones = zones.filter(ee.Filter.neq('zone', 'island_land'));   // T_*, C_*, ferry_corridor
var aoi = countZones.geometry().bounds();

var inZones = ee.Image(0).paint(countZones, 1);
var nearShore = ee.Image(0).paint(ee.FeatureCollection([ee.Feature(island.buffer(SHORE_BUFFER, 5))]), 1);
var gswWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).gt(50);
var sea = inZones.and(nearShore.not()).and(gswWater);       // open water only

// ============================================================
// 2. SENTINEL-1 COLLECTION
// ============================================================
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi)
  .filterDate(START, END)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .select('VV');

// Bright-object detection (0/1 image, sea pixels only)
function bright(img) {
  var vv = img.select('VV');
  var bg = vv.focal_mean({radius: BG_RADIUS, kernelType: 'square', units: 'meters'});
  return vv.gt(ABS_DB).and(vv.subtract(bg).gt(DIFF_DB)).and(sea).rename('b');
}

// ============================================================
// PART 1 — STATIC MASK (permanent bright objects)
// ============================================================
if (RUN_PART === 1) {
  var ref = s1.filterDate('2019-01-01', '2023-01-01');
  print('Images used for static mask:', ref.size());
  var freq = ref.map(bright).mean().rename('freq').clip(aoi);
  Map.centerObject(aoi, 11);
  Map.addLayer(freq, {min: 0, max: 0.5, palette: ['000000', 'ffff00', 'ff0000']},
               'How often a pixel is bright (red = permanent)');
  Export.image.toAsset({
    image: freq.toFloat(),
    description: 'SMI_S1_static_mask_v1',
    assetId: STATIC_ASSET,
    region: aoi,
    scale: 10,
    maxPixels: 1e10
  });
  print('PART 1 ready: go to Tasks and RUN the export. Then set RUN_PART = 2.');
}

// ============================================================
// PART 2 — VESSEL COUNTS FOR EVERY IMAGE
// ============================================================
if (RUN_PART === 2) {
  var staticOK = ee.Image(STATIC_ASSET).unmask(0).lt(STATIC_FREQ);

  // Overpass times and image numbers
  var withInfo = s1.map(function (img) {
    var d = ee.Date(img.get('system:time_start'));
    return img.set({hour_utc: d.get('hour'), year: d.get('year')});
  });
  print('Images per year:', withInfo.aggregate_histogram('year'));
  print('Overpass hour (UTC) counts:', withInfo.aggregate_histogram('hour_utc'));
  print('Pass direction counts:', s1.aggregate_histogram('orbitProperties_pass'));

  function detectObjects(img) {
    var b = bright(img).and(staticOK).selfMask();
    var size = b.connectedPixelCount(100, true);
    return b.updateMask(size.gte(MIN_PIX));
  }

  var reducer = ee.Reducer.countDistinct().combine(ee.Reducer.mean(), '', true);

  var rows = s1.map(function (img) {
    var obj = detectObjects(img);
    var labels = obj.connectedComponents(ee.Kernel.square(1), 100).select('labels');
    var cov = img.select('VV').mask().unmask(0).gt(0).and(sea).rename('cov');  // image covers zone?
    var stats = labels.addBands(cov).reduceRegions({
      collection: countZones, reducer: reducer, scale: 10, tileScale: 4});
    var d = ee.Date(img.get('system:time_start'));
    return stats.map(function (f) {
      return ee.Feature(null, {
        date: d.format('YYYY-MM-dd'),
        time_utc: d.format('HH:mm'),
        pass: img.get('orbitProperties_pass'),
        platform: img.get('platform_number'),
        rel_orbit: img.get('relativeOrbitNumber_start'),
        zone: f.get('zone'),
        type: f.get('type'),
        area_km2: f.get('area_km2'),
        n_vessels: f.get('labels_countDistinct'),
        coverage: f.get('cov_mean')
      });
    });
  }).flatten();

  print('Preview of first 5 rows:', rows.limit(5));

  // ---- Visual check on one tourist-season image (January 2024) ----
  // Example image that fully covers the island + 1.5 km (tourist season)
  var ex = ee.Image(s1.filterDate('2024-01-01', '2024-02-01')
    .filter(ee.Filter.contains({leftField: '.geo', rightValue: island.buffer(1500, 10)}))
    .first());
  print('Example image date/time:', ee.Date(ex.get('system:time_start')).format('YYYY-MM-dd HH:mm'),
        ex.get('orbitProperties_pass'));
  Map.centerObject(island, 12);
  Map.addLayer(ex.select('VV').clip(aoi), {min: -25, max: 0}, 'Radar image VV (dB), Jan 2024');
  Map.addLayer(detectObjects(ex).clip(aoi), {palette: ['ff0000']}, 'Detected vessels (red)');
  Map.addLayer(ee.Image(STATIC_ASSET).gte(STATIC_FREQ).selfMask(), {palette: ['ffff00']},
               'Permanent objects removed (yellow)', false);
  Map.addLayer(ee.Image().byte().paint(countZones, 1, 1), {palette: ['00ffff']}, 'Zones');

  Export.table.toDrive({
    collection: rows,
    description: 'SMI_vessel_counts_v1',
    folder: 'SMI_project',
    fileFormat: 'CSV',
    selectors: ['date', 'time_utc', 'pass', 'platform', 'rel_orbit',
                'zone', 'type', 'area_km2', 'n_vessels', 'coverage']
  });
}
