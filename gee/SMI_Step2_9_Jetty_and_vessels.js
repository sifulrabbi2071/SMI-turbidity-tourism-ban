/**** Saint Martin's Island – Step 2.9: jetty zones and vessel counts
 *    (Reviewer 1, comment 5)
 *
 * Two questions:
 *  A. Is there a turbidity signal close to the jetty, where tourist vessels
 *     berth, that is diluted in the large sector medians?
 *     -> Sentinel-2 turbidity, with EXACTLY the Step 2.3 method, for three
 *        new zones:
 *          J_0_300     water within 300 m of the jetty head
 *          J_300_1000  water 300–1000 m from the jetty head
 *          T_north_far T_north without the 1000 m around the jetty
 *  B. Did vessel activity actually change during the restrictions?
 *     -> bright-object (vessel) counts in every Sentinel-1 radar image for
 *        J_0_1000 (water within 1 km of the jetty), the ferry corridor and
 *        all sectors. Version 1 of this count (Step 2.5) returned empty
 *        values; this version counts objects in a way that cannot return
 *        empty values and also exports the number of bright pixels.
 *
 * HOW TO USE
 *   1. MODE = 'check'  -> Run. On the map, find the jetty (a long, narrow
 *      pier on the north-eastern shore). If the red point is NOT on the
 *      head (seaward end) of the jetty: click the Inspector tab (top right),
 *      click the jetty head on the map, copy the two numbers shown under
 *      "Point (lon, lat)" into JETTY below, and Run again.
 *      Also look at the layer "Detected bright objects (red)" for the
 *      example radar image: boats should appear as small red dots.
 *   2. MODE = 'run'    -> Run -> Tasks tab -> RUN both exports:
 *        SMI_jetty_turbidity_v1   (Sentinel-2, about 20–60 min)
 *        SMI_vessel_counts_v2     (Sentinel-1, about 20–60 min)
 ****/

var MODE  = 'run';                         // 'check' first, then 'run' (checked on 1 Dec 2026)
var JETTY = [92.329421, 20.632416];        // [lon, lat] of the jetty head – checked on the map (1 Dec 2026)

var PROJECT_ID = 'YOUR_PROJECT_ID';
var START = '2017-01-01', END = '2026-10-01';   // same period as Step 2.3

// ---------------------------------------------------------------------------
// 1. Zones
// ---------------------------------------------------------------------------
var zones  = ee.FeatureCollection('projects/' + PROJECT_ID + '/assets/SMI_zones_v2');
var island = zones.filter(ee.Filter.eq('zone', 'island_land')).geometry();
var tNorth = zones.filter(ee.Filter.eq('zone', 'T_north')).geometry();
var jetty  = ee.Geometry.Point(JETTY);

function zoneFeature(geom, name, type) {
  return ee.Feature(geom, {zone: name, type: type, area_km2: geom.area(10).divide(1e6)});
}
var j300  = jetty.buffer(300, 5).difference(island, 5);
var j1000 = jetty.buffer(1000, 5).difference(island, 5);
var jettyZones = ee.FeatureCollection([
  zoneFeature(j300, 'J_0_300', 'jetty'),
  zoneFeature(j1000.difference(jetty.buffer(300, 5), 5), 'J_300_1000', 'jetty'),
  zoneFeature(tNorth.difference(jetty.buffer(1000, 5), 5), 'T_north_far', 'treatment_far')
]);
var vesselZones = zones.filter(ee.Filter.neq('zone', 'island_land'))
  .merge(ee.FeatureCollection([zoneFeature(j1000, 'J_0_1000', 'jetty')]));
var aoi = vesselZones.geometry().bounds();

// ---------------------------------------------------------------------------
// 2A. Sentinel-2 turbidity (identical to Step 2.3)
// ---------------------------------------------------------------------------
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi).filterDate(START, END)
  .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf']);

function prep(img) {
  var r = img.select(['B3', 'B4', 'B8A', 'B11']).divide(10000);
  var red = r.select('B4'), nir = r.select('B8A');
  var valid = img.select('cs_cdf').gte(0.60)
    .and(r.normalizedDifference(['B3', 'B11']).gt(0))
    .and(r.select('B11').lt(0.03))
    .and(red.gt(0)).and(red.lt(0.15))
    .and(nir.lt(0.15));
  var tRed = red.multiply(228.1).divide(ee.Image(1).subtract(red.divide(0.1641)));
  var tNir = nir.multiply(3078.9).divide(ee.Image(1).subtract(nir.divide(0.2112)));
  var w = red.subtract(0.05).divide(0.02).clamp(0, 1);
  var turb = tRed.multiply(ee.Image(1).subtract(w)).add(tNir.multiply(w)).rename('turbidity');
  return ee.Image(turb.addBands(red.rename('rho_red')).updateMask(valid)
    .copyProperties(img, ['system:time_start', 'SPACECRAFT_NAME', 'MEAN_SOLAR_ZENITH_ANGLE']));
}
var prepped = s2.map(prep);
var s2dates = prepped.aggregate_array('system:time_start')
  .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct();
var daily = ee.ImageCollection.fromImages(s2dates.map(function (d) {
  var start = ee.Date.parse('YYYY-MM-dd', d);
  var col = prepped.filterDate(start, start.advance(1, 'day'));
  var first = ee.Image(col.first());
  return col.mosaic().set({date: d, 'system:time_start': first.get('system:time_start'),
    spacecraft: first.get('SPACECRAFT_NAME'), sun_zenith: first.get('MEAN_SOLAR_ZENITH_ANGLE'),
    n_tiles: col.size()});
}));
var MAX_BUCKETS = 10000;
var s2reducer = ee.Reducer.median(MAX_BUCKETS)
  .combine(ee.Reducer.mean(), '', true)
  .combine(ee.Reducer.percentile([25, 75], null, MAX_BUCKETS), '', true)
  .combine(ee.Reducer.count(), '', true);
var turbRows = daily.map(function (img) {
  var valid = img.select('turbidity').mask().rename('valid');
  var stats = img.select(['turbidity', 'rho_red']).addBands(valid).reduceRegions({
    collection: jettyZones, reducer: s2reducer, scale: 20, tileScale: 4});
  return stats.map(function (f) {
    return ee.Feature(null, f.toDictionary()).set({
      date: img.get('date'), time_utc: ee.Date(img.get('system:time_start')).format('HH:mm'),
      spacecraft: img.get('spacecraft'), sun_zenith: img.get('sun_zenith'), n_tiles: img.get('n_tiles')});
  });
}).flatten();

// ---------------------------------------------------------------------------
// 2B. Sentinel-1 bright objects (same detection settings as Step 2.5)
// ---------------------------------------------------------------------------
var ABS_DB = -10, DIFF_DB = 8, BG_RADIUS = 250, MIN_PIX = 2, MAX_PIX = 100;
var SHORE_BUFFER = 60, STATIC_FREQ = 0.30;
var staticOK = ee.Image('projects/' + PROJECT_ID + '/assets/SMI_S1_static_mask_v1')
  .unmask(0).lt(STATIC_FREQ);
var nearShore = ee.Image(0).paint(ee.FeatureCollection([ee.Feature(island.buffer(SHORE_BUFFER, 5))]), 1);
var sea = ee.Image(0).paint(vesselZones, 1).and(nearShore.not())
  .and(ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0).gt(50));
// The whole jetty (pier from the beach to the head, about 200 m) is excluded
// from the vessel count, because concrete structures are very bright in radar.
// JETTY_ROOT = landward end of the pier, measured on the map (1 Dec 2026).
var JETTY_ROOT = [92.32755, 20.63279];
var pier = ee.Geometry.LineString([JETTY_ROOT, JETTY]);
var jettyStructure = ee.Image(0).paint(ee.FeatureCollection([
  ee.Feature(pier.buffer(30)), ee.Feature(jetty.buffer(40))]), 1);

var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(aoi).filterDate(START, END)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .select('VV');

function objects(img) {
  // Every neighbourhood operation is forced onto the native 10 m grid, so the
  // detection is identical on the map (any zoom level) and in the export.
  var proj = {crs: img.select('VV').projection().crs(), scale: 10};
  var vv = img.select('VV');
  var bg = vv.focal_mean({radius: BG_RADIUS, kernelType: 'square', units: 'meters'})
    .reproject(proj);
  var b = vv.gt(ABS_DB).and(vv.subtract(bg).gt(DIFF_DB))
    .and(sea).and(staticOK).and(jettyStructure.not()).selfMask();
  var size = b.connectedPixelCount(MAX_PIX + 1, true).reproject(proj);
  return b.updateMask(size.gte(MIN_PIX).and(size.lte(MAX_PIX))).rename('b').reproject(proj);
}

function countImage(img) {
  var obj = objects(img);
  // every object gets its own label; open sea gets label -1, so the number of
  // distinct values minus one is the number of objects (0 when there are none)
  var labels = obj.connectedComponents(ee.Kernel.square(1), MAX_PIX + 1).select('labels')
    .unmask(-1).updateMask(sea.and(img.select('VV').mask())).rename('lab');
  var cov = img.select('VV').mask().unmask(0).gt(0).updateMask(sea).rename('cov');
  var px = obj.unmask(0).updateMask(sea).rename('px');
  var stats = labels.reduceRegions({collection: vesselZones,
      reducer: ee.Reducer.countDistinct().setOutputs(['n_distinct']), scale: 10, tileScale: 4});
  var covs = cov.addBands(px).reduceRegions({collection: vesselZones,
      reducer: ee.Reducer.mean().combine(ee.Reducer.sum(), '', true), scale: 10, tileScale: 4});
  var d = ee.Date(img.get('system:time_start'));
  return ee.FeatureCollection(stats.toList(100).zip(covs.toList(100)).map(function (p) {
    p = ee.List(p);
    var a = ee.Feature(p.get(0)), c = ee.Feature(p.get(1));
    var nd = ee.Number(ee.Algorithms.If(a.get('n_distinct'), a.get('n_distinct'), 0));
    return ee.Feature(null, {
      date: d.format('YYYY-MM-dd'), time_utc: d.format('HH:mm'),
      pass: img.get('orbitProperties_pass'), platform: img.get('platform_number'),
      rel_orbit: img.get('relativeOrbitNumber_start'),
      zone: a.get('zone'), type: a.get('type'), area_km2: a.get('area_km2'),
      n_vessels: nd.subtract(1).max(0),
      bright_px: c.get('px_sum'),
      coverage: c.get('cov_mean')
    });
  }));
}
var vesselRows = s1.map(countImage).flatten();

// ---------------------------------------------------------------------------
// 3. Check mode: map and console
// ---------------------------------------------------------------------------
Map.setOptions('SATELLITE');
Map.centerObject(jetty.buffer(1200), null);   // zooms so that both jetty circles (300 m, 1 km) are fully visible
Map.addLayer(ee.Image().byte().paint(ee.FeatureCollection([
  ee.Feature(jetty.buffer(300, 5)), ee.Feature(jetty.buffer(1000, 5))]), 1, 2),
  {palette: ['ffff00']}, 'Jetty circles 300 m and 1 km (yellow)');
Map.addLayer(ee.Image().byte().paint(jettyZones, 1, 2), {palette: ['00ffff']}, 'Jetty zones (cyan)');
Map.addLayer(jetty, {color: 'red'}, 'Jetty head (red point)');
Map.addLayer(jettyStructure.selfMask(), {palette: ['ff8800'], opacity: 0.5},
             'Jetty area excluded from vessel count (orange)');

if (MODE === 'check') {
  var ex = ee.Image(s1.filterDate('2024-01-01', '2024-03-01')
    .filter(ee.Filter.contains({leftField: '.geo', rightValue: island.buffer(1500, 10)})).first());
  print('Example radar image:', ee.Date(ex.get('system:time_start')).format('YYYY-MM-dd HH:mm'),
        ex.get('orbitProperties_pass'));
  Map.addLayer(ex.select('VV').clip(aoi), {min: -25, max: 0}, 'Radar image VV (dB)', false);
  Map.addLayer(objects(ex).clip(aoi), {palette: ['ff0000']}, 'Detected bright objects (red)');
  // How often is each pixel near the jetty detected as an "object" (all 2023 images)?
  // A boat is there only sometimes (low value); a fixed structure almost always (high value).
  var near = jetty.buffer(1200);
  var s1y = s1.filterDate('2023-01-01', '2024-01-01').filterBounds(near);
  var freq = s1y.map(function (i) { return objects(i).unmask(0).clip(near); }).mean().rename('freq');
  Map.addLayer(freq.selfMask(), {min: 0, max: 0.5, palette: ['0000ff', '00ffff', 'ffff00', 'ff0000']},
               'How often detected in 2023 (blue = rarely, red = >50%)', false);
  print('Number of 2023 radar images used for the frequency layer:', s1y.size());
  print('Vessel counts in the example image (n_vessels per zone):', countImage(ex));
  print('Areas of the new zones (km²):', jettyZones.aggregate_array('zone'), jettyZones.aggregate_array('area_km2'));
  print('Sentinel-1 images per year:', s1.map(function (i) {
    return i.set('yr', ee.Date(i.get('system:time_start')).get('year')); }).aggregate_histogram('yr'));
}

// ---------------------------------------------------------------------------
// 4. Run mode: exports
// ---------------------------------------------------------------------------
if (MODE === 'run') {
  Export.table.toDrive({
    collection: turbRows, description: 'SMI_jetty_turbidity_v1', folder: 'SMI_project',
    fileFormat: 'CSV',
    selectors: ['date', 'time_utc', 'spacecraft', 'sun_zenith', 'n_tiles', 'zone', 'type', 'area_km2',
                'valid_mean', 'valid_count', 'turbidity_median', 'turbidity_mean', 'turbidity_p25',
                'turbidity_p75', 'turbidity_count', 'rho_red_median']
  });
  Export.table.toDrive({
    collection: vesselRows, description: 'SMI_vessel_counts_v2', folder: 'SMI_project',
    fileFormat: 'CSV',
    selectors: ['date', 'time_utc', 'pass', 'platform', 'rel_orbit', 'zone', 'type', 'area_km2',
                'n_vessels', 'bright_px', 'coverage']
  });
  print('Two exports are ready in the Tasks tab: SMI_jetty_turbidity_v1 and SMI_vessel_counts_v2');
}
