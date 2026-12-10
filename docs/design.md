# Design notes

## 1. Input

* Daily files `YYYY/MM/norway.mos.sri-acrr-1h.<processing>.utm33-1000.YYYYMMDD.nc`
  under `/lustre/storeB/project/remotesensing/radar/acrr-norway/`.
* `lwe_precipitation_rate(time, Yc, Xc)`, float32, 1869 x 1554 at 1 km (UTM33).
  One value = accumulation over one hour, so mm/h = mm.
* `time_bnds` gives the accumulation interval. **Hours are selected with
  `time_bnds`, never with `time` alone** (a window usually spans two files).
  Expected convention: `[t - 1h, t]` (checked by `tools/sanity_check.py`).
* `_FillValue` = no coverage, which is not the same as 0 mm. This difference
  is kept at every step.
* `mosaic_info:nodes` / `missing_nodes`: the radars in the composite. No
  external history of radar changes is available, so it is reconstructed
  from these attributes and from the data (section 4).

## 1b. Archive facts (sanity check, Dec 2026)

* 6096 daily files 2010-01-01 .. 2026-12-04, identical grid in all files,
  `time_bnds` = `[t - 1h, t]` everywhere; about 1% of hours missing, gaps of up to 2 days,
  files with fewer than 24 steps are common.
* Other products in the same folders (`nohur0.mos...`, `nohur6.mos...` on 2017-08-15):
  only the exact `norway.mos...` product name is read.
* Two value formats, detected **per file** (they alternate between 2017-07-25 and 2017-08-21):
  * old (2010-01-01 .. 2017-07-24): units `mm`, continuous values (1e-4 mm), no
    `mosaic_info`; 9-13 % of covered pixels have 0 < value < 0.1;
  * new (from 2017-07-25): units `mm/h`, 8-bit log levels `0.1 * 1.02467**k`,
    k = 0..253 (0.1 .. 47.62 mm/h), 0 = no echo, `mosaic_info` with radar list.
  * Old values are mapped on the new levels by default (`harmonize`), so the detection
    floor (0.1), the resolution (2.5 %) and the ceiling (47.62) are the same everywhere.
* 47.62 mm/h is a saturation value; isolated pixels at the top levels are typical
  bad data (e.g. 46.5 and 47.6 mm/h on 2026-12-03 while everything else is < 12).
* 2023-09-21..29: empty `time:units` (epoch seconds assumed and checked); 2023-09-20 missing.
* Radar network (node lists are per **day**, not per hour):
  2017-07-25 9-10 radars; 2017-09-20 Andøya (`noand`) added; `norsg` listed as missing
  from mid-2023 and operational from about 2025-08-23. Single radars are missing on
  1-60 days per year. Coverage before 2017 grows (no-coverage share 70 % in 2010,
  60 % in 2014, 57 % in 2026) and can only be derived from the data.
* **The coverage mask does not shrink when a radar is missing** (58.31 % fill on
  2022-01-14/15/16 with Andøya and Hægebostad missing): areas covered only by the
  missing radar report 0 mm. Outage detection (radar footprints learned from days
  with/without each radar, then hourly checks) is therefore a core part of the QC.

## 2. Window convention

* User gives `date1`, `date2` (`%Y-%m-%dT%H`, UTC). An hour belongs to the window
  if its interval `[tb0, tb1]` lies inside `[date1, date2]`.
  A 24 h window has 24 hourly steps.
* Default window 06-06 UTC (the gauge "precipitation day" in Norway); the label is
  the end time.
* Windows are not silently rescaled for missing hours: `n_valid_hours` is always
  written, and amount statistics are set to missing below a minimum.

## 3. Quality control (radar-only)

Output is **flags + quality fractions**, not only a binary mask, so strictness can be
chosen at training time and quality layers can also be used as predictors.

1. **Static masks per epoch** (from the archive climatology):
   * clutter / anaprop: wet frequency much higher than neighbourhood (ratio to
     spatial median filter);
   * blockage / shadowing: wet frequency or mean much lower than neighbourhood
     (radial sectors);
   * coverage: low availability, far from all radars (overshooting).
2. **Frame (hour) checks**: missing nodes, implausible jumps of wet-area fraction or
   domain mean compared with neighbouring hours, rings, radial spokes (RLAN),
   mosaic seams. A rejected hour is set to missing, not 0.
3. **Temporal / spatial consistency** (uses neighbouring hours, so each window is
   read with a buffer of a few hours on both sides):
   * isolated objects in time and space (speckle, single-hour echoes);
   * stationary echoes that persist without advection (sea clutter, anaprop);
   * optional: advection consistency (optical flow).

## 4. Non-stationarity (calibration drift, network changes)

* A calibration offset of D dB multiplies Z by a fixed factor. Through Z = aR^b this is
  about a multiplicative factor on R, per radar. So:
  * invariant: ranks/percentiles, ratios (max-hour / total, top-3-hours share),
    timing (hour of max, temporal centroid), normalised spatial patterns;
  * fairly robust: wet-hour counts at thresholds well above the noise floor
    (several thresholds: e.g. 0.2, 0.5, 1, 2 mm/h);
  * least robust: raw totals and intensities (kept anyway, together with their
    normalised versions).
* **Per-pixel quantile normalisation**: daily totals as percentiles (or standard
  normal scores, SPI-like) relative to a per-pixel reference distribution from a
  moving seasonal window (e.g. ±45 days) within the same epoch. Wet-day probability
  and wet-day amounts are handled separately (zero inflation).
* **Epochs**: from the inventory node history plus change points in monthly per-pixel
  series (wet frequency, mean intensity).
* Reference distributions are stored as **per-pixel histograms with fixed log-spaced
  bins** (monthly, int32). These can be summed across months and array tasks and fit
  in a few hundred MB. Percentiles are interpolated from the histograms. Keeping
  2.9 M pixels x 365 days of raw values in memory would not fit in 2 GB.

## 5. Statistics per window (first set)

| group | variables |
|---|---|
| availability / QC | `n_valid_hours`, `qc_fraction`, `flags` |
| amounts | `total`, `max_1h`, `total_pct` (percentile), `total_z` |
| occurrence | `n_wet_ge_{0.2,0.5,1,2}` |
| temporal structure | `n_spells`, `longest_spell`, `hour_of_max`, `time_centroid`, `conc_max_over_total` |
| spatial context | neighbourhood wet fraction / mean (radii e.g. 5, 10, 25 km) |

Statistics are registered in a small registry, so new ones are easy to add.

## 6. Outputs and target grids

* All output under `/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc/`
  (`sanity/`, later `daily/`, `climatology/`, `masks/`, `zarr/`, `logs/`).
* Core: native 1 km UTM33 grid, one CF-netCDF per window in `YYYY/MM/` folders
  (< ~150 files per folder), written to `*.tmp` and then renamed. Conversion to
  zarr is a separate step.
* Aggregation step (separate): to 2.5 km / other grids (area-weighted means and
  fractions; needs pyproj if the target grid uses another projection) and to
  station points (neighbourhood statistics within several radii, robust to
  small position errors).

## 7. Running on PPI

* numpy + netCDF4 at the core (available in the PPI python module); other
  dependencies optional, checked with `tools/sanity_check.py env`.
* SGE array jobs, one task = one month, at most ~2 GB memory: read hour by hour
  and update running accumulators. One hour of the full grid is ~11.6 MB, so even
  48 h plus a buffer is < 1 GB.
* Restartable: skip existing outputs; missing inputs are logged, not fatal.
* Logs in `$OUT/logs/YYYY/`, SGE `-o /dev/null`.

## 8. Planned layout

```
src/acrr_norway/
  io.py          file discovery, hour selection by time_bnds, missing hours/nodes
  qc/static.py   epoch masks
  qc/frame.py    hour-level checks
  qc/temporal.py neighbouring-hour checks
  climatology.py per-pixel histograms, epochs
  normalize.py   percentile / z transforms
  stats.py       window statistics registry
  aggregate.py   to target grids and stations
  cli.py         scan | build-masks | build-clim | compute | aggregate
jobs/            SGE scripts
tools/           standalone checks
```

## 9. Roadmap

1. Archive sanity check. (done)
2. Reader (strict product, per-file format detection, harmonisation, window selection
   across files) and monthly per-pixel scan (`python -m acrr_norway scan`). (done)
3. From the scans (`python -m acrr_norway static`). (first version 0003; revised 0004)
   * 0003 lesson: monthly coverage fluctuates with outages (0.3-1.25 M px), so
     "coverage epochs" from monthly masks gave 152 epochs. Missing radars give
     *either* no-data *or* 0 mm, depending on the case.
   * Network epochs: pixels that start/stop *stable* coverage (seen >= 25 % of hours in
     >= 3 of 4 consecutive months); a boundary where >= 5000 px change, plus 2017-08
     (format change).
   * Radar sites (radars.py, 12 radars incl. norsg) -> nearest radar, range, azimuth.
     ratio_az = wet frequency / median over +-22 deg azimuth and +-2 km range of the
     nearest radar: spokes (> 1.5), blocked sectors (< 0.6), noisy sectors
     (std of log ratio_az > 0.4); ratio_local (21 km) for compact clutter (> 2.5);
     saturation rate for hot pixels. Bit flags in `qc_static`; continuous fields kept
     as quality predictors.
   * Footprints with `node_absent_valid` (new scan variable): 1 = area becomes
     no-data, 2 = area becomes 0 mm (false dry) when the radar is absent.
4. Daily window statistics with QC (`python -m acrr_norway daily`, 0005):
   * frame QC (qc.py): saturation test (>= 200 px at 47.62 AND >= 2 % of wet px;
     catches the ~61 corrupted hours of Feb-Jun 2013 and a few later ones) also applied
     in the scan (rejected frames are not accumulated); jump test (domain mean or wet
     fraction > 4x the median of +-3 h);
   * static QC: qc_static bits clutter|hot|noisy -> missing (spoke/blockage kept as
     quality layers, ratio_az written);
   * outage QC: radar absent from the day's list -> its false-zero footprint missing
     (new format only; no radar lists before 2017-07);
   * pixel QC: isolated saturated pixel -> missing; speckle (< 3 wet px in a 5x5 km box
     over t-1, t, t+1) -> 0;
   * statistics: n_valid, total, max_1h, n_wet_{0.2,0.5,1,2,5}, hour_of_max,
     time_centroid, conc_max, conc_top3, n_spells, longest_spell, total_nbh5/25,
     wetfrac_nbh25, QC counters; amounts missing below 20/24 valid hours;
   * output daily/YYYY/MM/acrr_24h_YYYYMMDDHH.nc (window end), ~4 s and ~1.1 GB per window.
   * 0006 (first daily run, Feb 2023): daily maxima of 150-460 mm at three fixed small
     clusters (58.65N 6.88E, 61.67-61.80N 5.10-5.17E, 60.35N 11.48-11.52E; positions
     match wind farms built during the 2017-2025 epoch), flagged only as "spoke"
     (ratio_az 2.0-2.5). Fixes: static bit 32 "strong" (ratio_az > 2.0) masked in
     the daily QC; persistent-echo test per window (>= 8 h >= 1 mm/h, total >= 3x the
     11 km median + 20 mm, cluster <= 30 px, cluster max >= 2x the max of the ring of
     pixels around it) -> missing for the window, layer `persistent_echo`.
   * Static: no epoch boundaries from coverage stops in the last 6 months (a long outage
     looks like a stop); known events are forced boundaries instead: 2017-08 (format)
     and 2026-07 (Stad sector 218-271 deg blanked since 2026-06-27, construction).
     Footprints need >= 168 h absent AND present, and only for radars active in the
     epoch (0016: Rassegalvarri, listed absent but not yet contributing in 2017-2025,
     had a spurious 19k-pixel false-zero footprint masked on almost every day).
   * 0007: persistent-echo removals checked on 2014-07-24, 2018-07-01, 2017-02-15,
     2018-10-18: all clutter (anaprop sea/ground echoes under inversions), but large
     anaprop areas remain. Diagnostic indices per hour (qc.clutter_indices): texture
     (local std of log values, rain smooth / clutter speckled) and stationarity
     (correlation of the small-scale structure with the previous hour, rain moves /
     clutter stands still); window layers texture_mean, stationarity_mean,
     anaprop_hours (NOT masked yet; thresholds to be checked with
     tools/animate_hours.py GIFs). Files CF-1.8 with 2-D latitude/longitude
     (anemoi-datasets netcdf source), values rounded (DIGITS) before compression.
   * Target grid = this 1 km UTM33 grid; zarr conversion and lat/lon handling in
     anemoi-datasets, so no regridding/aggregation step in this repo.
   * 0008: thresholds confirmed by eye (GIFs of 2014-07-23, 2017-02-14, 2018-06-30,
     2018-10-17: red outlines match clutter; 2023-08-07 widespread rain: S alone > 0.5 in
     patches but T ~0 -> nothing flagged). Anaprop masking switched on: wet pixel-hours
     with S >= 0.5 and T >= 0.25 (or T >= 0.45 without previous hour) -> missing
     (ANAPROP_ACTION; "zero" or "none" possible). anaprop_hours = hours removed.
5. Percentile normalisation (0009, `norm-hist` + `norm`): yearly histograms of the
   window totals per 5x5 km block and dekad (dry < 0.2 mm + 40 log classes to 500 mm);
   reference per block = same season (+-4 dekads) in +-3 years, same network epoch,
   test/validation years excluded (`--exclude-years`, none by default; re-running
   step 2 only takes minutes). Outputs total_pct, total_z (SPI-like), p_wet_ref,
   n_ref in norm/YYYY/MM/acrr_24h_norm_*.nc (CF, lat/lon; to be joined with the daily
   files in anemoi). A window belongs to the day it starts (06-06 -> first day).
   Anaprop check of the full re-run (0008): 0.02-0.08 % of pixel-hours removed per year.
   * 0010: drift check of 0009 (12-month means by latitude band): raw share of
     total >= 10 mm differs up to 2x between periods (north 0.005 in 2014-15 vs
     0.010-0.012 in 2022-24), normalised share of pct >= 0.9 stays 0.07-0.12 around
     the expected 0.1. Problem found: network boundaries cut the reference for the
     whole country, so the short epochs (2010-01..09, 2026-07..) got poor references
     (late 2026: 0.055-0.07). Fix: *local* epochs - a boundary only cuts the reference
     in 5 km blocks whose coverage fraction changes by > 0.2 or whose nearest radar
     changes (format change 2017-08 therefore cuts nowhere). Normalised variables now
     total, max_1h (dry < 0.1 mm/h, 30 log classes to 47.62) and n_wet_1 (one class
     per hour count; pct = middle of the class); outputs <var>_pct, <var>_z.
     tools/drift_check.py: NaN-aware drift plot for the three variables.
     Known limit: blocks whose data source changes without a coverage or nearest-radar
     change (e.g. Stad sector now seen by Bømlo at far range) are not cut.
   * 0011/0012: drift check on the mean percentile (0.5 by construction): all three
     variables 0.45-0.55 for 2010-2026, while raw max_1h shares jump 2-4x in steps
     lasting 1-2 years (south 2014, 2019-20; north 2025-26). Residual bumps coincide
     with these steps. 0012 detects steps per radar (steps.py): monthly wet / heavy /
     intensity statistics of the radar's zone (nearest radar, 20-150 km, static QC
     flags excluded) relative to its 3 nearest active radars (removes the weather),
     calendar-month climatology removed, circular binary segmentation (steps or
     episodes >= 30 %, segments >= 6 months, t >= 6 robust s.e.); steps.csv/png.
     Detected steps cut the normalisation reference in the blocks where that radar is
     the nearest (norm.local_ids: monthly local segment ids = epochs + steps).
     Trade-off: inside a short segment the reference has fewer years, so part of the
     real interannual signal of that segment is normalised away; detection is
     therefore conservative and listed for checking.
   * 0013: first run gave 59 steps, many spurious: zones of radars not yet active
     (norsg before 2025-08 = far range of Hasvik/Andøya/Berlevåg: x20 "steps" in 2012),
     steps at network boundaries (neighbour set changes), and the noisy "heavy" statistic
     in dry winter months (Hurum spring-up / autumn-down pairs). Fixes: zones from the
     active radars of each epoch only; climatology per epoch and detection inside each
     epoch; anomalies scaled by the calendar-month noise; a step is kept only if two
     statistics agree within 2 months or one statistic has t >= 10 and >= x1.5
     (steps.csv lists all candidates with kept = 0/1). Plausible steps in the first run:
     Hasvik 2020-11 (wet x1.6, heavy x5), Røst 2025-02..10 episode (intensity x1.7: the
     "north 2025" drift bump), Andøya 2020-05..2023-05 episode, Stad 2016-10 and 2025-06,
     Hægebostad 2013-04.
6. (dropped: aggregation and zarr are done in anemoi-datasets.)
