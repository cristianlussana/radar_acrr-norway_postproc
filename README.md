# radar_acrr-norway_postproc

Post-processing of the MET Norway radar composite (hourly accumulations,
`lwe_precipitation_rate`, 1 km UTM33 grid, 2010 onwards) into quality-controlled,
calibration-robust window statistics (typically 24 h) used as **predictors**
for ML models of near-surface fields on 1 km, 2.5 km grids and station points.

Radar-only: no gauges, NWP or satellite data are used in the pipeline.

Status: archive sanity checks, reader, monthly scan, static maps, daily statistics with QC. See [docs/design.md](docs/design.md).

## Quick start on PPI

```bash
source ~/etc/profile_rhel8_python.sh
cd ~/projects/radar_acrr-norway_postproc
python3 tools/sanity_check.py env
python3 tools/sanity_check.py inspect /lustre/storeB/project/remotesensing/radar/acrr-norway/2026/12/norway.mos.sri-acrr-1h.noclass-clfilter-vpr-clcorr-block.utm33-1000.20261203.nc
qsub -t 17 jobs/sanity_inventory.sh        # one year (2026) as a test
qsub jobs/sanity_inventory.sh              # all years 2010-2026
python3 tools/sanity_check.py summary --out /lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc/sanity
```

## Reader and monthly scan

```bash
export PYTHONPATH=~/projects/radar_acrr-norway_postproc/src
python3 -m acrr_norway hours --start 2026-12-03T06 --end 2026-12-04T06   # check a window
qsub -t 145 jobs/scan_month.sh        # one month (task = (YYYY-2010)*12 + MM, 145 = 2022-01)
qsub jobs/scan_month.sh               # 2010-01 .. 2026-12
qsub jobs/static.sh                   # epochs, footprints, static maps -> $OUT/static/
python3 -m acrr_norway daily --start 2026-12-03T06 --end 2026-12-04T06   # one window
qsub -t 203 jobs/daily_month.sh       # all 06-06 UTC windows ending in 2026-11
qsub jobs/daily_month.sh              # 2010-01 .. 2026-12 -> $OUT/daily/YYYY/MM/
python3 -m acrr_norway steps          # calibration steps per radar -> $OUT/static/steps.csv, .png (also in static.sh)
qsub jobs/norm_hist.sh                # percentile normalisation, step 1 (per year)
qsub jobs/norm_month.sh               # step 2 (per month) -> $OUT/norm/YYYY/MM/  (only after ALL step-1 jobs finished)
EXCLUDE=2020,2023 EXTRA="--overwrite" qsub -v EXCLUDE,EXTRA jobs/norm_month.sh   # with test years
```

Check the clutter diagnostic by eye (animated GIF of hourly fields + indices):

```bash
python3 tools/animate_hours.py --start 2018-06-30T06 --end 2018-07-01T06 \
    --lat 59.5 --lon 4.0 --size 250 --out ~/anaprop_20180701.gif
```

Drift check (raw vs normalised, 12-month means by latitude band):

```bash
python3 tools/drift_check.py --png ~/acrr_drift_check.png
```

Figures for the report (`tools/report_figures.py`; quick ones on the login node,
the ones that read the whole archive as a job, output in `$OUT/figures/`):

```bash
python3 tools/report_figures.py qmaps --epoch 5 --radar noand --png ~/fig_qmaps.png
python3 tools/report_figures.py window --end 2023-08-08T06 --png ~/fig_window.png
python3 tools/report_figures.py compare --end 2023-02-10T06 --lat 58.65 --lon 6.88 --png ~/fig_windfarm.png
CMD="qcstats --step 3" qsub -v CMD jobs/report_figures.sh
CMD="clim"             qsub -v CMD jobs/report_figures.sh
```

The daily files are CF-1.8 with 2-D latitude/longitude and can be read by the
anemoi-datasets `netcdf` source.

Tests (synthetic files): `PYTHONPATH=src:tests python3 -m pytest -q tests`
