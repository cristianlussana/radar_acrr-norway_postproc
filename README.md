# radar_acrr-norway_postproc

Post-processing of the MET Norway radar composite (hourly accumulations,
`lwe_precipitation_rate`, 1 km UTM33 grid, 2010 onwards) into quality-controlled,
calibration-robust window statistics (typically 24 h) used as **predictors**
for ML models of near-surface fields on 1 km, 2.5 km grids and station points.

Radar-only: no gauges, NWP or satellite data are used in the pipeline.

Status: design + archive sanity checks. See [docs/design.md](docs/design.md).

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
