#!/bin/bash
#$ -N acrr_static
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=03:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -o /dev/null
#$ -j y
#
# Network epochs, radar footprints, static quality maps and calibration steps
# (static/steps.csv, steps.png) from all monthly scans.
#   qsub jobs/static.sh
# Output: $OUT/static/  (monthly_summary.csv/.png, epochs.csv, epoch_NN_*.nc)

REPO=${REPO:-$HOME/projects/radar_acrr-norway_postproc}
OUT=${OUT:-/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc}

mkdir -p "$OUT/logs/static"
exec >> "$OUT/logs/static/static_$(date -u +%Y%m%dT%H%M).log" 2>&1

source ~/etc/profile_rhel8_python.sh
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-}"
python3 -m acrr_norway static --out "$OUT" && python3 -m acrr_norway steps --out "$OUT"
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
