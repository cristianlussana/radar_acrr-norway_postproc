#!/bin/bash
#$ -N acrr_inv
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=03:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-17
#$ -tc 25
#$ -o /dev/null
#$ -j y
#
# Inventory of the radar ACRR archive, one array task per year
# (task 1 = 2010 ... task 17 = 2026).
#   all years : qsub jobs/sanity_inventory.sh
#   one year  : qsub -t 17 jobs/sanity_inventory.sh
# Afterwards, on the login node:
#   python3 tools/sanity_check.py summary --out $OUT

REPO=${REPO:-$HOME/projects/radar_acrr-norway_postproc}
OUT=${OUT:-/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc/sanity}
ROOT=${ROOT:-/lustre/storeB/project/remotesensing/radar/acrr-norway}
YEAR0=2010

TASK=${SGE_TASK_ID:-1}
YEAR=$((YEAR0 + TASK - 1))

mkdir -p "$OUT/logs"
exec >> "$OUT/logs/inventory_${YEAR}.log" 2>&1

source ~/etc/profile_rhel8_python.sh
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-} task=$TASK year=$YEAR"

python3 "$REPO/tools/sanity_check.py" inventory --root "$ROOT" --years "$YEAR" "$YEAR" --out "$OUT"
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
