#!/bin/bash
#$ -N acrr_scan
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=03:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-204
#$ -tc 25
#$ -o /dev/null
#$ -j y
#
# Monthly per-pixel scan, one array task per month: task 1 = 2010-01 ... 204 = 2026-12.
#   test one month : qsub -t 145 jobs/scan_month.sh      (2022-01)
#   all months     : qsub jobs/scan_month.sh
# Existing outputs are skipped; EXTRA="--overwrite" qsub -v EXTRA ... to redo.
# Task number of a month: (YYYY-2010)*12 + MM

REPO=${REPO:-$HOME/projects/radar_acrr-norway_postproc}
OUT=${OUT:-/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc}
ROOT=${ROOT:-/lustre/storeB/project/remotesensing/radar/acrr-norway}

TASK=${SGE_TASK_ID:-1}
YEAR=$((2010 + (TASK - 1) / 12))
MONTH=$(printf %02d $(((TASK - 1) % 12 + 1)))

mkdir -p "$OUT/logs/scan/$YEAR"
exec >> "$OUT/logs/scan/$YEAR/scan_${YEAR}${MONTH}.log" 2>&1

source ~/etc/profile_rhel8_python.sh
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-} task=$TASK month=$YEAR-$MONTH"

python3 -m acrr_norway --root "$ROOT" scan --month "$YEAR-$MONTH" --out "$OUT" ${EXTRA:-}
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
