#!/bin/bash
#$ -N acrr_daily
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=04:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-204
#$ -tc 25
#$ -o /dev/null
#$ -j y
#
# Daily (06-06 UTC) window statistics with QC, one array task per month of window ends:
#   test one month : qsub -t 145 jobs/daily_month.sh      (2022-01)
#   all months     : qsub jobs/daily_month.sh
# Existing outputs are skipped; EXTRA="--overwrite" qsub -v EXTRA ... to redo.
# Task number of a month: (YYYY-2010)*12 + MM

REPO=${REPO:-$HOME/projects/radar_acrr-norway_postproc}
OUT=${OUT:-/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc}
ROOT=${ROOT:-/lustre/storeB/project/remotesensing/radar/acrr-norway}

TASK=${SGE_TASK_ID:-1}
YEAR=$((2010 + (TASK - 1) / 12))
MONTH=$(printf %02d $(((TASK - 1) % 12 + 1)))

mkdir -p "$OUT/logs/daily/$YEAR"
exec >> "$OUT/logs/daily/$YEAR/daily_${YEAR}${MONTH}.log" 2>&1

source ~/etc/profile_rhel8_python.sh
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-} task=$TASK month=$YEAR-$MONTH"

python3 -m acrr_norway --root "$ROOT" daily --month "$YEAR-$MONTH" --out "$OUT" ${EXTRA:-}
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
