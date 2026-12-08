#!/bin/bash
#$ -N acrr_norm
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=01:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-204
#$ -tc 25
#$ -o /dev/null
#$ -j y
#
# Step 2 of the percentile normalisation, one task per month (task = (YYYY-2010)*12 + MM).
# Test/validation years: EXCLUDE=2020,2023 qsub -v EXCLUDE jobs/norm_month.sh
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

mkdir -p "$OUT/logs/norm/$YEAR"
exec >> "$OUT/logs/norm/$YEAR/norm_${YEAR}${MONTH}.log" 2>&1

source ~/etc/profile_rhel8_python.sh
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-} task=$TASK month=$YEAR-$MONTH"

python3 -m acrr_norway --root "$ROOT" norm --month "$YEAR-$MONTH" --out "$OUT" ${EXCLUDE:+--exclude-years $EXCLUDE} ${EXTRA:-}
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
