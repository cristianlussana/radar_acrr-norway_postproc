#!/bin/bash
#$ -N acrr_nhist
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=02:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-17
#$ -tc 25
#$ -o /dev/null
#$ -j y
#
# Step 1 of the percentile normalisation: yearly block histograms, task 1 = 2010 ... 17 = 2026.
# Existing outputs are skipped; EXTRA="--overwrite" qsub -v EXTRA ... to redo.

REPO=${REPO:-$HOME/projects/radar_acrr-norway_postproc}
OUT=${OUT:-/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc}
ROOT=${ROOT:-/lustre/storeB/project/remotesensing/radar/acrr-norway}

TASK=${SGE_TASK_ID:-1}
YEAR=$((2009 + TASK))

mkdir -p "$OUT/logs/norm/$YEAR"
exec >> "$OUT/logs/norm/$YEAR/norm_hist_${YEAR}.log" 2>&1

source ~/etc/profile_rhel8_python.sh
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-} task=$TASK year=$YEAR"

python3 -m acrr_norway --root "$ROOT" norm-hist --year "$YEAR" --out "$OUT" ${EXTRA:-}
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
