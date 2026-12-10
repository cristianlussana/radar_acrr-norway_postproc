#!/bin/bash
#$ -N acrr_figs
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=04:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -o /dev/null
#$ -j y
#
# Report figures that read many files (tools/report_figures.py), e.g.
#   CMD="qcstats --step 3" qsub -v CMD jobs/report_figures.sh
#   CMD="clim"             qsub -v CMD jobs/report_figures.sh
# Figures go to $OUT/figures/ (PNG and CSV).

REPO=${REPO:-$HOME/projects/radar_acrr-norway_postproc}
OUT=${OUT:-/lustre/storeB/project/metkl/klinogrid/archive/radar_acrr-norway_postproc}
CMD=${CMD:-clim}
NAME=${CMD%% *}

mkdir -p "$OUT/logs/figures" "$OUT/figures"
exec >> "$OUT/logs/figures/${NAME}_$(date -u +%Y%m%dT%H%M).log" 2>&1

source ~/etc/profile_rhel8_python.sh
echo "=== $(date -u +%FT%TZ) host=$(hostname) job=${JOB_ID:-} cmd=$CMD"
python3 "$REPO/tools/report_figures.py" --out "$OUT" $CMD --png "$OUT/figures/fig_${NAME}.png"
rc=$?
echo "=== $(date -u +%FT%TZ) exit=$rc"
exit $rc
