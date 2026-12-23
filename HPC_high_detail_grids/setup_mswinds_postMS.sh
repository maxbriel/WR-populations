#!/bin/bash
# Set up the Case B runs with the altered main-sequence winds also after core-H burning.
#
# Copies each runs/<Z>_caseB/<wind> run (inputs and src only) to <wind>_postMS and changes one line in
# eval_highT_Dutch: the altered rate replaces Vink+01 whenever surface X_H >= 0.4, instead of only
# while center_h1 > 1e-6. Unchanged: Nugis & Lamers for X_H < 0.4, the LBV wind, de Jager for cool stars.
# Does not compile or submit: run_mesa.sh does, with RUNLIST=RUNS_mswinds_postMS.txt. Existing folders are never overwritten.
#
# Usage: setup_mswinds_postMS.sh [runs folder]
set -euo pipefail
runs=${1:-$HOME/scratch/WR_populations/runs}
old='      else if (center_h1 > 1d-6) then ! core-H burning'
new='      else if (.true.) then ! altered wind during and after core-H burning'
list=$runs/RUNS_mswinds_postMS.txt
[ -e "$list" ] && { echo "$list exists, stopping"; exit 1; }

for z in Zsun 045Zsun 01Zsun; do
  for wind in MSBjorklund23 MSKrticka25 MSVS21 MSVink0.33; do
    src=$runs/${z}_caseB/$wind; dst=${src}_postMS
    [ -d "$src" ] || { echo "missing $src"; exit 1; }
    [ -e "$dst" ] && { echo "$dst exists, stopping"; exit 1; }
    rsync -a --exclude 'LOGS*' --exclude 'photos*' --exclude 'binary_history.data' --exclude 'out.txt' \
      --exclude '*.mod' --exclude 'compile.log' --exclude '*.o' --exclude '/binary' --exclude '.mesa_temp_cache' "$src/" "$dst/"
    f=$dst/src/run_star_extras.f
    [ "$(grep -cFx "$old" "$f")" = 1 ] || { echo "expected line not found once in $f"; exit 1; }
    sed "s/^$old\$/$new/" "$src/src/run_star_extras.f" > "$f"
    [ "$(diff "$src/src/run_star_extras.f" "$f" | grep -c '^>')" = 1 ] || { echo "patch failed: $f"; exit 1; }
    echo "${z}_caseB/${wind}_postMS" | tee -a "$list"
  done
done
