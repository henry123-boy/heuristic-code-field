#!/usr/bin/env bash
# Run from the repository root. Example
# bash drums/followup/refit.sh recovered runs/input-drums runs/new-cp
set -euo pipefail
kit=$(cd skills/heuristic-field-search && pwd)
here=$(cd "$(dirname "$0")" && pwd)
source_dir=$(cd "$2" && pwd)
work=$(python -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$3")
name=$1
case $name in
  recovered) caps=(1000); hash=0fa2eb97a8c39be95dab1fe7b7179e87aafcfd615f9749819a4754d05e729116 ;;
  slab) caps=(10000); hash=7cc58d952dcf5f6579b452394a0cb744739b00734a94ba1b7231b00ff6f688b3 ;;
  free) caps=(10000) ;;
  cp) caps=(5000 10000 30000) ;;
  *) echo 'Choose recovered, slab, free or cp' >&2; exit 1 ;;
esac
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia=$(python -c 'import torch;from pathlib import Path;print(Path(torch.__file__).resolve().parents[1]/"nvidia")')
if [ -d "$nvidia/cuda_runtime/include" ]; then
 export CUDA_PATH=${CUDA_PATH:-"$nvidia/cuda_runtime"}
 for d in "$nvidia"/*/lib;do export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}";done
fi
if [ ! -f "$work/plan.lock.json" ]; then
 python -Bu "$kit/scripts/search.py" "$work" --data "$source_dir" --scene drums \
   --history replay --caps "${caps[@]}" --until prepare
 case $name in
  free) bash "$here/fit/cp/free.sh" "$work" ;;
  cp) bash "$here/fit/cp/fit.sh" "$work" ;;
  *)
    cap=${caps[0]}
    python -Bu "$kit/scripts/admit.py" "$work" "$here/fit/$name.py" --name "$name" \
      --minimum "$cap" --variants 1 --sha256 "$hash" --description "Blind retry experiment $name"
    (
     cd "$work"
     echo "{\"$name\":{\"cap_B\":$cap,\"algorithm\":\"idea_$name\",\"variant\":0,\"family\":\"search\"}}" >pilot.json
     python -Bu search/trainer.py pilot.json
     echo "{\"$name\":{\"cap_B\":$cap,\"family\":\"search\"}}" >entrants.json
     python -Bu run.py freeze entrants.json --strict
    )
    ;;
 esac
fi
bash "$here/fit/eval.sh" "$kit" "$work" "$source_dir"
