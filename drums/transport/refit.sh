#!/usr/bin/env bash
# Run this script with the Drums directory and a new output directory.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
kit=$(cd "$d/../../skills/heuristic-field-search" && pwd)
src=$(cd "$1" && pwd)
work=$(python -c 'from pathlib import Path; import sys;print(Path(sys.argv[1]).resolve())' "$2")
test ! -e "$work"
mkdir -p "$work"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia=$(python -c 'import torch;from pathlib import Path;print(Path(torch.__file__).resolve().parents[1]/"nvidia")')
if [ -d "$nvidia/cuda_runtime/include" ]; then
 export CUDA_PATH=${CUDA_PATH:-"$nvidia/cuda_runtime"}
 for lib in "$nvidia"/*/lib;do export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}";done
fi
cd "$work"
python -Bu "$kit/scripts/search.py" study --scene drums --history replay --caps 30000 --data "$src" --hours 3 --until prepare
cp -R "$d/code" tools
cp "$d/../followup/fit/cp/"*.{py,cu} study/
cp -R "$d/../followup/fit/cp/templates" study/
cp study/search/dataset.py study/
cd study
python -Bu hulldiag.py
mkdir -p models/CP30 ../axis/fit
cp "$d/models/CP30/world.py" base.py
cp base.py models/CP30/world.py
cp *.py *.cu experiment.json ../axis/
cp -R templates ../axis/
cp fit/{hull,surface}.npz ../axis/fit/
ln -s ../study/data ../axis/data
bash ../tools/axes/fit.sh ../axis
cp -R ../axis/models/AX models/
python -Bu ../tools/ang.py base.py models/ANG/world.py --steps 3000
python -Bu ../tools/ang.py base.py models/CONT/world.py --steps 3000 --control
python -Bu ../tools/fano.py base.py models/FANO/world.py --steps 4500
for model in CP30 ANG CONT FANO AX;do
 python -Bu evaluate.py "$model" train --ids 0,13,26,39,52,65,78,91,5,18,31,44,57,70,83,96
done
python -Bu ../tools/optics/scatter.py CP30 DIFF
cp optical_train.json DIFFtrain.json
python -Bu ../tools/optics/flux.py ANG BAND
python -Bu ../tools/optics/scatter.py AX AD
cp optical_train.json ADtrain.json
python -Bu ../tools/learn.py AX
cp "$d/locks/entrants.json" .
python - <<'PY'
from pathlib import Path
p=Path('evaluate.py')
lines=p.read_text().splitlines(True)
assert sum(s.startswith('    keep = set(ids) if') for s in lines) == 1
p.write_text(''.join('    keep = set(ids)\n' if s.startswith('    keep = set(ids) if') else s for s in lines))
PY
python -Bu run.py freeze entrants.json --strict
python -Bu ../tools/lock.py
for phase in val test;do
 python -Bu "$kit/scripts/stage.py" . "$src" "$phase"
 python -Bu -c "import finalize,run;finalize.evaluate_all(run.frozen(),'$phase',1)"
 if [[ $phase = val ]];then python -Bu run.py lock;else python -Bu run.py report --test;fi
 for name in AX CP30;do
   count=$(find "results/$name/$phase/preview" -name '*.png' | wc -l)
   expected=100
   if [[ $phase = test ]];then expected=200;fi
   test "$count" -eq "$expected"
 done
 for k in CP30 AX axes legacy angular finish;do python -Bu ../tools/measure.py "$phase" "$k";done
 if [[ $phase = val ]];then python -Bu ../tools/gradcheck.py;fi
done
