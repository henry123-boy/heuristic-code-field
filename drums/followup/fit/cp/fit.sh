#!/bin/bash
set -euo pipefail
# Run with a training-only workspace prepared by search.py --until prepare.
D=$(cd "$(dirname "$0")" && pwd)
cd "$1"
test ! -e plan.lock.json
test ! -d data/val
test ! -d data/test
test -s fit/surface.npz
cp "$D"/*.py "$D"/*.cu ./
cp search/dataset.py .
mkdir -p templates
cp "$D"/templates/*.py templates/
python -Bu hulldiag.py
for k in 5 10 30;do
 if [ ! -s fit/init$k.npz ];then python -Bu traincp.py "$k";fi
 if [ ! -s fit/geom${k}_s.npz ];then python -Bu rayfit.py "$k";fi
 if [ ! -s models/seed$k/world.py ];then
   # A fresh worker can resume the vertex readout after a CUDA process crash.
   if ! python -Bu rate.py "$k";then
     test -s "fit/fix$k.npz"
     python -Bu -c "from rate import finalize_model;finalize_model($k,'fix$k','seed$k')"
   fi
 fi
 mkdir -p "models/CP$k"
 cp "models/seed$k/world.py" "models/CP$k/world.py"
done
echo '{"CP5":{"family":"cp","cap_B":5000},"CP10":{"family":"cp","cap_B":10000},"CP30":{"family":"cp","cap_B":30000}}' >entrants.json
python -Bu run.py freeze entrants.json --strict
python -Bu run.py verify
echo CP_FROZEN
