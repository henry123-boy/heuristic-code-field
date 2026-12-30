#!/bin/bash
# Separate 10 kB experiment. Spread the same 42 X samples across the entire axis.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
cd "$1"
test ! -d data/val
test ! -d data/test
test ! -e plan.lock.json
test -s fit/surface.npz
cp "$D"/*.py "$D"/*.cu ./
cp search/dataset.py .
mkdir -p templates
cp "$D"/templates/10.py templates/
python - <<'PY'
from pathlib import Path
def change(path, pairs):
    p=Path(path)
    s=p.read_text()
    for a,b in pairs:
        assert s.count(a)==1
        s=s.replace(a,b)
    p.write_text(s)
change('traincp.py', [('self.shape=[lens[0]*2,*lens[1:]]','self.shape=list(lens)'),
                      ('c=pts[:,i] if i else pts[:,i].abs()','c=pts[:,i]'),
                      ('xs[0]=t.cat([xs[0].flip(0)*self.sign,xs[0]])','')])
change('templates/10.py',[('a=X[::-1]*([1]*112+[-1]*16)\n',''),
                          ('(n.r_[a,X],Y,Z)','(X,Y,Z)'),('[166,302,210]','[82,302,210]')])
PY
python -Bu hulldiag.py
if [ ! -s fit/init10.npz ];then python -Bu traincp.py 10;fi
if [ ! -s fit/geom10_s.npz ];then python -Bu rayfit.py 10;fi
if [ ! -s models/seed10/world.py ];then python -Bu rate.py 10;fi
mkdir -p models/Free10
cp models/seed10/world.py models/Free10/world.py
echo '{"Free10":{"family":"free","cap_B":10000}}' > entrants.json
python -Bu run.py freeze entrants.json --strict
python -Bu run.py verify
echo CP_FROZEN
