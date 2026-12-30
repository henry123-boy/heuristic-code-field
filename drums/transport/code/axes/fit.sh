#!/usr/bin/env bash
# Called as bash /path/to/axes/fit.sh /path/to/an/independent/study
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
cd "${1:?supply path to independent CP study}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
python -Bu "$D/configure.py"

# Keep CUDA graph captures, full-resolution surface extraction and readout in
# separate interpreters. Resume the last missing stage on process failure.
if [[ ! -s fit/init30.npz ]]; then python -Bu traincp.py 30; fi
if [[ ! -s fit/geom30_s.npz || ! -s fit/geom30.npz ]]; then python -Bu rayfit.py 30; fi
if [[ ! -s fit/fix30.npz || ! -s fit/fix30_s.npz ]]; then
  python -Bu - <<'PY'
from rate import CP, compact
from rayfit import train
m = CP(30, 'fit/geom30.npz')
compact(m, 'geom30', 29974)
m.save('cut30')
del m
train(30, 'cut30', 'fix30', 5100, 0., .003, 714, mode='refine', held=True)
PY
fi
if [[ ! -s models/AX/world.py ]]; then
  python -Bu - <<'PY'
from rate import finalize_model
finalize_model(30, 'fix30', 'AX', heads=5000, seed=715)
PY
fi

python -Bu - <<'PY'
from pathlib import Path
import hashlib
import numpy as np
p = Path('models/AX/world.py')
b = p.read_bytes()
assert 0 < len(b) <= 30000, len(b)
ns = {}
exec(compile(b, str(p), 'exec'), ns)
assert tuple(ns['N']) == (590,450,386)
assert [ns[k].shape for k in 'xyz'] == [(591,160),(451,160),(387,160)]
v = np.random.default_rng(700).random((48,3))*ns['N']
s, c, h = ns['values'](v)
rgb = ns['color'](c,h,[1.,0.,0.])
q = np.stack([ns['P'](*xyz,0.,np.pi/2) for xyz in ns['pos'](v)])
assert np.isfinite(q).all()
np.testing.assert_allclose(q, np.c_[s,rgb], rtol=2e-6, atol=2e-6)
print('AX_READY', p, len(b), hashlib.sha256(b).hexdigest(), 'spacing', 2*ns['L']/ns['N'])
PY
