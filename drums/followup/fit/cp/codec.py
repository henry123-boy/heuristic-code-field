"""Encoder for the three fixed Lego world.py languages.

Only scene integer streams, the world bounds and the two network scales vary.
No decoder, predictor, kernel, alphabet, layer width or grid search occurs here.
The training-side rate proxy omits final integer rounding and literal escaping.
"""
from functools import lru_cache
from math import lgamma, log, isfinite
from pathlib import Path

import numpy as np

# (rank, stored axis lengths, hidden width, axis max, tail min, tail max,
#  adaptive count increment, original network scales)
SPEC = {
    5:  (96,  (40, 144, 100), 16,  8, -51, 33, 5, (8, 1301)),
    10: (128, (42, 152, 106), 33, 10, -44, 41, 3, (106, 11225)),
    30: (160, (80, 288, 200), 83, 14, -40, 51, 5, (81, 22837)),
}


def bounds(k):
    """Inclusive limits for X/Y/Z, then H and all elements of w."""
    m, low, high = SPEC[k][3:6]
    return -m, m, low, high


def _checked(a, shape, low, high, label):
    a = np.asarray(a)
    if a.shape != shape:
        raise ValueError(f"{label} shape {a.shape}, expected {shape}")
    if a.dtype.kind not in "iuf" or not (a.min() >= low and a.max() <= high):
        raise ValueError(f"{label} outside [{low},{high}]")
    b = a.astype(np.int64, copy=False)
    if a.dtype.kind == "f" and not np.array_equal(a, b):
        raise ValueError(f"{label} not quantized")
    return b


def _groups(k, axes, H, w):
    rank, lengths, width, m, low, high, _, _ = SPEC[k]
    axes = tuple(axes)
    if len(axes) != 3:
        raise ValueError("expected X, Y, Z")
    a = np.concatenate([_checked(t, (n, rank), -m, m, label).T.ravel()
                        for t, n, label in zip(axes, lengths, "XYZ")])
    h = _checked(H, (rank, 7), low, high, "H")
    w = _checked(np.asarray(w).reshape(-1), (25 * (width + 1),), low, high, "w")
    tail = np.concatenate((h.ravel(), w))
    # Keep history *across* axes, factors and the X/Y/Z boundaries.
    u = np.r_[0, a[:-1]]
    key = np.abs(u)
    if k == 30:
        key += 16 * (u != np.r_[0, u[:-1]])
    symbols = m + a * (1 - 2 * (u < 0))
    i = np.arange(a.size, a.size + tail.size)
    if k == 5:
        tail_key = i % 7 // 3
    elif k == 10:
        tail_key = (i >= a.size + h.size).astype(np.int64)
    else:
        tail_key = np.where(i < a.size + h.size, i % 7 // 3, 3)
    # The templates use tuple contexts for the tail, separate from axis keys.
    return ((key, symbols, 2*m+1), (tail_key, tail-low, high-low+1))


def _digits(groups, step):
    """Exact inverse of the templates' count-domain rANS."""
    events = []
    for context, symbols, size in groups:
        tables = {}
        for key, j in zip(context.tolist(), symbols.tolist()):
            t = tables.get(key)
            if t is None:
                t = tables[key] = [1] * size
            events.append((sum(t), sum(t[:j]), t[j]))
            t[j] += step
    x = 0
    for total, start, freq in reversed(events):
        q, r = divmod(x, freq)
        x = q * total + start + r
    out = bytearray()
    while x:
        x, chunk = divmod(x, 95**4)
        for _ in range(4):
            chunk, digit = divmod(chunk, 95)
            out.append(32 + digit)
    return bytes(out[::-1]).lstrip(b' ').decode('ascii')


def _literal(s):
    """Render arbitrary printable ASCII digits without changing their values."""
    for q in ("'", '"'):
        if q*3 not in s and not s.endswith((q, chr(92))):
            return 'br' + q*3 + s + q*3
    for q in ("'", '"'):
        if q*3 not in s:
            return 'br' + q*3 + s + '!' + q*3 + '[:-1]'
    p = len(s) // 2
    return '(' + _literal(s[:p]) + '+' + _literal(s[p:]) + ')'


def _num(a):
    a = float(a)
    if not isfinite(a):
        raise ValueError("non-finite scalar")
    if a == 0:
        return "0"
    s = repr(a).removesuffix(".0")
    return s[1:] if s.startswith("0.") else "-" + s[2:] if s.startswith("-0.") else s


@lru_cache(maxsize=3)
def _template(k):
    src = (Path(__file__).with_name("templates") / f"{k}.py").read_bytes().decode("ascii")
    prefix = "for i in "
    i = src.index(prefix) + len(prefix)
    j = src.index(":x=x*95+i-32\n", i)
    return src[:i] + "@PAYLOAD@" + src[j:]


def _source(k, lo, hi, s1, s2):
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(hi > lo):
        raise ValueError("invalid world bounds")
    if not (float(s1) > 0 and float(s2) > 0):
        raise ValueError("expected positive MLP divisors")
    src = _template(k)
    i = src.index("\nL=n.r_[")
    j = src.index("\ndef pos(", i)
    vec = lambda a: ",".join(map(_num, a))
    src = src[:i] + f"\nL=n.r_[{vec(hi-lo)}]\nO=n.r_[{vec(-lo)}]" + src[j:]
    old1, old2 = SPEC[k][-1]
    for old, new in [(f"reshape(-1,{SPEC[k][2]})/{old1}", f"reshape(-1,{SPEC[k][2]})/{_num(s1)}"),
                     (f"*w[-11:]/{old2}\n", f"*w[-11:]/{_num(s2)}\n")]:
        if src.count(old) != 1:
            raise ValueError("unexpected template scale site")
        src = src.replace(old, new)
    return src


def emit(k, axes, H, w, lo, hi, s1, s2, variant=''):
    """Return standalone ASCII world.py source. Budget on len(result), LF, no added newline."""
    if variant:
        raise ValueError("apply the new operator to the returned source separately")
    body = _source(k, lo, hi, s1, s2)
    digits = _digits(_groups(k, axes, H, w), SPEC[k][6])
    return body.replace('@PAYLOAD@', _literal(digits))


def estimate(k, axes, H, w, lo, hi, s1, s2):
    """Fast soft byte estimate using the same adaptive counts as emit, no large integer."""
    body = _source(k, lo, hi, s1, s2)
    step = SPEC[k][6]
    capacity = 0.0
    for context, symbols, size in _groups(k, axes, H, w):
        counts = np.bincount(context * size + symbols,
                             minlength=(int(context.max()) + 1) * size).reshape(-1, size)
        # Product of total counts divided by product of per-symbol counts.
        capacity += sum(lgamma(int(n) + size/step) - lgamma(size/step)
                        for n in counts.sum(axis=1) if n)
        capacity -= sum(lgamma(int(n) + 1/step) - lgamma(1/step)
                        for n in counts.ravel() if n)
    return len(body) - len('@PAYLOAD@') + 8 + capacity / log(95)
