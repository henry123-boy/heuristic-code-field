"""Configure a private CP30 fit directory for the AX allocation. No fitting here."""
from pathlib import Path

R = 160
old = (80, 288, 200)
new = (148, 226, 194)
assert sum(old) == sum(new) == 568


def offsets(shape):
    x, y, z = shape
    return f'[{x*R},{(x+y)*R},{(x+y+z)*R},92000]'


def dims(shape):
    x, y, z = shape
    return f'N=n.r_[{4*x-2},{2*y-2},{2*z-2}]'


def edit(path, changes):
    path = Path(path)
    src = path.read_text(encoding='ascii')
    for before, after in changes:
        if src.count(before) == 1 and after not in src:
            src = src.replace(before, after)
        elif src.count(after) != 1 or before in src:
            raise ValueError(f'Unexpected {path} at {before!r}')
    compile(src, str(path), 'exec')
    return path, src


def main():
    for f in ['data/val', 'data/test', 'plan.lock.json', 'models/AX/freeze.json']:
        if Path(f).exists():
            raise ValueError('Refusing to fit with ' + f)
    for f in ['fit/hull.npz', 'fit/surface.npz', 'dataset.py', 'renderer.py',
              'readout.py', 'rate.py', 'traincp.py', 'rayfit.py', 'raster.cu', 'volume.cu']:
        if not Path(f).is_file():
            raise FileNotFoundError(f)
    if not Path('data/train').is_dir():
        raise FileNotFoundError('data/train')
    marker = Path('fit/AX.config')
    descriptor = 'AX CP30 148 226 194 world-gradient v1\n'
    if marker.exists():
        if marker.read_text() != descriptor:
            raise ValueError('Wrong AX configuration')
    elif any(Path('fit', f + '.npz').exists() for f in
             ['init30', 'geom30', 'cut30', 'fix30', 'AX']) or Path('models/AX/world.py').exists():
        raise ValueError('Start from an independent directory containing only warmup artifacts')
    # The split preserves the total CP budget, H, the parity channels and the head.
    # v is in the linearly subdivided grid. pos(v)=v*L/N-O, so grad_p=grad_v*N/L.
    patch = [
        edit('codec.py', [(f'(160, {old}, 83,', f'(160, {new}, 83,')]),
        edit('templates/30.py', [
            (offsets(old), offsets(new)),
            (dims(old), dims(new)),
            ('.T/8208;r=n.linalg.norm(g,axis=1)', '.T/8208*N/L;r=n.linalg.norm(g,axis=1)'),
        ]),
    ]
    for path, src in patch:
        if path.read_text() != src:
            tmp = path.with_suffix('.ax.tmp')
            tmp.write_text(src, encoding='ascii')
            tmp.replace(path)
    marker.write_text(descriptor)
    print(descriptor.strip(), offsets(new), dims(new), flush=True)


if __name__ == '__main__':
    main()
