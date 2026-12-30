#!/usr/bin/env python3
"""Stage one NeRF Synthetic split from SCENE_DIR or SCENE_DIR/SPLIT.zip.

Transfer only the authorized split to the compute host. A staging utility
cannot prevent an untrusted trainer from reading other accessible directories.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import shutil
import stat
import struct
import tempfile
import zipfile
import zlib

SPLITS = ("train", "val", "test")
MAX_PNG = 8 << 20
MAX_JSON = 32 << 20


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def obj(data):
    def unique(pairs):
        result = {}
        for name, value in pairs:
            require(name not in result, f"Duplicate JSON key {name}")
            result[name] = value
        return result

    result = json.loads(data, object_pairs_hook=unique)
    require(isinstance(result, dict), "Expected JSON object")
    return result


def regular(path, limit=MAX_JSON):
    require(not path.is_symlink() and path.is_file(), f"Expected regular file {path}")
    require(path.stat().st_size <= limit, f"Oversized file {path}")
    return path.read_bytes()


@contextmanager
def reader(root, split, *, local=False):
    """Read only known paths. Never extract a ZIP or use a path from JSON."""
    require(not root.is_symlink() and root.is_dir(), f"Expected directory {root}")
    archive = root / (split + ".zip")
    require(not archive.is_symlink(), f"Symlink {archive}")
    if local or not archive.exists():
        folder = root / split
        require(not folder.is_symlink() and folder.is_dir(), f"Expected directory {folder}")
        yield lambda name, limit: regular(root / name, limit)
        return

    require(archive.is_file(), f"Expected archive {archive}")
    with zipfile.ZipFile(archive) as z:
        names = set()
        for item in z.infolist():
            name = item.filename
            mode = stat.S_IFMT(item.external_attr >> 16)
            require(name == item.orig_filename and name not in names and
                    name and not name.startswith("/") and "\\" not in name and
                    ".." not in name.split("/") and ":" not in name and
                    mode in (0, stat.S_IFREG, stat.S_IFDIR), f"Unsafe or duplicate ZIP entry {name}")
            names.add(name)

        def load(name, limit):
            item = z.getinfo(name)
            require(item.file_size <= limit, f"Oversized ZIP entry {name}")
            return z.read(item)  # ZipFile verifies the entry CRC.

        yield load


def png(data, name):
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG {name}")
    offset, payload = 8, False
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        stop = offset + 8 + length
        require(stop + 4 <= len(data) and zlib.crc32(data[offset+4:stop]) ==
                int.from_bytes(data[stop:stop+4], "big"), f"PNG checksum failed {name}")
        if offset == 8 or kind == b"IHDR":
            require(offset == 8 and kind == b"IHDR" and length == 13 and
                    struct.unpack_from(">IIBBBBB", data, offset+8)[:6] == (800, 800, 8, 6, 0, 0)
                    and data[stop-1] in (0, 1), f"Expected 800x800 RGBA8 PNG {name}")
        if kind == b"IDAT" and length:
            payload = True
        offset = stop + 4
        if kind == b"IEND":
            require(payload and not length and offset == len(data), f"Invalid PNG end {name}")
            return
    raise ValueError(f"Truncated PNG {name}")


def pose(matrix):
    require(len(matrix) == 4 and all(len(row) == 4 for row in matrix)
            and all(type(v) in (int, float) and math.isfinite(v) for row in matrix for v in row)
            and matrix[3] == [0, 0, 0, 1] and any(row[3] for row in matrix[:3]),
            "Invalid camera transform")
    a, b, c = [row[:3] for row in matrix[:3]]
    cross = [a[i-2]*b[i-1] - a[i-1]*b[i-2] for i in range(3)]
    require(all(abs(sum(x*x for x in row) - 1) < 1e-4 for row in (a,b,c))
            and abs(sum(x*y for x,y in zip(a,b))) < 1e-4
            and all(abs(x-y) < 1e-4 for x,y in zip(c,cross)), "Invalid camera rotation")
    return tuple(round(v, 6) for row in matrix for v in row)


def audit(root, split, count, *, local=False, target=None):
    images, poses = {}, set()
    with reader(root, split, local=local) as load:
        tf = f"transforms_{split}.json"
        metadata = load(tf, MAX_JSON)
        doc = obj(metadata)
        angle, frames = doc["camera_angle_x"], doc["frames"]
        require(type(angle) in (int, float) and 0 < angle < math.pi
                and 0 < 400 / math.tan(angle / 2) < 1e6, "Invalid camera_angle_x")
        require(isinstance(frames, list) and len(frames) == count, f"Wrong {split} frame count")
        if target:
            (target / split).mkdir()
            (target / tf).write_bytes(metadata)
        for i, frame in enumerate(frames):
            stem = f"{split}/r_{i}"
            require(frame["file_path"] in (stem, "./" + stem), f"Expected {stem} in {tf}")
            camera = pose(frame["transform_matrix"])
            require(camera not in poses, f"Duplicate pose at {stem}")
            poses.add(camera)
            name = stem + ".png"
            data = load(name, MAX_PNG)
            png(data, name)
            code = sha(data)
            require(code not in images, f"Duplicate PNG at {stem}")
            images[code] = name
            if target:
                (target / name).write_bytes(data)
    # Match evaluate.dataset() exactly, including frame order.
    digest = sha((sha(metadata) + "".join(images)).encode())
    return dict(split=split, count=count, camera_angle_x=angle, dataset_sha256=digest), set(images), poses


def authorize(work, split, contract):
    if split == "train":
        return
    path = work / "plan.lock.json"
    require(path.is_file(), "Run freeze before staging val (missing plan.lock.json)")
    plan = obj(regular(path))
    require(plan["contract"] == sha(contract) and plan["models"], "Invalid plan.lock.json")
    if split == "val":
        return
    lock = work / "test-lock.json"
    require(lock.is_file(), "Run lock before staging test (missing test-lock.json)")
    test = obj(regular(lock))
    require(set(test["models"]) == set(plan["models"]), "Test membership changed")
    return test["val_dataset_sha256"]


def stage(work, source, split):
    work, source = Path(work), Path(source)
    require(split in SPLITS, "Expected train, val or test")
    require(not work.is_symlink() and work.is_dir(), "Invalid work directory")
    contract = regular(work / "experiment.json")
    study = obj(contract)
    counts = study["counts"]
    require(all(type(counts[k]) is int and counts[k] > 0 for k in SPLITS), "Invalid counts")
    locked_val = authorize(work, split, contract)
    data = work / "data"
    require(not data.is_symlink(), f"Symlink {data}")
    data.mkdir(exist_ok=True)
    dest = data / split
    require(not dest.is_symlink(), f"Symlink {dest}")
    if split == "train" and (work / "plan.lock.json").exists():
        require(dest.exists(), "Cannot introduce training data after freeze")

    previous = {}
    for earlier in SPLITS[:SPLITS.index(split)]:
        folder = data / earlier
        if (earlier == "train" and study.get("history") == "replay"
                and not folder.exists() and not folder.is_symlink()):
            continue
        info, files, poses = audit(folder, earlier, counts[earlier], local=True)
        if earlier == "val":
            require(info["dataset_sha256"] == locked_val, "Validation dataset differs from test lock")
        previous[earlier] = files, poses

    temporary = Path(tempfile.mkdtemp(prefix=f".{split}-", dir=data))
    try:
        info, files, poses = audit(source, split, counts[split], target=temporary)
        for earlier, (other_files, other_poses) in previous.items():
            require(files.isdisjoint(other_files), f"Duplicate PNG across {earlier} and {split}")
            require(poses.isdisjoint(other_poses), f"Duplicate pose across {earlier} and {split}")
        if dest.exists():
            existing, _, _ = audit(dest, split, counts[split], local=True)
            require(existing == info, f"Different {split} data already staged")
        else:
            temporary.rename(dest)
        return info
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("scene_dir", type=Path)
    p.add_argument("split", choices=SPLITS)
    a = p.parse_args()
    try:
        print(json.dumps(stage(a.work, a.scene_dir, a.split), indent=2))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError,
            RuntimeError, zipfile.BadZipFile) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
