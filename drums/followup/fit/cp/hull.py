import torch


@torch.no_grad()
def hull_bounds(poses, alpha, focal, n=112):
    dev = poses.device
    V, H, W = alpha.shape
    f, step, tol = float(focal), 3.0 / n, round(0.02 * V)
    w2c = torch.linalg.inv(poses.float())
    c = torch.linspace(-1.5 + 0.5 * step, 1.5 - 0.5 * step, n, device=dev, dtype=torch.float32)
    pts = torch.stack(torch.meshgrid(c, c, c, indexing="ij"), dim=-1).reshape(-1, 3)
    hits = torch.zeros(pts.shape[0], dtype=torch.int32, device=dev)
    for i in range(V):
        pc = pts @ w2c[i, :3, :3].T + w2c[i, :3, 3]
        d = -pc[:, 2]
        inv_d = f / d.clamp(min=1e-4)
        u = (pc[:, 0] * inv_d + W * 0.5).floor().long()
        v = (-pc[:, 1] * inv_d + H * 0.5).floor().long()
        valid = (d > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        hits.add_(valid & (alpha[i, v.clamp_(0, H - 1), u.clamp_(0, W - 1)] > 0.05))
    hull = (hits >= V - tol).view(n, n, n)
    occ_cnt = int(hull.sum().item())
    if occ_cnt == 0:
        raise RuntimeError("Empty visual hull")
    axes_occ = (hull.any(2).any(1), hull.any(2).any(0), hull.any(1).any(0))
    idx_lo, idx_hi = [], []
    for occ in axes_occ:
        nz = occ.nonzero(as_tuple=False).view(-1)
        idx_lo.append(int(nz[0]))
        idx_hi.append(int(nz[-1]))
    raw_lo = torch.tensor([-1.5 + a * step for a in idx_lo], device=dev, dtype=torch.float32)
    raw_hi = torch.tensor([-1.5 + (b + 1) * step for b in idx_hi], device=dev, dtype=torch.float32)
    pad = ((raw_hi - raw_lo) * 0.05).clamp(min=2.0 * step)
    lo, hi = raw_lo - pad, raw_hi + pad
    sym_mid, sym_org = [], []
    for d in range(3):
        sub = hull.narrow(d, idx_lo[d], idx_hi[d] - idx_lo[d] + 1)
        im = int((sub & sub.flip((d,))).sum().item())
        io = int((hull & hull.flip((d,))).sum().item())
        sym_mid.append(im / max(2 * occ_cnt - im, 1))
        sym_org.append(io / max(2 * occ_cnt - io, 1))
    fmt = lambda t: "[" + ", ".join(f"{x:.4f}" for x in t.tolist()) + "]"
    print(f"hull: n={n} views={V} tol={tol} occ={occ_cnt}/{n**3} ({100 * occ_cnt / n**3:.2f}%) vol={occ_cnt * step**3:.4f}")
    print(f"raw={fmt(raw_lo)}..{fmt(raw_hi)} padded={fmt(lo)}..{fmt(hi)} mid={fmt(0.5 * (lo + hi))}")
    print(f"ext={fmt(hi - lo)} sym_mid=({sym_mid[0]:.4f},{sym_mid[1]:.4f},{sym_mid[2]:.4f}) sym_org=({sym_org[0]:.4f},{sym_org[1]:.4f},{sym_org[2]:.4f})")
    return lo, hi, hull
