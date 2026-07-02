#!/usr/bin/env python3
"""Reactive response-surface density-invariance probe.

Tests whether a velocity-command navigation policy's REACTIVE map is a stable
(density-invariant) function of local obstacle geometry, and whether any
generalization gain across density is genuine competence vs a state-visitation
artifact. Paradigm-agnostic: needs only a per-arm density-sweep eval directory
holding, per density, trajectories.npy (T+1, 2), obstacle_positions.npy (N, 2,
padded with PAD), steps_to_goal.npy (E,) and commands.npy (E, T, 3 = vx,vy,vyaw).

For each step in the reactive band (nearest obstacle < --band metres) it bins by
(signed surface clearance to nearest obstacle, |bearing-to-nearest| relative to
travel direction) and records commanded forward speed vx and yaw-rate |vyaw|. It
then compares the two requested densities cell-by-cell over cells populated at
BOTH (occupancy-weighted |Δ| and signed Δ of vx and |vyaw|), and reports the
per-density visited-clearance distribution.

Read-out:
  * occ-weighted |Δ vyaw| small for arm X but large for arm Y  => X's steering map
    is more density-invariant (the angular-fidelity discriminator).
  * visited-clearance distribution similar across density (esp. frac in near-contact)
    => the policy ENTERS the hard states rather than routing around them, so a
    success gain there is competence, not a visitation artifact (the honest falsifier).

Input:  --eval-dir <arm density-sweep dir>  --densities 0.04,0.16
Output: --output <out.json>  [--plot <vx_vs_clearance.png>]

Origin: promoted from d07-B1 mechanism analysis (reanalysis_turn_3.py).
"""
import argparse, glob, json, os
import numpy as np

PAD_DEFAULT = -1000.0
CL_EDGES = np.array([-0.1, 0.3, 0.7, 1.2, 2.0, 3.0])   # surface-clearance bins (m)
BR_EDGES = np.array([0, 30, 75, 180])                  # |bearing| bins (deg)


def _density_dir(eval_dir, d):
    """Locate the eval subdir for density d under a few known layout conventions."""
    tag = f"{d:.2f}".replace(".", "_")          # 0.16 -> 0_16
    cands = [
        os.path.join(eval_dir, "density", f"intensity_{tag}"),
        os.path.join(eval_dir, f"intensity_{tag}"),
        os.path.join(eval_dir, f"density_{d:.2f}"),
        os.path.join(eval_dir, f"d_{d:.2f}"),
    ]
    for c in cands:
        if os.path.isdir(c):
            return c
    hits = glob.glob(os.path.join(eval_dir, "**", f"*{tag}*"), recursive=True)
    hits = [h for h in hits if os.path.isdir(h) and os.path.exists(os.path.join(h, "trajectories.npy"))]
    if hits:
        return hits[0]
    raise FileNotFoundError(f"no eval dir for density {d} under {eval_dir}")


def _samples(ddir, band, robot_r, obs_r, stride, pad):
    traj = np.load(os.path.join(ddir, "trajectories.npy"))
    obs = np.load(os.path.join(ddir, "obstacle_positions.npy"))
    stg = np.load(os.path.join(ddir, "steps_to_goal.npy"))
    cmd = np.load(os.path.join(ddir, "commands.npy"))
    CL, BR, VX, VYAW = [], [], [], []
    for e in range(traj.shape[0]):
        term = int(min(stg[e], traj.shape[1] - 1))
        if term < 10:
            continue
        v = obs[e][~np.all(obs[e] == pad, axis=1)]
        if v.shape[0] == 0:
            continue
        path = traj[e]
        for t in range(6, term - 3, stride):
            p = path[t]
            d = np.linalg.norm(v - p, axis=1)
            j = int(np.argmin(d)); nd = d[j]
            if nd > band:
                continue
            disp = path[t + 3] - path[t - 3]
            if np.linalg.norm(disp) < 1e-3:
                continue
            head = np.arctan2(disp[1], disp[0])
            ang = np.arctan2(v[j, 1] - p[1], v[j, 0] - p[0])
            br = np.degrees(abs(((ang - head + np.pi) % (2 * np.pi)) - np.pi))
            CL.append(nd - robot_r - obs_r); BR.append(br)
            VX.append(float(cmd[e, t, 0])); VYAW.append(abs(float(cmd[e, t, 2])))
    return tuple(np.array(x) for x in (CL, BR, VX, VYAW))


def _surface(CL, BR, VAL, minocc):
    ci = np.digitize(CL, CL_EDGES) - 1
    bi = np.digitize(BR, BR_EDGES) - 1
    nc, nb = len(CL_EDGES) - 1, len(BR_EDGES) - 1
    M = np.full((nc, nb), np.nan); N = np.zeros((nc, nb), int)
    for a in range(nc):
        for b in range(nb):
            m = (ci == a) & (bi == b); N[a, b] = int(m.sum())
            if m.sum() >= minocc:
                M[a, b] = float(VAL[m].mean())
    return M, N


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="per-arm density-sweep eval dir")
    ap.add_argument("--densities", default="0.04,0.16", help="two densities to compare, e.g. 0.04,0.16")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--band", type=float, default=4.0, help="reactive-band cutoff (m, nearest obstacle)")
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--min-occ", type=int, default=15)
    ap.add_argument("--pad", type=float, default=PAD_DEFAULT)
    args = ap.parse_args()

    dlo, dhi = [float(x) for x in args.densities.split(",")][:2]
    out = {"eval_dir": args.eval_dir, "densities": [dlo, dhi], "channels": {}, "visitation": {}}
    s_lo = _samples(_density_dir(args.eval_dir, dlo), args.band, args.robot_radius, args.obstacle_radius, args.stride, args.pad)
    s_hi = _samples(_density_dir(args.eval_dir, dhi), args.band, args.robot_radius, args.obstacle_radius, args.stride, args.pad)
    out["n_samples"] = {f"{dlo}": int(s_lo[0].size), f"{dhi}": int(s_hi[0].size)}

    surfaces = {}
    for name, idx in [("vx", 2), ("vyaw", 3)]:
        Mlo, Nlo = _surface(s_lo[0], s_lo[1], s_lo[idx], args.min_occ)
        Mhi, Nhi = _surface(s_hi[0], s_hi[1], s_hi[idx], args.min_occ)
        both = ~np.isnan(Mlo) & ~np.isnan(Mhi)
        w = np.minimum(Nlo, Nhi) * both
        delta = (Mhi - Mlo)[both]; ww = w[both]
        wmad = float(np.sum(np.abs(delta) * ww) / np.sum(ww)) if ww.sum() else float("nan")
        wmean = float(np.sum(delta * ww) / np.sum(ww)) if ww.sum() else float("nan")
        out["channels"][name] = {"cells_matched": int(both.sum()),
                                 "occ_weighted_abs_delta": wmad, "occ_weighted_signed_delta": wmean}
        surfaces[name] = (Mlo, Mhi)
    for lbl, s in [(f"{dlo}", s_lo), (f"{dhi}", s_hi)]:
        c = s[0]
        out["visitation"][lbl] = {"clearance_p10": float(np.percentile(c, 10)),
                                  "clearance_p50": float(np.median(c)),
                                  "clearance_mean": float(c.mean()),
                                  "frac_near_contact_lt_0p3m": float(np.mean(c < 0.3))}

    json.dump(out, open(args.output, "w"), indent=2)
    print(json.dumps(out, indent=2))

    if args.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        cx = 0.5 * (CL_EDGES[:-1] + CL_EDGES[1:])
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        Mlo, Mhi = surfaces["vx"]
        ax.plot(cx, Mlo[:, 0], "o-", label=f"δ={dlo} ahead")
        ax.plot(cx, Mhi[:, 0], "s--", label=f"δ={dhi} ahead")
        ax.set_xlabel("surface clearance to nearest (m)"); ax.set_ylabel("commanded vx")
        ax.set_title("forward speed vs clearance (ahead bearing)"); ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(args.plot)
        print("saved plot", args.plot)


if __name__ == "__main__":
    main()
