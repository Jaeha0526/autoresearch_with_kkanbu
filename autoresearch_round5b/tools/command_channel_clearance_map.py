#!/usr/bin/env python
"""command_channel_clearance_map.py — read out the COMMANDED per-channel velocity map
(vx forward / vy lateral-strafe / vyaw) of a navigation policy as a function of density and
nearest-obstacle clearance, directly from the eval `commands.npy` (NOT reconstructed speed).

Why this exists (vs velocity_clearance_response.py): that tool reconstructs a scalar planar
SPEED from trajectory deltas and bins it by clearance — a braking (vx) readout. It cannot see
the COMMANDED lateral-strafe (vy) channel or per-channel engagement. For any stream with an
evasive / lateral / strafe primitive (d07-family, or any lever that adds a new velocity axis),
the load-bearing question is whether the student actually EMITS the new channel and whether it
scales with density and is proximity-gated. This tool answers that: per density it reports, per
channel, mean/|·|/p95, the engagement fraction (frac |ch|>eps), and — for the requested cell —
the channel-vs-clearance table. With ≥2 arms it prints a side-by-side contrast (e.g. an
evasive-DATA candidate vs a yaw-only same-arch control), isolating whether an intervention
installed a new active control channel at all (a hard-zero channel in the control that becomes
active in the candidate = the DATA/lever signature).

Input
-----
--eval-dir  : one or more arm roots, comma-separated. Each may be a `.../seed_S/density` dir
              OR a parent containing `seed_*/density`. Seeds under a parent are pooled.
--arm-name  : optional comma-separated names aligned with --eval-dir.
--density   : intensity tag for the clearance-binned map (default 0_16, the densest cell).
              Per-density channel stats are always computed for all densities present.
--channel-eps : |cmd| threshold defining "channel engaged" (default 0.05).
--stride    : timestep subsample stride over moving frames (default 3; speed/mem control).
--robot-radius / --obstacle-radius : geometry (default 0.3/0.3).
--clr-bins  : clearance bin edges, comma-separated (default -0.2,0,0.2,0.4,0.6,1.0,2.0,10.0).
--output    : JSON path.

Output
------
Printed per-arm per-density channel table + the clearance-binned map at --density; JSON with
all of it. CPU-only, seconds–minutes. Schema: V5 per-`intensity_*`
commands/trajectories/obstacle_positions.npy (commands = [vx, vy, vyaw]).

Applicable when
---------------
Any stream where an intervention is meant to add or reshape a velocity channel (evasive
strafe, braking, aligned-heading), and you want the COMMANDED-map footprint (channel present?
density-scaled? proximity-gated?) rather than the reconstructed-speed brake readout. Pairs with
velocity_clearance_response.py (reconstructed speed) and episode_outcome_classifier.py (labels).
"""
import argparse, glob, json, os
import numpy as np

PAD = 100.0
MOVE_EPS = 1e-4


def seed_density_dirs(root):
    """Return list of '.../seed_S/density' dirs under an arm root (or [root] if it is one)."""
    if os.path.isdir(os.path.join(root, "intensity_0_16")) or glob.glob(os.path.join(root, "intensity_*")):
        return [root]
    got = sorted(glob.glob(os.path.join(root, "seed_*", "density")))
    return got if got else [root]


def gather(root, dens_tag, stride, r_sum):
    """Pool per-timestep (vx,vy,vyaw,clearance) over all seeds of an arm at one density."""
    VX = []; VY = []; VYAW = []; CLR = []
    for dd in seed_density_dirs(root):
        dp = os.path.join(dd, f"intensity_{dens_tag}")
        if not os.path.exists(os.path.join(dp, "commands.npy")):
            continue
        cmd = np.load(f"{dp}/commands.npy")
        traj = np.load(f"{dp}/trajectories.npy")
        obs = np.load(f"{dp}/obstacle_positions.npy")
        E, T, _ = cmd.shape
        for i in range(E):
            pos = traj[i, :T]
            mv = np.linalg.norm(np.diff(traj[i], axis=0), axis=1) > MOVE_EPS
            ob = obs[i]; ob = ob[(np.abs(ob[:, 0]) < PAD) & (np.abs(ob[:, 1]) < PAD)]
            idx = np.where(mv)[0][::stride]
            if len(idx) == 0 or ob.shape[0] == 0:
                continue
            p = pos[idx]
            clr = np.linalg.norm(p[:, None, :] - ob[None, :, :], axis=2).min(axis=1) - r_sum
            c = cmd[i, idx]
            VX.append(c[:, 0]); VY.append(c[:, 1]); VYAW.append(c[:, 2]); CLR.append(clr)
    if not VX:
        return None
    return (np.concatenate(VX), np.concatenate(VY), np.concatenate(VYAW), np.concatenate(CLR))


def chan_stats(a, eps):
    return dict(n=int(len(a)), mean=round(float(np.mean(a)), 4),
                mean_abs=round(float(np.mean(np.abs(a))), 4),
                p95_abs=round(float(np.percentile(np.abs(a), 95)), 4),
                frac_engaged=round(float(np.mean(np.abs(a) > eps)), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--arm-name", default=None)
    ap.add_argument("--density", default="0_16")
    ap.add_argument("--channel-eps", type=float, default=0.05)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--robot-radius", type=float, default=0.3)
    ap.add_argument("--obstacle-radius", type=float, default=0.3)
    ap.add_argument("--clr-bins", default="-0.2,0,0.2,0.4,0.6,1.0,2.0,10.0")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    arms = [x for x in a.eval_dir.split(",") if x]
    names = a.arm_name.split(",") if a.arm_name else [os.path.basename(x.rstrip("/")) or f"arm{i}" for i, x in enumerate(arms)]
    r_sum = a.robot_radius + a.obstacle_radius
    edges = [float(x) for x in a.clr_bins.split(",")]
    DENS = ["0_01", "0_02", "0_04", "0_08", "0_12", "0_16"]

    out = {"channel_eps": a.channel_eps, "stride": a.stride, "arms": {}}
    for nm, root in zip(names, arms):
        out["arms"][nm] = {"per_density": {}, "clrmap": None, "clrmap_density": a.density}
        print(f"\n===== arm {nm} :: per-density command channels (frac engaged |ch|>{a.channel_eps}) =====")
        print(f"{'δtag':>6} | {'n':>8} {'vy frac':>8} {'vy m|.|':>8} {'vy p95':>8} | {'vx mean':>8} {'vx frac':>8} | {'vyaw m|.|':>9}")
        for dt in DENS:
            g = gather(root, dt, a.stride, r_sum)
            if g is None:
                continue
            vx, vy, vyaw, clr = g
            sv = chan_stats(vy, a.channel_eps); sx = chan_stats(vx, a.channel_eps); sw = chan_stats(vyaw, a.channel_eps)
            out["arms"][nm]["per_density"][dt] = dict(vx=sx, vy=sv, vyaw=sw)
            print(f"{dt:>6} | {sv['n']:>8} {sv['frac_engaged']:>8.4f} {sv['mean_abs']:>8.4f} {sv['p95_abs']:>8.4f} | "
                  f"{sx['mean']:>8.4f} {sx['frac_engaged']:>8.4f} | {sw['mean_abs']:>9.4f}")
        # clearance-binned map at requested density
        g = gather(root, a.density, a.stride, r_sum)
        if g is not None:
            vx, vy, vyaw, clr = g
            rows = []
            print(f"\n  {nm} channel-vs-clearance @ δtag {a.density}:")
            print(f"  {'clr[m]':>12} | {'n':>7} {'vy frac':>8} {'vy m|.|':>8} {'vx mean':>8} {'vx frac':>8}")
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (clr >= lo) & (clr < hi)
                if m.sum() < 50:
                    rows.append(None); continue
                r = dict(lo=lo, hi=hi, n=int(m.sum()),
                         vy_frac=round(float(np.mean(np.abs(vy[m]) > a.channel_eps)), 4),
                         vy_mean_abs=round(float(np.mean(np.abs(vy[m]))), 4),
                         vx_mean=round(float(np.mean(vx[m])), 4),
                         vx_frac_lt04=round(float(np.mean(vx[m] < 0.4)), 4))
                rows.append(r)
                print(f"  {lo:>5}..{hi:<5} | {r['n']:>7} {r['vy_frac']:>8} {r['vy_mean_abs']:>8} {r['vx_mean']:>8} {r['vx_frac_lt04']:>8}")
            out["arms"][nm]["clrmap"] = rows

    json.dump(out, open(a.output, "w"), indent=1)
    print(f"\nwrote {a.output}")


if __name__ == "__main__":
    main()
