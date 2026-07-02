#!/usr/bin/env python3
"""Cross-stream control-MECHANISM contrast for two V5 six-density eval arms.

Two policies can reach the SAME composite-level outcome (e.g. both crack the
delta=0.16 ceiling with the same curve-rotation) via DIFFERENT control mechanisms.
This tool puts two arms side-by-side and reports, per density (3-seed-poolable):

  (A) Failure-mode decomposition: success / collision / timeout / fall %.
      -> distinguishes "commit-and-weave" (timeout~0, collision-capped) from
         "slow-and-cautious" (collision->timeout caution dial).
  (B) Control signature on success episodes: planar speed |v|=sqrt(vx^2+vy^2),
      |vyaw| (turn rate), signed vx; plus the densest/sparsest modulation ratio
      (how strongly the policy slows / turns more as density rises).

Reads only the per-`intensity_*` eval `.npy` arrays + `metrics.json`
(commands, steps_to_goal) — no checkpoint, no re-eval, CPU-only.

Originally built for d06-B1 (PointNet density-invariant actor) vs
privileged_rl-B1 (enriched-critic caution dial): same 0.16 lift, opposite control
(d06 timeout~0 / |yaw| ratio 1.58 / collision 25%; privRL-B1 timeout 6.3% /
|yaw| ratio 1.29 / collision 18%).

Usage:
  python cross_stream_control_mechanism_contrast.py \
    --arm-a-name d06 --arm-a-dir <.../d06/B1/eval/seed_1/density> [<.../seed_2/density> ...] \
    --arm-b-name privRL --arm-b-dir <.../privileged_rl/B1/eval/seed_1/density> [...] \
    --densities 0_01,0_02,0_04,0_08,0_12,0_16 \
    --output contrast.json
Pass multiple --arm-*-dir paths (one per seed) to pool seeds (mean across seeds).
"""
import argparse, json, os, glob
import numpy as np

EP_LEN_DEFAULT = 3000


def _metrics(dirpath, dtag):
    p = os.path.join(dirpath, f"intensity_{dtag}", "metrics.json")
    return json.load(open(p))["metrics"]


def _control_sig(dirpath, dtag, ep_len):
    d = os.path.join(dirpath, f"intensity_{dtag}")
    cmds = np.load(os.path.join(d, "commands.npy"))        # (E,T,3) vx,vy,vyaw
    stg = np.load(os.path.join(d, "steps_to_goal.npy"))    # (E,)
    E, T, _ = cmds.shape
    succ = stg < ep_len
    na = np.where(succ, np.clip(stg, 1, T).astype(int), T)
    sp, yw, vx = [], [], []
    for e in range(E):
        c = cmds[e, : int(na[e])]
        if not succ[e]:
            continue
        sp.append(float(np.sqrt(c[:, 0] ** 2 + c[:, 1] ** 2).mean()))
        yw.append(float(np.abs(c[:, 2]).mean()))
        vx.append(float(c[:, 0].mean()))
    if not sp:
        return dict(speed=np.nan, yaw=np.nan, vx=np.nan)
    return dict(speed=float(np.mean(sp)), yaw=float(np.mean(yw)), vx=float(np.mean(vx)))


def arm_summary(name, dirs, densities, ep_len):
    out = {"name": name, "per_density": {}}
    for dt in densities:
        succ = collr = toutr = fallr = 0.0
        sp = yw = vx = 0.0
        n = 0
        for d in dirs:
            m = _metrics(d, dt)
            succ += m["success_rate"] * 100
            collr += m.get("collision_rate", 0) * 100
            toutr += m.get("timeout_rate", 0) * 100
            fallr += m.get("fall_rate", 0) * 100
            s = _control_sig(d, dt, ep_len)
            sp += s["speed"]; yw += s["yaw"]; vx += s["vx"]
            n += 1
        out["per_density"][dt] = dict(
            success=succ / n, collision=collr / n, timeout=toutr / n, fall=fallr / n,
            speed=sp / n, yaw=yw / n, vx=vx / n,
        )
    lo, hi = densities[0], densities[-1]
    pd = out["per_density"]
    out["modulation_hi_over_lo"] = dict(
        densest=hi, sparsest=lo,
        speed_ratio=pd[hi]["speed"] / pd[lo]["speed"] if pd[lo]["speed"] else None,
        yaw_ratio=pd[hi]["yaw"] / pd[lo]["yaw"] if pd[lo]["yaw"] else None,
    )
    return out


def _print_arm(a):
    print(f"\n===== {a['name']} (n_seeds pooled) =====")
    print(f"{'delta':>6} {'succ%':>6} {'coll%':>6} {'tout%':>6} {'fall%':>6} {'speed':>7} {'|yaw|':>7} {'vx':>7}")
    for dt, v in a["per_density"].items():
        dv = float(dt.replace("_", "."))
        print(f"{dv:6.2f} {v['success']:6.1f} {v['collision']:6.1f} {v['timeout']:6.1f} "
              f"{v['fall']:6.1f} {v['speed']:7.3f} {v['yaw']:7.3f} {v['vx']:7.3f}")
    md = a["modulation_hi_over_lo"]
    print(f"  -> modulation {md['densest']}/{md['sparsest']}: "
          f"speed {md['speed_ratio']:.3f}  |yaw| {md['yaw_ratio']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-a-name", required=True)
    ap.add_argument("--arm-a-dir", nargs="+", required=True,
                    help="one or more <.../seed_N/density> dirs (pooled across seeds)")
    ap.add_argument("--arm-b-name", required=True)
    ap.add_argument("--arm-b-dir", nargs="+", required=True)
    ap.add_argument("--densities", default="0_01,0_02,0_04,0_08,0_12,0_16")
    ap.add_argument("--ep-len", type=int, default=EP_LEN_DEFAULT)
    ap.add_argument("--output", default="cross_stream_contrast.json")
    args = ap.parse_args()
    dens = args.densities.split(",")
    A = arm_summary(args.arm_a_name, args.arm_a_dir, dens, args.ep_len)
    B = arm_summary(args.arm_b_name, args.arm_b_dir, dens, args.ep_len)
    _print_arm(A); _print_arm(B)
    print("\nINTERPRETATION HINTS: timeout~0 + high |yaw| ratio + high collision = "
          "'commit-and-weave'; rising timeout + lower collision + modest |yaw| = "
          "'slow-and-cautious' (collision->timeout caution dial).")
    json.dump({"arm_a": A, "arm_b": B}, open(args.output, "w"), indent=1)
    print(f"\nsaved {args.output}")


if __name__ == "__main__":
    main()
