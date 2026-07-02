"""commitment_representation_signature.py

Distinguish DECISIVE TIMING from mere turn-rate MAGNITUDE in a behavior-cloning /
policy A/B, and recover the CIRCUIT-LEVEL representational signature behind it.

Motivating result (pil_control-B3): a categorical/argmax velocity head beat a matched
MSE head at high obstacle density. The MSE head's L2 solution under a bimodal
turn-left-OR-right demo target is the conditional MEAN (a hedge dead-zone), so it
dithers then ramps to a LATE panic spike and drives into the obstacle; the argmax head
can only emit bin-center MODES, so it commits EARLY and HOLDS and clears. The win is
timing enforced by representation, NOT magnitude (the MSE head actually peaks harder).

What this tool measures (on the SAME-LAYOUT paired divergence set = arm-B collides &
arm-A succeeds on the identical scenario, paired by shared eval seed):
  (1) SUSTAINED COMMITMENT over the approach to the closest obstacle: fraction of the
      approach window with |action|>=commit, longest contiguous committed run, and
      ONSET-TO-PEAK LAG (steps from first commit to peak) -- a held hold has lag ~0,
      a late panic spike has large lag.
  (2) REPRESENTATION SIGNATURE: the near-obstacle emitted-action distribution over ALL
      episodes -- fraction in the hedge dead-zone (0.1..commit), committed (>=commit)
      and at-cap (>=cap), plus an optional histogram (discrete bimodal-at-cap vs
      mean-hugging continuum). This is the fingerprint that turns a summary stat into a
      mechanism.

Input : standard V5 main.py-evaluate output tree. Expected layout under --eval-dir:
        seed_{S}/{arm}/density/intensity_{D}/{trajectories,commands,obstacle_positions,
        steps_to_goal}.npy   (falls back to {arm}/density/intensity_{D}/... if no seed_ dir).
Output: --output JSON (all metrics) and optional --plot PNG (near-obstacle histogram).

Usage:
  python autoresearch_round5a/tools/commitment_representation_signature.py \
    --eval-dir /path/to/<exp>/eval --arm-a categorical --arm-b mse \
    --seeds 1,2,3 --density 0_16 --output sig.json [--plot sig.png] \
    [--action-channel 2] [--action-scale 1.2] [--commit 0.4] [--cap 0.70] \
    [--contact-dist 0.62] [--near 2.5] [--window 250]

Applicable when: any policy/head A/B where the hypothesis is "arm A is more decisively
committed" (pil_control head swaps, pil_trajectory waypoint heads, LIDAR-student
d-streams). Use it to prove the advantage is decisive TIMING (onset-to-peak lag +
sustained hold + at-cap mode mass) rather than raw action authority, and to expose the
representational reason (bimodal-at-cap vs mean-hugging hedge dead-zone).
"""
import argparse, json, os, sys
import numpy as np


def _active(ob):
    return ob[(np.abs(ob[:, 0]) < 20) & (np.abs(ob[:, 1]) < 20)]


def _mindist(tr, ob):
    a = _active(ob)
    if len(a) == 0:
        return np.full(len(tr), 99.0)
    return np.sqrt(((tr[:, None, :] - a[None, :, :]) ** 2).sum(-1)).min(1)


def _max_run(mask):
    b = c = 0
    for v in mask:
        c = c + 1 if v else 0
        b = max(b, c)
    return b


def _arm_dir(eval_dir, seed, arm, dn):
    p = os.path.join(eval_dir, f"seed_{seed}", arm, "density", f"intensity_{dn}")
    if os.path.isdir(p):
        return p
    return os.path.join(eval_dir, arm, "density", f"intensity_{dn}")


def _load(eval_dir, seed, arm, dn, ch, scale):
    d = _arm_dir(eval_dir, seed, arm, dn)
    tr = np.load(d + "/trajectories.npy")[:, :3000, :]
    act = np.abs(np.load(d + "/commands.npy")[:, :, ch] / scale)
    ob = np.load(d + "/obstacle_positions.npy")
    stg = np.load(d + "/steps_to_goal.npy").astype(int)
    return tr, act, ob, stg


def _classify(tr, stg, ob, contact):
    out = []
    for i in range(len(stg)):
        if stg[i] < 3000:
            out.append("s"); continue
        out.append("c" if _mindist(tr[i][:3000], ob[i]).min() < contact else "t")
    return np.array(out)


def _sustained(tr_ep, act_ep, ob_ep, end, commit, W):
    a = _active(ob_ep); tr = tr_ep[:end]
    if len(a) == 0 or end < 5:
        return None
    ds = _mindist(tr, a); tstar = int(np.argmin(ds)); t0 = max(0, tstar - W)
    seg = act_ep[t0:tstar + 1]
    if len(seg) < 5:
        return None
    comm = seg >= commit
    idx = np.where(comm)[0]
    lag = float(int(np.argmax(seg)) - int(idx[0])) if len(idx) else float("nan")
    return dict(frac=float(comm.mean()), run=int(_max_run(comm)), lag=lag)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="eval root (contains seed_*/arm/density/...)")
    ap.add_argument("--arm-a", default="categorical", help="candidate arm (expected to succeed)")
    ap.add_argument("--arm-b", default="mse", help="baseline arm (expected to collide)")
    ap.add_argument("--seeds", default="1", help="comma list, e.g. 1,2,3")
    ap.add_argument("--density", default="0_16", help="intensity dir suffix, e.g. 0_16")
    ap.add_argument("--action-channel", type=int, default=2, help="command column (2=vyaw)")
    ap.add_argument("--action-scale", type=float, default=1.2, help="divisor to physical units (max_velocity[ch])")
    ap.add_argument("--commit", type=float, default=0.4, help="commit threshold (physical)")
    ap.add_argument("--cap", type=float, default=0.70, help="at-cap threshold (physical)")
    ap.add_argument("--contact-dist", type=float, default=0.62, help="collision center-dist")
    ap.add_argument("--near", type=float, default=2.5, help="near-obstacle band (m)")
    ap.add_argument("--window", type=int, default=250, help="approach window (steps)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    seeds = [s.strip() for s in a.seeds.split(",") if s.strip()]

    pd = {"a": [], "b": []}
    near = {"a": [], "b": []}
    n_div = 0
    for seed in seeds:
        tA, acA, obA, stA = _load(a.eval_dir, seed, a.arm_a, a.density, a.action_channel, a.action_scale)
        tB, acB, obB, stB = _load(a.eval_dir, seed, a.arm_b, a.density, a.action_channel, a.action_scale)
        oA = _classify(tA, stA, obA, a.contact_dist)
        oB = _classify(tB, stB, obB, a.contact_dist)
        div = [i for i in range(len(stA)) if oB[i] == "c" and oA[i] == "s"]
        n_div += len(div)
        for i in div:
            rA = _sustained(tA[i], acA[i], obA[i], stA[i] if stA[i] < 3000 else 3000, a.commit, a.window)
            rB = _sustained(tB[i], acB[i], obB[i], 3000, a.commit, a.window)
            if rA: pd["a"].append(rA)
            if rB: pd["b"].append(rB)
        for tag, tr, ac, ob, st in (("a", tA, acA, obA, stA), ("b", tB, acB, obB, stB)):
            for i in range(len(st)):
                n = st[i] if st[i] < 3000 else 3000
                m = _mindist(tr[i][:n], ob[i]) < a.near
                near[tag].append(ac[i][:n][m])
    for k in near:
        near[k] = np.concatenate(near[k]) if near[k] else np.array([])

    def _agg(lst, key):
        v = np.array([r[key] for r in lst if r[key] == r[key]])
        return dict(mean=float(v.mean()), median=float(np.median(v)), n=int(len(v))) if len(v) else dict(n=0)

    def _dist(v):
        if len(v) == 0:
            return dict(n=0)
        return dict(n=int(len(v)), straight=float((v < 0.1).mean()),
                    hedge=float(((v >= 0.1) & (v < a.commit)).mean()),
                    committed=float((v >= a.commit).mean()), at_cap=float((v >= a.cap).mean()),
                    mean=float(v.mean()))

    res = dict(config=vars(a), n_paired_divergence=n_div,
               sustained={"arm_a": {k: _agg(pd["a"], k) for k in ("frac", "run", "lag")},
                          "arm_b": {k: _agg(pd["b"], k) for k in ("frac", "run", "lag")}},
               near_obstacle_signature={"arm_a": _dist(near["a"]), "arm_b": _dist(near["b"])})
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))

    if a.plot and len(near["a"]) and len(near["b"]):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
        bins = np.linspace(0, max(1.0, a.cap + 0.3), 41)
        for tag, name, c in (("a", a.arm_a, "C0"), ("b", a.arm_b, "C1")):
            ax.hist(near[tag], bins=bins, density=True, histtype="step", lw=2,
                    label=f"{name} (n={len(near[tag])})", color=c)
        ax.axvspan(0.1, a.commit, alpha=0.12, color="red", label="hedge dead-zone")
        ax.axvline(a.cap, ls=":", color="gray", label="cap")
        ax.set_xlabel("emitted |action| (physical)"); ax.set_ylabel("density")
        ax.set_title(f"Near-obstacle emitted |action| signature (delta {a.density})")
        ax.legend(); fig.tight_layout(); fig.savefig(a.plot)
        print("saved plot:", a.plot)


if __name__ == "__main__":
    sys.exit(main())
