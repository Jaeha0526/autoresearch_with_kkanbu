"""density_robust_commitment_falsifier.py

Test whether a policy/head's COMMITMENT advantage is a density-invariant REPRESENTATIONAL
property or merely a training-density artifact -- with a built-in TWO-SIDED falsifier so
the probe cannot only confirm itself.

Motivating result (pil_control-B3): the categorical head's decisive-commitment advantage
over MSE HELD across the full OOD density sweep (trained ~0.04, eval 0.01..0.16). Its
onset-to-peak lag stayed ~0 at every density and its at-cap fraction scaled with need
(7%->31%), while MSE's mode-averaging dead-zone occupancy AMPLIFIED with density
(15%->40%) and its at-cap stayed stuck-low -- so the widening OOD-dense success gap is
causally the mode-averaging (MSE collisions ~47% hedge-preceded). The HONEST cost (sparse
side): the discrete head over-steers in near-empty rooms (phantom-turning), paying a small
path-efficiency penalty at 0.01-0.02 that flips positive by training density.

Per density, per arm (seeds pooled) this reports:
  at-cap fraction (>=cap), hedge dead-zone occupancy (0.1..commit), mean |action|,
  path_efficiency (from metrics.json), and on COLLISION episodes the approach-window
  hedge-zone occupancy + onset-to-peak lag.
Two-sided falsifier read-out:
  DENSE  (causal): are the losing arm's collisions PRECEDED by dead-zone hedging, and does
                   that occupancy amplify with density?
  SPARSE (honest cost): does the decisive arm pay a path-efficiency penalty at the sparsest
                   densities (phantom-turning / spurious mode-lock) while its at-cap stays
                   non-trivial? If the decisive arm is efficient AND decisive everywhere,
                   suspect you measured a density proxy, not the mechanism.

Input : standard V5 main.py-evaluate tree, seed_{S}/{arm}/density/intensity_{D}/... (falls
        back to {arm}/density/intensity_{D}/... if no seed_ dir). Reads trajectories,
        commands, obstacle_positions, steps_to_goal .npy + metrics.json path_efficiency.
Output: --output JSON (per-density per-arm table + falsifier summary) and optional --plot
        PNG (4-panel: at-cap, hedge occupancy, path-efficiency, collision-approach hedge).

Usage:
  python autoresearch_round5a/tools/density_robust_commitment_falsifier.py \
    --eval-dir /path/to/<exp>/eval --arm-a categorical --arm-b mse \
    --seeds 1,2,3 --densities 0_01,0_02,0_04,0_08,0_12,0_16 --output ood.json [--plot ood.png] \
    [--action-channel 2] [--action-scale 1.2] [--commit 0.4] [--cap 0.70] \
    [--contact-dist 0.62] [--window 250] [--train-density 0.04]

Applicable when: you have a commitment/decisiveness A/B (see commitment_representation_
signature.py) and a multi-density eval sweep, and must decide whether the advantage is a
robust representational property (promote/generalize) or a coverage artifact of the single
training density (do not over-claim). The sparse-side phantom-turning check is the way to
be informatively wrong.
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


def _arm_dir(eval_dir, seed, arm, dn):
    p = os.path.join(eval_dir, f"seed_{seed}", arm, "density", f"intensity_{dn}")
    return p if os.path.isdir(p) else os.path.join(eval_dir, arm, "density", f"intensity_{dn}")


def _classify(tr, stg, ob, contact):
    out = []
    for i in range(len(stg)):
        if stg[i] < 3000:
            out.append("s"); continue
        out.append("c" if _mindist(tr[i][:3000], ob[i]).min() < contact else "t")
    return np.array(out)


def _cell(eval_dir, seeds, arm, dn, ch, scale, commit, cap, contact, W):
    allact = []; pes = []; coll_hedge = []; coll_lag = []
    for seed in seeds:
        d = _arm_dir(eval_dir, seed, arm, dn)
        tr = np.load(d + "/trajectories.npy")[:, :3000, :]
        ac = np.abs(np.load(d + "/commands.npy")[:, :, ch] / scale)
        ob = np.load(d + "/obstacle_positions.npy")
        stg = np.load(d + "/steps_to_goal.npy").astype(int)
        pes.append(json.load(open(d + "/metrics.json"))["metrics"]["path_efficiency"]["mean"])
        out = _classify(tr, stg, ob, contact)
        for i in range(len(stg)):
            n = stg[i] if stg[i] < 3000 else 3000
            allact.append(ac[i][:n])
            if out[i] == "c":
                a = _active(ob[i])
                if len(a) == 0 or n < 5:
                    continue
                ds = _mindist(tr[i][:n], a); tstar = int(np.argmin(ds)); t0 = max(0, tstar - W)
                seg = ac[i][t0:tstar + 1]
                if len(seg) < 5:
                    continue
                coll_hedge.append(float(((seg >= 0.1) & (seg < commit)).mean()))
                idx = np.where(seg >= commit)[0]
                if len(idx):
                    coll_lag.append(int(np.argmax(seg) - idx[0]))
    v = np.concatenate(allact)
    return dict(at_cap=float((v >= cap).mean()), hedge=float(((v >= 0.1) & (v < commit)).mean()),
                mean=float(v.mean()), path_eff=float(np.mean(pes)),
                coll_hedge=(float(np.mean(coll_hedge)) if coll_hedge else None),
                coll_lag=(float(np.median(coll_lag)) if coll_lag else None), n_coll=len(coll_hedge))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--arm-a", default="categorical", help="decisive candidate arm")
    ap.add_argument("--arm-b", default="mse", help="baseline arm")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--densities", default="0_01,0_02,0_04,0_08,0_12,0_16")
    ap.add_argument("--action-channel", type=int, default=2)
    ap.add_argument("--action-scale", type=float, default=1.2)
    ap.add_argument("--commit", type=float, default=0.4)
    ap.add_argument("--cap", type=float, default=0.70)
    ap.add_argument("--contact-dist", type=float, default=0.62)
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--train-density", type=float, default=0.04)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    seeds = [s.strip() for s in a.seeds.split(",") if s.strip()]
    dens = [d.strip() for d in a.densities.split(",") if d.strip()]

    table = {"arm_a": {}, "arm_b": {}}
    for arm, tag in ((a.arm_a, "arm_a"), (a.arm_b, "arm_b")):
        for dn in dens:
            table[tag][dn] = _cell(a.eval_dir, seeds, arm, dn, a.action_channel, a.action_scale,
                                   a.commit, a.cap, a.contact_dist, a.window)

    def _dv(dn):
        return float(dn.replace("_", "."))
    sorted_dn = sorted(dens, key=_dv)
    sparse = [dn for dn in sorted_dn if _dv(dn) <= a.train_density]
    dense = [dn for dn in sorted_dn if _dv(dn) >= a.train_density]
    sparse_pe = [(dn, table["arm_a"][dn]["path_eff"] - table["arm_b"][dn]["path_eff"]) for dn in sparse]
    dense_hedge = [(dn, table["arm_b"][dn]["coll_hedge"]) for dn in dense]
    sparsest_dn = sorted_dn[0]
    falsifier = dict(
        sparse_phantom_turning=dict(
            arm_a_minus_b_path_eff=sparse_pe,
            arm_a_atcap_at_sparsest=table["arm_a"][sparsest_dn]["at_cap"],
            note="negative path_eff delta at sparse densities => honest phantom-turning cost of the decisive arm"),
        dense_causal_hedging=dict(
            baseline_collision_hedge_by_density=dense_hedge,
            note="rising hedge-preceded-collision occupancy => losing arm's OOD-dense collisions are causally mode-averaging"),
        density_invariance=dict(
            arm_a_lag_by_density=[(dn, table["arm_a"][dn]["coll_lag"]) for dn in sorted_dn],
            arm_b_lag_by_density=[(dn, table["arm_b"][dn]["coll_lag"]) for dn in sorted_dn],
            arm_a_atcap_by_density=[(dn, table["arm_a"][dn]["at_cap"]) for dn in sorted_dn],
            arm_b_atcap_by_density=[(dn, table["arm_b"][dn]["at_cap"]) for dn in sorted_dn]))
    res = dict(config=vars(a), per_density=table, falsifier=falsifier)
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))

    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        xs = [_dv(dn) for dn in sorted_dn]
        fig, ax = plt.subplots(2, 2, figsize=(10, 6), dpi=100)

        def ser(tag, key):
            return [table[tag][dn][key] for dn in sorted_dn]
        for tag, name, c in (("arm_a", a.arm_a, "C0"), ("arm_b", a.arm_b, "C1")):
            ax[0, 0].plot(xs, [100 * x for x in ser(tag, "at_cap")], "o-", color=c, label=name)
            ax[0, 1].plot(xs, [100 * x for x in ser(tag, "hedge")], "o-", color=c, label=name)
            ax[1, 0].plot(xs, ser(tag, "path_eff"), "o-", color=c, label=name)
            ax[1, 1].plot(xs, [100 * (x or np.nan) for x in ser(tag, "coll_hedge")], "o-", color=c, label=name)
        ax[0, 0].set_title("at-cap fraction vs density"); ax[0, 1].set_title("hedge dead-zone occupancy")
        ax[1, 0].set_title("path efficiency (higher=better)"); ax[1, 1].set_title("collision approaches: % in hedge dead-zone")
        for x in ax.flat:
            x.set_xlabel("density"); x.legend(); x.axvline(a.train_density, ls=":", color="gray", alpha=0.6)
        fig.tight_layout(); fig.savefig(a.plot); print("saved plot:", a.plot)


if __name__ == "__main__":
    sys.exit(main())
