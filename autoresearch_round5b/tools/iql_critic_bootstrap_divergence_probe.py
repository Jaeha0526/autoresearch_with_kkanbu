#!/usr/bin/env python3
"""iql_critic_bootstrap_divergence_probe.py

Offline-RL (IQL/AWR/CQL) CRITIC/VALUE-side bootstrap-divergence gate.

PURPOSE
  Complements actor_val_divergence_checkpoint_probe.py (which gates the ACTOR's val loss /
  checkpoint selection) by gating the CRITIC. Detects a Q-value bootstrap runaway:
  q_mean/v_mean leaving a physical band, sign-flipping, lurching between adjacent eval
  points, and a TD-fit (val_q_loss) that spikes instead of settling. Emits a per-seed
  CRITIC-DIVERGED verdict and a one-line CRITIC-side-vs-ACTOR-side attribution. Built for
  offline_rl-B2, where an actor-only stabilization package (dropout/wd/LR-drop on the policy)
  failed because the divergence was entirely in the under-protected [256,256,256] value net
  (LR 3e-4, no grad-clip, no dropout): q_mean reached 254 (|q|max 441), val_q_loss spiked to
  1074, and the blowup was universal across B1's three seeds + B2.

INPUT  (per seed, the IQL run dir produced by the offline_rl trainer)
  <run>/training_progress.json   curves incl. 'step', 'q_mean', 'v_mean', 'val_q_loss'
                                 (optional 'val_loss_smooth' for the actor cross-check)

OUTPUT
  Printed table + JSON: per seed |q_mean|max, post-warmup sign-flip count, max step-to-step
  |Δq_mean|, max val_q_loss, final q_mean, and a CRITIC-DIVERGED flag. A run is flagged
  CRITIC-DIVERGED if |q_mean|max exceeds --physical-band OR it sign-flips post-warmup OR
  max val_q_loss exceeds --td-spike. Distinguishes a high-but-STABLE critic (0 sign-flips,
  low TD-spike — may still yield a usable transient actor checkpoint) from a THRASHING critic.

USAGE
  python iql_critic_bootstrap_divergence_probe.py \
      --train-glob '/.../offline_rl/B2/training/seed_{seed}/iql_*' \
      --seeds 1,2,3 --physical-band 30 --warmup-step 10000 --td-spike 200 \
      --output critic_div.json --plot critic_div.png

APPLICABLE WHEN
  Diagnosing WHY an offline_rl (IQL/AWR/CQL) run failed to converge or produced a flat/
  diverged-band composite, and you need to attribute it to the CRITIC (value bootstrap)
  vs the ACTOR. Run it alongside actor_val_divergence_checkpoint_probe.py: if the critic
  is flagged DIVERGED, actor-side regularization will not help — the fix is value-side
  (critic LR drop, Q/V gradient clip, slower target/Polyak, CQL conservatism, or a
  narrower/attention-regularized value net). Also the re-convergence gate after any
  value-side fix. Schema: offline_rl IQL training_progress.json. CPU-only, seconds.
"""
import argparse, glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_prog(template, seed):
    pat = template.replace("{seed}", str(seed))
    hits = sorted(glob.glob(f"{pat}/training_progress.json") if not pat.endswith(".json") else glob.glob(pat))
    if not hits:
        hits = sorted(glob.glob(f"{pat}/training_progress.json"))
    if not hits:
        raise FileNotFoundError(f"no training_progress.json under {pat}")
    return json.load(open(hits[0]))


def analyze(d, physical_band, warmup_step, td_spike):
    st, qm = d["step"], d["q_mean"]
    vq = d.get("val_q_loss", [0.0] * len(st))
    idx = [i for i in range(len(st)) if st[i] >= warmup_step] or list(range(len(st)))
    q = [qm[i] for i in idx]
    flips = sum(1 for i in range(1, len(q)) if (q[i] > 0) != (q[i - 1] > 0))
    dq = max((abs(q[i] - q[i - 1]) for i in range(1, len(q))), default=0.0)
    qmax = max(abs(x) for x in q)
    vqmax = max(vq[i] for i in idx)
    diverged = (qmax > physical_band) or (flips > 0) or (vqmax > td_spike)
    thrashing = flips > 0 or vqmax > td_spike  # vs high-but-stable
    return dict(q_abs_max=qmax, sign_flips=flips, max_dq=dq, max_val_q_loss=vqmax,
                q_final=qm[-1], critic_diverged=bool(diverged), thrashing=bool(thrashing))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-glob", required=True, help="run-dir glob template with {seed}")
    ap.add_argument("--seeds", required=True, help="comma-separated seeds")
    ap.add_argument("--physical-band", type=float, default=30.0, help="|q_mean| above this = suspect")
    ap.add_argument("--warmup-step", type=int, default=10000, help="ignore steps below this")
    ap.add_argument("--td-spike", type=float, default=200.0, help="val_q_loss above this = unstable critic")
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]

    res = {}
    print(f"{'seed':>5} {'|q|max':>8} {'flips':>6} {'max|Δq|':>9} {'maxTDloss':>10} {'q_final':>9}  verdict")
    fig = None
    if a.plot:
        fig, ax = plt.subplots(figsize=(10, 6), dpi=100)
    for s in seeds:
        d = load_prog(a.train_glob, s)
        r = analyze(d, a.physical_band, a.warmup_step, a.td_spike)
        res[str(s)] = r
        verdict = ("CRITIC-DIVERGED/THRASHING" if r["thrashing"] else
                   ("CRITIC-DIVERGED/high-stable" if r["critic_diverged"] else "ok"))
        print(f"{s:>5} {r['q_abs_max']:8.1f} {r['sign_flips']:6d} {r['max_dq']:9.1f} "
              f"{r['max_val_q_loss']:10.1f} {r['q_final']:9.1f}  {verdict}")
        if fig:
            ax.plot([x / 1000 for x in d["step"]], d["q_mean"], label=f"seed {s}")
    n_div = sum(1 for r in res.values() if r["critic_diverged"])
    summary = dict(physical_band=a.physical_band, td_spike=a.td_spike, warmup_step=a.warmup_step,
                   n_seeds=len(seeds), n_critic_diverged=n_div, per_seed=res)
    print(f"\n{n_div}/{len(seeds)} seeds CRITIC-DIVERGED. "
          f"{'=> value-side fix needed; actor-side regularization will NOT help.' if n_div else '=> critic bounded.'}")
    json.dump(summary, open(a.output, "w"), indent=2)
    print("wrote", a.output)
    if fig:
        ax.axhspan(-a.physical_band, a.physical_band, color="green", alpha=0.12, label="physical band")
        ax.set_xlabel("step (k)"); ax.set_ylabel("q_mean"); ax.set_title("IQL critic q_mean (divergence gate)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3); plt.tight_layout(); plt.savefig(a.plot)
        print("wrote", a.plot)


if __name__ == "__main__":
    main()
