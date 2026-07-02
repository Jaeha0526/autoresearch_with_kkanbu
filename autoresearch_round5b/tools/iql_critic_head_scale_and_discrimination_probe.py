#!/usr/bin/env python3
"""
iql_critic_head_scale_and_discrimination_probe.py
=================================================

Parameter-level + function-level mechanism probe for IQL / AWR offline-RL critics.
Complements `iql_critic_bootstrap_divergence_probe.py` (which reads only the
q_mean/val_loss *curves*) by inspecting the saved checkpoint **parameters** and the
critic's **input/output behaviour** on real observations. Built for offline_rl-B3,
which showed the existing bootstrap probe passes a critic that is bounded-but-useless.

It answers two questions the curve-only probe cannot:

  1. WHERE does the value scale live? — across checkpoints it reports the Frobenius
     norm of the `q_out` / `v_out` linear-head kernels vs the upstream fusion-layer
     kernels. When Output-Feature-Norm (OFN, unit-sphere on the penultimate feature)
     is active, |q| is set almost entirely by the head weight-norm; if ‖w_qout‖
     grows ~1:1 with q_mean and never plateaus, gradient clipping is bounding the
     *step* but not the *fixed-point* (the leak is the head).

  2. Is the critic USEFUL? — on a batch of real observations it reports V/Q std
     ACROSS STATES and Q std ACROSS ACTIONS. A critic whose Q std across actions
     is ~0 cannot rank actions, so the AWR advantage is ~0 and the actor degenerates
     to behaviour cloning regardless of how "bounded" the value is. THIS is the
     gate the curve-only probe misses.

Inputs
------
  --train-dir   A single IQL run dir (containing checkpoints/ and
                training_progress.json), OR pass --checkpoints explicitly.
  --checkpoints Comma list of checkpoint subdir names to inspect
                (default: best,step_50000,step_100000,step_150000,step_200000;
                missing ones are skipped).
  --obs-hdf5    HDF5 with an `observations` (N, obs_dim) dataset, for the
                function-level forward pass. If omitted, only the parameter-level
                head-norm table is produced.
  --n-obs       Number of observations to sample (default 2000).
  --output      Path to write the JSON report.

Output (JSON)
-------------
  { "head_scale": [ {ckpt, step, q_mean, w_q1out, w_vout, fus2, ...}, ... ],
    "discrimination": { ckpt: {v_mean, v_std, q_std_across_states,
                               q_std_across_actions, adv_mean, adv_std}, ... },
    "verdict": "..." }

Verdict heuristics
------------------
  - HEAD-LEAK        if ‖w_qout‖ grows monotonically and corr(q_mean, ‖w_qout‖) > 0.7
  - BC-DEGENERATE    if Q std across actions < `--disc-eps` (default 0.05) at the
                     eval/best checkpoint (advantage carries no action information)

Applicable when
---------------
Diagnosing any IQL/AWR offline-RL critic-stabilization experiment (offline_rl B1+):
to localize a value-scale leak to the output head and to check whether a
"converged" critic actually produces an action-discriminating advantage (i.e. can
beat BC) rather than collapsing to a constant. Schema: navigation IQL orbax
checkpoints with `q_params/params/{q1,q2}/q_out`, `v_params/params/v_out`, and a
`LIDARAttention{DoubleQ,Value}Network` whose config is read from the run's
`training_summary.json`. CPU-safe (uses metadata-driven restore_args +
SingleDeviceSharding).
"""
import argparse, json, os, sys
import numpy as np


def _load_ckpt(path):
    import jax
    jax.config.update("jax_platforms", "cpu")
    import orbax.checkpoint as ocp
    from jax.sharding import SingleDeviceSharding
    from orbax.checkpoint._src.metadata import value as vmeta
    import jax as _jax
    shard = SingleDeviceSharding(_jax.devices("cpu")[0])
    ckptr = ocp.PyTreeCheckpointer()
    tm = ckptr.metadata(path).item_metadata.tree
    ra = _jax.tree_util.tree_map(
        lambda m: ocp.ArrayRestoreArgs(sharding=shard)
        if isinstance(m, vmeta.ArrayMetadata) else ocp.RestoreArgs(),
        tm,
    )
    return ckptr.restore(path, restore_args=ra)


def _fro(a):
    return float(np.linalg.norm(np.asarray(a).ravel()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default=None)
    ap.add_argument("--checkpoints",
                    default="best,step_50000,step_100000,step_150000,step_200000")
    ap.add_argument("--obs-hdf5", default=None)
    ap.add_argument("--n-obs", type=int, default=2000)
    ap.add_argument("--disc-eps", type=float, default=0.05)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ckpt_root = os.path.join(args.train_dir, "checkpoints")
    prog_path = os.path.join(args.train_dir, "training_progress.json")
    summ_path = os.path.join(args.train_dir, "training_summary.json")
    qm = {}
    if os.path.exists(prog_path):
        prog = json.load(open(prog_path))
        qm = {s: q for s, q in zip(prog["step"], prog["q_mean"])}

    names = [n for n in args.checkpoints.split(",")
             if os.path.isdir(os.path.join(ckpt_root, n))]

    head_scale = []
    for name in names:
        d = _load_ckpt(os.path.join(ckpt_root, name))
        q1 = d["q_params"]["params"]["q1"]
        v = d["v_params"]["params"]
        # best_info step (best) else parse trailing int
        step = None
        try:
            step = int(name.split("_")[-1])
        except ValueError:
            bi = os.path.join(ckpt_root, name, "best_info.json")
            if os.path.exists(bi):
                step = json.load(open(bi)).get("step")
        row = dict(
            ckpt=name, step=step, q_mean=qm.get(step),
            w_q1out=_fro(q1["q_out"]["kernel"]),
            w_vout=_fro(v["v_out"]["kernel"]),
            fus2=_fro(q1["fusion_2"]["kernel"]) if "fusion_2" in q1 else None,
        )
        head_scale.append(row)
        print(f"[head] {name:14s} step={step} q_mean={row['q_mean']} "
              f"||w_q1out||={row['w_q1out']:.2f} ||w_vout||={row['w_vout']:.2f}")

    verdict = []
    # head-leak verdict
    qs = [r["q_mean"] for r in head_scale if r["q_mean"] is not None]
    ws = [r["w_q1out"] for r in head_scale if r["q_mean"] is not None]
    if len(qs) >= 3:
        corr = float(np.corrcoef(qs, ws)[0, 1])
        mono = all(ws[i] <= ws[i + 1] + 1e-6 for i in range(len(ws) - 1))
        if corr > 0.7 and mono:
            verdict.append(f"HEAD-LEAK (corr q_mean~||w_qout||={corr:.2f}, monotonic)")

    discrimination = {}
    if args.obs_hdf5:
        import h5py, jax.numpy as jnp
        cfg = json.load(open(summ_path))["training_config"]
        from navigation.networks.critic_networks import LIDARAttentionDoubleQNetwork
        from navigation.networks.value_networks import LIDARAttentionValueNetwork
        obs_dim = json.load(open(summ_path))["dataset_info"]["obs_dim"]
        ah = max(0, obs_dim - 2 - cfg.get("num_lidar_beams", 64)) \
            if False else obs_dim - 2 - 64
        attn = dict(goal_dim=2, num_lidar_beams=64, goal_hidden_sizes=(64, 64),
                    lidar_hidden_size=cfg.get("lidar_hidden_size", 64),
                    num_attention_heads=cfg.get("num_attention_heads", 4),
                    action_history_dim=ah)
        ofn = bool(cfg.get("use_critic_output_norm", False))
        qnet = LIDARAttentionDoubleQNetwork(
            fusion_hidden_sizes=tuple(cfg["critic_hidden_sizes"]),
            use_output_feature_norm=ofn, **attn)
        vnet = LIDARAttentionValueNetwork(
            fusion_hidden_sizes=tuple(cfg["value_hidden_sizes"]),
            use_output_feature_norm=ofn, **attn)
        f = h5py.File(args.obs_hdf5, "r")
        n_tot = f["observations"].shape[0]
        idx = np.linspace(0, n_tot - 1, args.n_obs).astype(int)
        obs = jnp.asarray(f["observations"][:][idx])
        ad = cfg["actor_hidden_sizes"]  # unused; action_dim from dataset_info
        action_dim = json.load(open(summ_path))["dataset_info"]["action_dim"]
        acts = {
            "zero": jnp.zeros((args.n_obs, action_dim)),
            "fwd": jnp.tile(jnp.eye(action_dim)[0], (args.n_obs, 1)),
            "rand": jnp.asarray(np.random.RandomState(0)
                                .uniform(-1, 1, (args.n_obs, action_dim))),
        }
        for name in names:
            d = _load_ckpt(os.path.join(ckpt_root, name))
            vvals = np.asarray(vnet.apply(d["v_params"], obs))
            qmins = []
            for a in acts.values():
                q1o, q2o = qnet.apply(d["q_params"], obs, a)
                qmins.append(np.minimum(np.asarray(q1o), np.asarray(q2o)))
            Q = np.stack(qmins, 0)
            adv = Q.min(0) - vvals
            rec = dict(
                v_mean=float(vvals.mean()), v_std=float(vvals.std()),
                q_std_across_states=float(Q.mean(0).std()),
                q_std_across_actions=float(Q.std(0).mean()),
                adv_mean=float(adv.mean()), adv_std=float(adv.std()))
            discrimination[name] = rec
            print(f"[disc] {name:14s} V_std={rec['v_std']:.4f} "
                  f"Q_std_actions={rec['q_std_across_actions']:.4f} "
                  f"adv_std={rec['adv_std']:.4f}")
        eval_ck = "best" if "best" in discrimination else names[0]
        if discrimination.get(eval_ck, {}).get("q_std_across_actions", 1.0) < args.disc_eps:
            verdict.append(
                f"BC-DEGENERATE (Q std across actions "
                f"{discrimination[eval_ck]['q_std_across_actions']:.4f} < {args.disc_eps} "
                f"at '{eval_ck}': advantage carries no action info => AWR == BC)")

    report = dict(train_dir=args.train_dir, head_scale=head_scale,
                  discrimination=discrimination,
                  verdict="; ".join(verdict) if verdict else "no-flag")
    json.dump(report, open(args.output, "w"), indent=2)
    print("VERDICT:", report["verdict"])
    print("wrote", args.output)


if __name__ == "__main__":
    sys.exit(main())
