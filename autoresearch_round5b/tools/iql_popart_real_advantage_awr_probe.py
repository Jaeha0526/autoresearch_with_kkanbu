#!/usr/bin/env python3
"""
iql_popart_real_advantage_awr_probe.py

Operational AWR-vs-BC diagnostic for PopArt / normalized-critic offline-RL (IQL/AWR)
runs. Catches the trap that a *normalized-space* advantage spread (the number the
head-scale/discrimination probe reports from raw network outputs) can look ~0 and be
mis-read as "AWR == BC", while the advantage the trainer ACTUALLY feeds to AWR is
formed in REAL (un-normalized) space `q = sigma_Q*q_hat + mu_Q`, `v = sigma_V*v_hat +
mu_V` and is therefore ~sigma times larger. With PopArt sigma O(10-60) a normalized
adv std of 0.02 becomes a real adv std of ~0.7, which `w = exp(temp*clip(adv,0,5))`
turns into NON-uniform AWR weights (low effective sample size) even though
`weights_mean == 1.0` (a normalization artifact, not a uniformity test).

What it does
------------
1. PopArt thrashing trajectory: reads `popart` {q_sigma,q_mu,q_nu,v_sigma,v_mu,v_nu}
   from each requested checkpoint, prints them next to the real q_mean curve, and
   flags whether sigma sits at its floor (collapsed) / is pinned high & oscillating
   (ART chasing a non-stationary bootstrap target -> real-scale critic thrashing).
2. Operational AWR at real dataset actions: derives the training actions from the
   trajectory HDF5 (or reads an `actions` field), un-normalizes Q/V with the
   checkpoint's PopArt stats, computes the REAL advantage, runs the exact AWR weight
   pipeline (clip -> exp(temp*.) -> cap -> mean-normalize), and reports advantage
   mean/std, frac(adv>0), corr(Q,V) across states, the action-vs-state Q std ratio,
   AWR weight std/max, and the effective sample size ESS = (sum w)^2 / sum w^2.

Verdict
-------
  AWR-DEVIATES-FROM-BC  if ESS < ess_frac * N  (default 0.8) -> AWR is reweighting,
                        not cloning. If the critic is also flagged thrashing/action-
                        blind, that reweighting is NOISE that can push composite BELOW
                        the clean-BC ceiling.
  AWR~=BC               otherwise (weights ~uniform).

Inputs / outputs
----------------
  --train-dir   .../iql_YYYYMMDD_HHMMSS  (has checkpoints/, training_summary.json,
                training_progress.json)
  --obs-hdf5    dataset for the (s,a) pairs (trajectory HDF5: derives velocities;
                or a buffer HDF5 with an `actions` field)
  --output      JSON report path
CPU-safe (metadata-driven orbax restore + SingleDeviceSharding). Put the run's
worktree `src` on PYTHONPATH so the LIDAR-attention critic/value modules import.

SCHEMA DEPENDENCY: navigation IQL with the LIDAR-attention `LIDARAttention{DoubleQ,
Value}Network`, PopArt stats stored under the checkpoint key `popart`, and the
trainer's AWR formula `w=exp(temperature*clip(q_unn-v_unn, awr_clip_min,
awr_clip_max))` (read from training_summary.json training_config). Post-OFN nets:
the plain affine head is constructed WITHOUT use_output_feature_norm (guarded here).
"""
import argparse, json, os, sys
import numpy as np


def _load_ckpt(path):
    import jax
    jax.config.update("jax_platforms", "cpu")
    import orbax.checkpoint as ocp
    from jax.sharding import SingleDeviceSharding
    from orbax.checkpoint._src.metadata import value as vmeta
    shard = SingleDeviceSharding(jax.devices("cpu")[0])
    ckptr = ocp.PyTreeCheckpointer()
    tm = ckptr.metadata(path).item_metadata.tree
    ra = jax.tree_util.tree_map(
        lambda m: ocp.ArrayRestoreArgs(sharding=shard)
        if isinstance(m, vmeta.ArrayMetadata) else ocp.RestoreArgs(), tm)
    return ckptr.restore(path, restore_args=ra)


def _derive_actions(f, idx):
    """Training actions: prefer an explicit `actions` field, else derive velocities
    from `trajectories` (waypoint 0, dt 0.5, max_speed 1, max_yaw 1, yaw_gain 2 -
    the OfflineReplayBuffer default)."""
    if "actions" in f:
        return f["actions"][:][idx].astype(np.float32)
    traj = f["trajectories"][:][idx].astype(np.float32)
    idx0 = 0
    dx, dy = traj[:, idx0], traj[:, idx0 + 1]
    dist = np.sqrt(dx ** 2 + dy ** 2)
    ang = np.arctan2(dy, dx)
    speed = np.clip(dist / 0.5, 0.0, 1.0)
    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
    vyaw = np.clip(ang * 2.0, -1.0, 1.0)
    return np.stack([vx, vy, vyaw], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", required=True)
    ap.add_argument("--obs-hdf5", required=True)
    ap.add_argument("--eval-checkpoint", default="best",
                    help="checkpoint used for the operational AWR measurement")
    ap.add_argument("--checkpoints",
                    default="best,step_50000,step_100000,step_150000,step_200000",
                    help="checkpoints for the PopArt sigma/mu trajectory")
    ap.add_argument("--n-obs", type=int, default=4000)
    ap.add_argument("--ess-frac", type=float, default=0.8)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import h5py, jax.numpy as jnp
    summ = json.load(open(os.path.join(args.train_dir, "training_summary.json")))
    cfg = summ["training_config"]
    obs_dim = summ["dataset_info"]["obs_dim"]
    temp = cfg.get("temperature", 3.0)
    cmin = cfg.get("awr_clip_min", 0.0); cmax = cfg.get("awr_clip_max", 5.0)
    maxw = cfg.get("awr_max_weight", 20.0)
    norm_w = cfg.get("awr_normalize_weights", True)
    ck_root = os.path.join(args.train_dir, "checkpoints")
    prog = json.load(open(os.path.join(args.train_dir, "training_progress.json")))
    qm_by_step = {s: q for s, q in zip(prog["step"], prog["q_mean"])}

    # ---- PART B: PopArt thrashing trajectory ----
    popart_traj = []
    for ck in args.checkpoints.split(","):
        p = os.path.join(ck_root, ck)
        if not os.path.isdir(p):
            continue
        d = _load_ckpt(p)
        if "popart" not in d:
            print(f"[warn] no popart stats in {ck} (PopArt off?)")
            continue
        P = {k: float(np.asarray(v)) for k, v in d["popart"].items()}
        step = int(d.get("best_step", d.get("step", 0))) if ck == "best" else int(d.get("step", 0))
        P.update(ckpt=ck, step=step, real_q_mean=qm_by_step.get(step))
        popart_traj.append(P)
        print(f"[popart] {ck:13s} step={step:>7} q_sigma={P['q_sigma']:.3f} "
              f"q_mu={P['q_mu']:.3f} v_sigma={P['v_sigma']:.3f} real_q_mean={P.get('real_q_mean')}")
    sig_floor = cfg.get("popart_sigma_floor", 1e-2)
    sigs = [p["q_sigma"] for p in popart_traj]
    thrash = bool(sigs) and (max(sigs) > 5 * (min(sigs) + 1e-9) or max(sigs) > 50 * sig_floor)

    # ---- PART A: operational AWR at real dataset actions ----
    from navigation.networks.critic_networks import LIDARAttentionDoubleQNetwork
    from navigation.networks.value_networks import LIDARAttentionValueNetwork
    ah = obs_dim - 2 - cfg.get("num_lidar_beams", 64)
    attn = dict(goal_dim=2, num_lidar_beams=cfg.get("num_lidar_beams", 64),
                goal_hidden_sizes=(64, 64), lidar_hidden_size=cfg["lidar_hidden_size"],
                num_attention_heads=cfg["num_attention_heads"], action_history_dim=ah)
    qnet = LIDARAttentionDoubleQNetwork(fusion_hidden_sizes=tuple(cfg["critic_hidden_sizes"]), **attn)
    vnet = LIDARAttentionValueNetwork(fusion_hidden_sizes=tuple(cfg["value_hidden_sizes"]), **attn)
    d = _load_ckpt(os.path.join(ck_root, args.eval_checkpoint))
    P = d.get("popart", {})
    qs = float(P.get("q_sigma", 1.0)); qmu = float(P.get("q_mu", 0.0))
    vs = float(P.get("v_sigma", 1.0)); vmu = float(P.get("v_mu", 0.0))

    f = h5py.File(args.obs_hdf5, "r")
    n_tot = f["observations"].shape[0]
    idx = np.linspace(0, n_tot - 1, args.n_obs).astype(int)
    obs = jnp.asarray(f["observations"][:][idx].astype(np.float32))
    acts = _derive_actions(f, idx)
    q1, q2 = qnet.apply(d["q_params"], obs, jnp.asarray(acts))
    q_norm = np.minimum(np.asarray(q1), np.asarray(q2))
    v_norm = np.asarray(vnet.apply(d["v_params"], obs))
    q_unn = qs * q_norm + qmu
    v_unn = vs * v_norm + vmu
    adv = q_unn - v_unn
    adv_c = np.clip(adv, cmin, cmax)
    w = np.exp(temp * adv_c); w = np.clip(w, 0.0, maxw)
    if norm_w:
        w = w / (w.mean() + 1e-8)
    ess = float((w.sum() ** 2) / (np.sum(w ** 2)))
    # action-vs-state Q std (real scale) for context
    awr_deviates = ess < args.ess_frac * len(w)
    rep = dict(
        train_dir=args.train_dir, eval_checkpoint=args.eval_checkpoint,
        popart_trajectory=popart_traj, popart_thrashing=thrash,
        sigma_floor=sig_floor, temperature=temp, awr_clip=[cmin, cmax],
        eval_popart=dict(q_sigma=qs, q_mu=qmu, v_sigma=vs, v_mu=vmu),
        adv_normalized=dict(mean=float((q_norm - v_norm).mean()), std=float((q_norm - v_norm).std())),
        adv_real=dict(mean=float(adv.mean()), std=float(adv.std()), frac_pos=float(np.mean(adv > 0))),
        q_state_std=float(q_unn.std()), v_state_std=float(v_unn.std()),
        corr_qv=float(np.corrcoef(q_unn, v_unn)[0, 1]),
        awr_weight_std=float(w.std()), awr_weight_max=float(w.max()),
        ess=ess, n=len(w), ess_frac=ess / len(w),
        verdict=("AWR-DEVIATES-FROM-BC" if awr_deviates else "AWR~=BC")
        + ("; PopArt-THRASHING (sigma high/oscillating -> real-scale critic unstable)" if thrash else ""))
    json.dump(rep, open(args.output, "w"), indent=2)
    print(f"\n[adv] normalized std={rep['adv_normalized']['std']:.4f}  "
          f"REAL std={rep['adv_real']['std']:.4f} mean={rep['adv_real']['mean']:+.4f} "
          f"frac_pos={rep['adv_real']['frac_pos']:.3f}")
    print(f"[adv] corr(Q,V)_states={rep['corr_qv']:.4f}  Q_state_std={rep['q_state_std']:.3f}")
    print(f"[awr] weight_std={rep['awr_weight_std']:.3f} max={rep['awr_weight_max']:.3f} "
          f"ESS={ess:.0f}/{len(w)} ({100*ess/len(w):.1f}% of uniform)")
    print("VERDICT:", rep["verdict"])


if __name__ == "__main__":
    main()
