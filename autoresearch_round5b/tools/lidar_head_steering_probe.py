"""Mechanism probe for a trained non-pooling LIDAR control student (d08/d09 family):
architecture_type in {'lidar_attention' (LIDARAttentionControlNetwork),
'lidar_circular_cnn' (LIDARCircularCNNControlNetwork)}.

Both heads expose a 64-D UNPOOLED per-beam channel at the SAME fused offset
[goal_hidden[-1]+lidar_hidden : +num_beams] (attention weights / circular-conv
profile), so probes A/B/C/D are head-agnostic and the SAME tool compares them
directly. Promoted from d08-B2; extended to lidar_circular_cnn in the d08-B3
necessity ablation (it showed the circular CNN's per-beam channel is angularly
uninformative, corr 0.05 vs attention's 0.83, and proximity-scaling is absent,
near/far 2.5x vs 254x -> global attention mixing is load-bearing).

Promoted from the d08-B2 mechanism analysis. Where the d08-family pool probe
(`pointnet_head_density_sensitivity_probe.py`) tests a set-pool head, and
`jacobian_sensitivity_by_region.py` gives a FULL-action region Jacobian, this tool
targets the three things that distinguished the WINNING attention head from the
falsified pool, decomposed by ACTION CHANNEL:

  A) Attention-weight angular profile: extracts the 64 per-beam sigmoid attention
     weights (the unpooled slice the head hands to the core MLP) and reports whether
     they concentrate on NEAR/occupied beams or FAR/free beams (corr(attn, range),
     attn on near vs far proximity ranks). NOTE the learned POLARITY can be
     seed-dependent (attend-obstacle vs attend-free) and BOTH can generalize OOD —
     what matters is that the per-beam structure is preserved (non-uniform), not the sign.
  B) Per-OUTPUT region Jacobian: ||d(vx|vy|vyaw)/d(region)||_F split goal/lidar/prevact,
     to see WHICH action channel LIDAR drives (on the d08-B2 winner: yaw, not speed).
  C) Proximity-scaled steering: LIDAR->vyaw and LIDAR->vx Jacobian binned by nearest-
     obstacle proximity. A steep RISE as obstacles approach = angular-resolution-
     preserving, proximity-scaled steering (the equivariance signature the pool lacked).
  D) Synthetic speed probe: head-on approach (vx vs front range) + clutter saturation
     (vx vs 0..32 added obstacles). A FLAT vx = speed-blind (the BC constant-speed-expert
     regime; on d08-B2 vx was pinned ~0.75 in every seed -> speed-caution is NOT the
     OOD mechanism). Synthetic single-beam scans are OOD vs trained clutter; trust the
     real-obs probes (A/B/C) over the synthetic vx scan.

Restore: CPU partial-restore of a GPU-saved Orbax checkpoint (params subtree only),
matching `jacobian_sensitivity_by_region.py`. BC checkpoints carry no normalizer ->
identity norm -> raw lidar (1.0 = clear, small = obstacle close). CPU-only.

Input:  --checkpoint <.../checkpoints/best> (with best_info.json)
        --demo <demos.hdf5> (observations (N,obs_dim))
        --output <out.json> [--num-samples 600] [--num-lidar 64] [--seed 0]
Output (JSON): per-probe metrics A/B/C/D.

Applicable when: explaining at the architecture level HOW a lidar_attention control
student handles obstacle-density generalization — is it speed-caution, steering, or
goal-dominated, and is the per-beam angular structure preserved & proximity-scaled?
For other heads (pointnet_set, circular_cnn) the ideas port but the forward / attention
slice must be re-implemented.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp


def build(info, G, NB):
    """Build the control net + feature extractor for the head named in best_info.

    Supports both d08-family non-pooling heads that expose a 64-D UNPOOLED per-beam
    slot in the fused vector at the SAME offset [goal_hidden[-1]+lidar_hidden :
    +num_beams]:
      - lidar_attention            -> LIDARAttention* (per-beam = sigmoid attention weights)
      - lidar_circular_cnn         -> LIDARCircularCNN* (per-beam = sigmoid circular-conv profile)
      - lidar_dilated_circular_cnn -> LIDARDilatedCircularCNN* (d08-B4 WaveNet-dilated GLOBAL RF=127)
    Probes A/B/C/D are head-agnostic because the fused layout is byte-identical.
    """
    arch = info.get("architecture_type", "lidar_attention")
    common = dict(goal_dim=G, num_lidar_beams=NB,
                  goal_hidden_sizes=tuple(info["goal_hidden_sizes"]),
                  lidar_hidden_size=info["lidar_hidden_size"],
                  action_history_dim=int(info["action_history_dim"]))
    fus = tuple(info["fusion_hidden_sizes"])
    asz = int(info.get("action_size", 3))
    if arch == "lidar_attention":
        from navigation.networks.student_policy_network import (
            LIDARAttentionControlNetwork, LIDARAttentionFeatureExtractor)
        kw = dict(num_attention_heads=info["num_attention_heads"], **common)
        net = LIDARAttentionControlNetwork(
            fusion_hidden_sizes=fus, action_size=asz, scale_outputs=True, **kw)
        fe = LIDARAttentionFeatureExtractor(name="feature_extractor", **kw)
        return net, fe
    if arch == "lidar_circular_cnn":
        from navigation.networks.student_policy_network import (
            LIDARCircularCNNControlNetwork, LIDARCircularCNNFeatureExtractor)
        # conv_features/kernel_size/num_conv_layers use class defaults (64/5/2) =
        # the d08-B3 card spec; best_info does not record them.
        net = LIDARCircularCNNControlNetwork(
            fusion_hidden_sizes=fus, action_size=asz, scale_outputs=True, **common)
        fe = LIDARCircularCNNFeatureExtractor(name="feature_extractor", **common)
        return net, fe
    if arch == "lidar_dilated_circular_cnn":
        # d08-B4: WaveNet-dilated full-ring circular CNN (GLOBAL RF=127).
        # class defaults conv_features=32/kernel=3/dilations={1,2,4,8,16,32}
        # match the trained net (best_info does not record them; per d08-B4 build_notes).
        from navigation.networks.student_policy_network import (
            LIDARDilatedCircularCNNControlNetwork,
            LIDARDilatedCircularCNNFeatureExtractor)
        net = LIDARDilatedCircularCNNControlNetwork(
            fusion_hidden_sizes=fus, action_size=asz, scale_outputs=True, **common)
        fe = LIDARDilatedCircularCNNFeatureExtractor(name="feature_extractor", **common)
        return net, fe
    raise NotImplementedError(
        f"architecture_type={arch!r} not supported; this probe handles "
        "'lidar_attention', 'lidar_circular_cnn', and 'lidar_dilated_circular_cnn' "
        "control students.")


def restore(ckpt, net, obs_dim):
    tree = net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))
    item = {"params": tree}
    sh = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(lambda x: ocp.ArrayRestoreArgs(sharding=sh, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt, args=ocp.args.PyTreeRestore(item=item, restore_args=ra, partial_restore=True))["params"]


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-samples", type=int, default=600)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    G, NB = a.goal_dim, a.num_lidar

    info = json.load(open(os.path.join(a.checkpoint, "best_info.json")))
    obs_dim = int(info["obs_dim"])
    net, fe = build(info, G, NB)
    params = restore(a.checkpoint, net, obs_dim)
    fe_params = {"params": params["params"]["feature_extractor"]}
    alo = info["goal_hidden_sizes"][-1] + info["lidar_hidden_size"]
    ahi = alo + NB

    rng = np.random.RandomState(a.seed)
    with h5py.File(a.demo, "r") as f:
        Ntot = f["observations"].shape[0]
        idx = np.sort(rng.choice(Ntot, min(a.num_samples, Ntot), replace=False))
        obs = f["observations"][idx].astype(np.float32)
    raw = obs[:, G:G + NB]
    rank = np.argsort(np.argsort(raw, 1), 1)
    min_beam = raw.min(1)

    # A) attention-weight angular profile
    fused = np.asarray(fe.apply(fe_params, jnp.asarray(obs)))
    attn = fused[:, alo:ahi]
    corrs = [np.corrcoef(attn[i], raw[i])[0, 1] for i in range(len(obs))
             if raw[i].std() > 1e-6 and attn[i].std() > 1e-6]
    attn_near = np.array([attn[r][rank[r] < 4].mean() for r in range(len(obs))])
    attn_far = np.array([attn[r][rank[r] >= NB - 4].mean() for r in range(len(obs))])
    A = dict(attn_range_corr_mean=round(float(np.mean(corrs)), 4),
             frac_rows_neg_corr=round(float(np.mean(np.array(corrs) < 0)), 3),
             mean_attn_near4=round(float(attn_near.mean()), 4),
             mean_attn_far4=round(float(attn_far.mean()), 4),
             attn_global_mean=round(float(attn.mean()), 4),
             attn_global_std=round(float(attn.std()), 4),
             polarity="attend_occupied" if np.mean(corrs) < 0 else "attend_free")

    # B) per-output region Jacobian
    fwd_1 = lambda o: net.apply(params, o[None])[0]
    jac = np.asarray(jax.vmap(jax.jacrev(fwd_1))(jnp.asarray(obs)))  # (N,3,obs_dim)
    REG = {"goal": (0, G), "lidar": (G, G + NB), "prevact": (G + NB, obs_dim)}
    names = ["vx", "vy", "vyaw"]
    B = {}
    for o in range(jac.shape[1]):
        reg = {r: round(float(np.sqrt((jac[:, o, lo:hi] ** 2).sum(1).mean())), 5)
               for r, (lo, hi) in REG.items()}
        tot = sum(v ** 2 for v in reg.values()) or 1.0
        B[names[o] if o < 3 else f"out{o}"] = dict(fro=reg, lidar_share=round(reg["lidar"] ** 2 / tot, 4))

    # C) proximity-scaled steering
    lo_l, hi_l = REG["lidar"]
    yaw_idx = 2 if jac.shape[1] > 2 else jac.shape[1] - 1
    lyaw = np.sqrt((jac[:, yaw_idx, lo_l:hi_l] ** 2).sum(1))
    lvx = np.sqrt((jac[:, 0, lo_l:hi_l] ** 2).sum(1))
    qs = np.quantile(min_beam, np.linspace(0, 1, 6))
    pbins = []
    for i in range(5):
        m = (min_beam >= qs[i]) & ((min_beam <= qs[i + 1]) if i == 4 else (min_beam < qs[i + 1]))
        if m.sum() == 0:
            continue
        pbins.append(dict(min_beam=[round(float(qs[i]), 3), round(float(qs[i + 1]), 3)],
                          n=int(m.sum()),
                          lidar_yaw_jac=round(float(lyaw[m].mean()), 5),
                          lidar_vx_jac=round(float(lvx[m].mean()), 5)))
    near = pbins[0]["lidar_yaw_jac"] if pbins else float("nan")
    far = pbins[-1]["lidar_yaw_jac"] if pbins else float("nan")
    C = dict(proximity_bins=pbins,
             corr_proximity_vs_lidar_yaw_jac=round(float(np.corrcoef(min_beam, lyaw)[0, 1]), 4),
             near_over_far_yaw_ratio=round(near / max(far, 1e-9), 1))

    # D) synthetic speed probe
    base = np.median(obs, 0).astype(np.float32)

    def scan(front, nex, exr=0.30):
        L = np.ones(NB, np.float32); L[0] = front
        if nex > 0:
            stp = max(1, NB // (nex + 1))
            for i in range(1, nex + 1):
                j = (i * stp) % NB; L[j] = min(L[j], exr)
        o = base.copy(); o[G:G + NB] = L; return o

    def vx(o):
        return float(np.asarray(net.apply(params, jnp.asarray(o)))[0])

    approach = {f"{fr:.2f}": round(vx(scan(fr, 0)), 4) for fr in [1.0, 0.6, 0.4, 0.25, 0.15, 0.08]}
    clutter = {str(ne): round(vx(scan(0.30, ne)), 4) for ne in [0, 2, 4, 8, 16, 32]}
    D = dict(approach_vx=approach, approach_drop=round(approach["1.00"] - approach["0.08"], 4),
             clutter_vx=clutter, clutter_delta_0_to_32=round(clutter["32"] - clutter["0"], 4),
             speed_blind=bool(abs(approach["1.00"] - approach["0.08"]) < 0.02
                              and abs(clutter["32"] - clutter["0"]) < 0.02))

    out = dict(checkpoint=a.checkpoint, best_step=info.get("step"), val_loss=info.get("val_loss"),
               n_samples=int(len(obs)),
               A_attention_profile=A, B_per_output_region_jac=B,
               C_proximity_steering=C, D_synthetic_speed=D)
    print(json.dumps(out, indent=2))
    json.dump(out, open(a.output, "w"), indent=2)
    print("wrote", a.output)


if __name__ == "__main__":
    main()
