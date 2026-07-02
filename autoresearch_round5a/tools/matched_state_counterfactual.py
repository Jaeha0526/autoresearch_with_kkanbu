"""matched_state_counterfactual.py — separate SELECTION from CONTROL by running two heads on identical states.

THE PROBLEM IT SOLVES: a behavioral difference between two policy arms measured on their OWN free-running
rollouts is selection-confoundable — arm A may simply VISIT harder states than arm B. To convert a
behavioral gap into a mechanistic CONTROL verdict you must score BOTH heads on a COMMON, identical state
set. This tool reconstructs the observation at one arm's logged states, runs BOTH restored heads on those
identical inputs, and compares a per-step behavioral metric (here: avoidance alignment, the commanded
turn-rate vs the nearest-obstacle anti-bearing). If the gap SURVIVES state-matching -> control deficit
(the architecture genuinely behaves worse on identical inputs). If it COLLAPSES -> it was selection.

REQUIRED PRECONDITION — THE VALIDATION GATE (do not trust the verdict without it): for the arm that
GENERATED the logged states, the head's predicted action on the RECONSTRUCTED obs must agree with its
ACTUALLY-EMITTED action (saved in commands.npy). High emitted-vs-predicted agreement => the obs
reconstruction (LIDAR re-raycast, heading, normalization, params) is faithful and the counterfactual is
trustworthy. WITHOUT this gate the tool silently lies (a bad reconstruction makes both heads look wrong).
The reconstruction residual is symmetric across heads, so the RELATIVE set-vs-fix comparison stays fair.

SCOPE: obs reconstruction is V5-LIDAR-specific (base [goal_dist_norm, normalized_heading] + 64-beam
re-raycast via navigation.utils.lidar_simulation; num_beams=64, max_range=10, room 30x60, invert_lidar
=False, no noise; circle obstacles r=0.3). The two head classes are selected by --arch {pointnet,mlp}.
For a different env/obs-contract, port build_obs() and re-validate the gate. Reuse the PATTERN
(reconstruct -> validate -> head-swap on common states), not necessarily the exact geometry.

Input  : eval bundle <eval-root>/seed_<S>/<arm>/density/intensity_<DEN>/{commands,trajectories,
         obstacle_positions,goal_positions}.npy ; checkpoints under <train-root>/seed_<S>/<arm>/bc_training_*/checkpoints/best
Output : JSON per common-state-set (each arm's logged states): validation gate + both heads' alignment
         (overall / clutter-1 / clutter-2+) on the matched states, and the matched SET-minus-FIX gap.

Usage:
  PYTHONPATH=<worktree>/src python matched_state_counterfactual.py \
      --eval-root <.../d06/B1/eval> --train-root <.../d06/B1/training> --seed 1 --den 0_16 \
      --arch-a pointnet --arm-a set_invariant --arch-b mlp --arm-b fixed_vector \
      --src-path <worktree>/src --n-max 3000 --output matched.json

Applicable when: any two-arm architecture/encoder comparison where a behavioral gap (collision rate,
avoidance, braking) is confounded by state-visitation and you must decide control-vs-selection without
retraining (checkpoints are valid). The canonical guard for "is this deficit the architecture or just
which states it sampled?" Promoted from d06-B1 (corrected_turn3_matched_state.py); resolved the
set-invariant pooling OOD-tail deficit as a true cardinality-disambiguation control deficit, not selection.
"""
import os, sys, glob, json, argparse
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

NUM_BEAMS, MAX_RANGE = 64, 10.0
ROOM_X, ROOM_Y = 30.0, 60.0
REF_DIST = 30.0 * (2 ** 0.5)
ROBOT_R, OBST_R = 0.3, 0.3
MOVE_EPS = 1e-3
NEAR_M, CONE, CLUTTER_M = 1.0, np.deg2rad(60.0), 1.5


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _setup(src_path):
    sys.path.insert(0, src_path)
    global jax, jnp, ocp, simulate_lidar_2d_with_obstacles, _NETS
    import jax as _jax, jax.numpy as _jnp, orbax.checkpoint as _ocp
    jax, jnp, ocp = _jax, _jnp, _ocp
    from navigation.utils.lidar_simulation import simulate_lidar_2d_with_obstacles as _sim
    from navigation.networks.student_policy_network import PointNetControlNetwork, StudentPolicyNetwork
    simulate_lidar_2d_with_obstacles = _sim
    _NETS = {
        "pointnet": lambda: PointNetControlNetwork(goal_dim=2, action_size=3, pointnet_feature_dim=128),
        "mlp": lambda: StudentPolicyNetwork(hidden_layer_sizes=(512, 256, 128), action_size=3, scale_outputs=True),
    }


def restore_params(ckpt_dir, net, obs_dim=66):
    item = {"params": net.init(jax.random.PRNGKey(0), jnp.zeros((1, obs_dim)))}
    sh = jax.sharding.SingleDeviceSharding(jax.devices("cpu")[0])
    ra = jax.tree_util.tree_map(lambda x: ocp.ArrayRestoreArgs(sharding=sh, dtype=x.dtype), item)
    return ocp.PyTreeCheckpointer().restore(
        ckpt_dir, args=ocp.args.PyTreeRestore(item=item, restore_args=ra, partial_restore=True))["params"]


def _make_batch_lidar(M):
    shape_info = jnp.zeros((M, 8)).at[:, 3].set(OBST_R)
    orients = jnp.zeros((M,)); stypes = jnp.zeros((M,), dtype=jnp.int32)
    rk = jax.random.PRNGKey(0)

    def one(pos, head, ob):
        return simulate_lidar_2d_with_obstacles(
            robot_pos=pos, robot_heading=head, obstacle_positions=ob, obstacle_shape_info=shape_info,
            obstacle_orientations=orients, obstacle_shape_types=stypes, num_beams=NUM_BEAMS,
            max_range=MAX_RANGE, rng_key=rk, room_xdim=ROOM_X, room_ydim=ROOM_Y)
    return jax.jit(jax.vmap(one))


def collect(cell_dir, den, n_max, seed):
    d = os.path.join(cell_dir, f"intensity_{den}")
    cmd = np.load(os.path.join(d, "commands.npy"))
    traj = np.load(os.path.join(d, "trajectories.npy"))
    obst = np.load(os.path.join(d, "obstacle_positions.npy"))
    gpos = np.load(os.path.join(d, "goal_positions.npy"))
    E, T, _ = cmd.shape
    recs = []
    for e in range(E):
        mv = np.linalg.norm(np.diff(traj[e, :T + 1, :2], axis=0), axis=1)
        live = np.where(mv > MOVE_EPS)[0]
        if len(live) < 2:
            continue
        last = live[-1] + 1
        ob_full = obst[e]; ob = ob_full[np.abs(ob_full).max(1) < 900]
        if len(ob) == 0:
            continue
        p = traj[e, :last, :2]
        dxy = np.diff(traj[e, :last + 1, :2], axis=0)
        theta = np.arctan2(dxy[:, 1], dxy[:, 0])
        vyaw = cmd[e, :last, 2]
        n = min(len(p), len(theta), len(vyaw)); p, theta, vyaw = p[:n], theta[:n], vyaw[:n]
        rel = ob[None] - p[:, None]; dist = np.linalg.norm(rel, axis=2)
        clear = dist - ROBOT_R - OBST_R
        bear = wrap(np.arctan2(rel[:, :, 1], rel[:, :, 0]) - theta[:, None])
        ni = np.argmin(dist, axis=1); rows = np.arange(n)
        nclear, nbear = clear[rows, ni], bear[rows, ni]
        ahead = (nclear < NEAR_M) & (np.abs(nbear) < CONE) & (np.abs(nbear) > 1e-3)
        cnt = ((clear < CLUTTER_M) & (np.abs(bear) < CONE)).sum(1)
        for t in np.where(ahead)[0]:
            recs.append((p[t], theta[t], gpos[e], nbear[t], int(cnt[t]), vyaw[t], ob_full))
    rng = np.random.default_rng(seed)
    if len(recs) > n_max:
        recs = [recs[i] for i in rng.choice(len(recs), n_max, replace=False)]
    return recs


def build_obs(recs):
    pos = np.stack([r[0] for r in recs]).astype(np.float32)
    th = np.array([r[1] for r in recs], dtype=np.float32)
    obb = np.stack([r[6] for r in recs]).astype(np.float32)
    lid = np.asarray(_make_batch_lidar(obb.shape[1])(jnp.asarray(pos), jnp.asarray(th), jnp.asarray(obb)))
    obs = np.zeros((len(recs), 66), dtype=np.float32)
    gp = np.stack([r[2] for r in recs]).astype(np.float32); gvec = gp - pos
    obs[:, 0] = np.clip(np.linalg.norm(gvec, axis=1) / REF_DIST, 0.0, 1.0)
    gang = np.arctan2(gvec[:, 1], gvec[:, 0]) - th
    obs[:, 1] = ((gang + np.pi) % (2 * np.pi)) / (2 * np.pi) * 2.0 - 1.0
    obs[:, 2:66] = lid
    return obs


def predict_vyaw(net, p, obs):
    out = [np.asarray(net.apply(p, jnp.asarray(obs[i:i+8192]))) for i in range(0, len(obs), 8192)]
    return np.concatenate(out)[:, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--src-path", required=True, help="worktree/src holding the build's network classes")
    ap.add_argument("--seed", default="1")
    ap.add_argument("--den", default="0_16")
    ap.add_argument("--arch-a", default="pointnet"); ap.add_argument("--arm-a", default="set_invariant")
    ap.add_argument("--arch-b", default="mlp"); ap.add_argument("--arm-b", default="fixed_vector")
    ap.add_argument("--n-max", type=int, default=3000)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    _setup(a.src_path)
    net_a, net_b = _NETS[a.arch_a](), _NETS[a.arch_b]()
    ck_a = glob.glob(f"{a.train_root}/seed_{a.seed}/{a.arm_a}/bc_training_*/checkpoints/best")[0]
    ck_b = glob.glob(f"{a.train_root}/seed_{a.seed}/{a.arm_b}/bc_training_*/checkpoints/best")[0]
    p_a, p_b = restore_params(ck_a, net_a), restore_params(ck_b, net_b)
    res = {}
    for gen_arm in (a.arm_a, a.arm_b):
        recs = collect(f"{a.eval_root}/seed_{a.seed}/{gen_arm}/density", a.den, a.n_max, int(a.seed))
        nbear = np.array([r[3] for r in recs]); clut = np.array([r[4] for r in recs])
        emit = np.array([r[5] for r in recs]); obs = build_obs(recs)
        va = predict_vyaw(net_a, p_a, obs); vb = predict_vyaw(net_b, p_b, obs)
        gen_pred = va if gen_arm == a.arm_a else vb
        c1, c2 = clut <= 1, clut >= 2
        al = lambda v, m: float((-np.sign(nbear[m]) * np.sign(v[m])).mean())
        blk = {
            "common_state_set": f"{gen_arm}-logged d{a.den} ahead-near (n={len(recs)}, clut2+={int(c2.sum())})",
            "VALIDATION_gate": {"corr": float(np.corrcoef(gen_pred, emit)[0, 1]),
                                "sign_agree": float((np.sign(gen_pred) == np.sign(emit)).mean())},
            f"{a.arm_a}_align": {"all": al(va, np.ones_like(c1)), "clut1": al(va, c1), "clut2plus": al(va, c2)},
            f"{a.arm_b}_align": {"all": al(vb, np.ones_like(c1)), "clut1": al(vb, c1), "clut2plus": al(vb, c2)},
        }
        res[gen_arm] = blk
        v = blk["VALIDATION_gate"]
        print(f"\n##### COMMON = {blk['common_state_set']} #####")
        print(f"  VALIDATION ({gen_arm} gen): pred-vs-emitted corr={v['corr']:.3f} sign_agree={v['sign_agree']:.3f}")
        A, B = blk[f"{a.arm_a}_align"], blk[f"{a.arm_b}_align"]
        print(f"  {a.arm_a}: all={A['all']:.3f} clut1={A['clut1']:.3f} clut2+={A['clut2plus']:.3f}")
        print(f"  {a.arm_b}: all={B['all']:.3f} clut1={B['clut1']:.3f} clut2+={B['clut2plus']:.3f}")
        print(f"  >> matched A-minus-B: all={A['all']-B['all']:+.3f} clut2+={A['clut2plus']-B['clut2plus']:+.3f}")
    with open(a.output, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\njson -> {a.output}")


if __name__ == "__main__":
    main()
