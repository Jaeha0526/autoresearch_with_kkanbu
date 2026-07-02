"""Structured-oscillator-vs-damped-tracker detector for a navigation control student.

Promoted from d09-B4 mechanism analysis (turn 2). Paradigm-agnostic lever: answers
"is this control policy a STRUCTURED OSCILLATOR (underdamped limit cycle) or a damped
tracker?" at the states the policy ACTUALLY visits — not on the demo manifold.

Method: reconstruct the faithful 75D observation at eval-visited states (LIDAR re-raycast
from saved rollout arrays + finite-diff heading + recorded action history), optionally
CONDITIONED on failing/timeout episodes (where a limit cycle, if any, lives — pooling over
all episodes washes it out). Then build the reduced closed-loop transition Jacobian of the
feedback channel z = [external_driver (e.g. heading-error obs dim), x0,x1,x2 (the chosen
output's action-history slots, oldest..recent)]:
    e'   = e - alpha * c           # external-driver integrator (alpha estimated empirically)
    x0'=x1 ; x1'=x2 ; x2'=c        # action-history roll (most-recent <- new command)
    c    = policy_output(obs)      # the chosen output dim, linearized via input-Jacobian
with the policy partials k_e=d c/d obs[driver_idx] and g0/g1/g2=d c/d obs[hist_slots].
Per-state eigenvalues of the 4x4 map -> dominant |lambda|, fraction COMPLEX (oscillatory
pair), fraction |lambda|>=1. A complex pair with |lambda| near/above 1 in arm A but not arm
B = a structured underdamped oscillator (limit cycle). A purely real dominant eigenvalue <1
(or ~1 with collapsed restoring gain) = a damped / uncontrolled tracker, NOT an oscillator.

Default channel = yaw: output_dim=2 (vyaw), driver_idx=1 (heading-to-goal obs), history-vyaw
slots = [68,71,74] for the V5 75D obs (k=3). Override via flags for other channels/obs layouts.

INPUT:
  --checkpoint  checkpoints/best (or any step dir) of a lidar_attention control student.
  --eval-dir    intensity_X dir with trajectories.npy / commands.npy / obstacle_positions.npy
                / goal_positions.npy / steps_to_goal.npy.
  --output      JSON path.
OUTPUT (JSON): n_states, n_timeout_episodes, empirical alpha, mean policy partials
  (k_e / g_recent), dom_mag mean/p90, frac_complex, frac_dom_ge_1, frac_complex_and_ge_0p9.

Usage:
  PYTHONPATH=<repo>/src:<round>/tools python <round>/tools/closed_loop_transition_jacobian_oscillation.py \
    --checkpoint <.../checkpoints/best> --eval-dir <.../intensity_0_01> --output out.json \
    [--condition timeout] [--num-samples 400] [--output-dim 2] [--driver-idx 1] \
    [--hist-slots 68,71,74] [--ref-dist 15.0]

Applicable when: testing whether a closed-loop control policy self-oscillates (limit cycle)
vs settles, at its OWN visited (incl. off-manifold) states; disentangling an oscillation
failure mode from a gain-collapse / loss-of-tracking failure mode. lidar_attention students;
CPU-only.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import sys, json, argparse
import numpy as np
import jax, jax.numpy as jnp

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import jacobian_sensitivity_by_region as jsr

CIRCLE_R = 0.3


def reconstruct_visited(eval_dir, eps, max_per_ep, k_hist, num_lidar, max_range, ref_dist, rng):
    from navigation.utils.lidar_simulation import simulate_lidar_2d_with_obstacles
    traj = np.load(eval_dir + "/trajectories.npy"); obsp = np.load(eval_dir + "/obstacle_positions.npy")
    goals = np.load(eval_dir + "/goal_positions.npy"); cmds = np.load(eval_dir + "/commands.npy")
    s2g = np.load(eval_dir + "/steps_to_goal.npy"); out = []; vyc = []
    for e in eps:
        T = min(int(s2g[e]) if s2g[e] > 0 else cmds.shape[1], cmds.shape[1])
        ts = np.arange(k_hist, max(k_hist + 1, T - 2))
        if len(ts) > max_per_ep: ts = rng.choice(ts, max_per_ep, replace=False)
        op = obsp[e]; N = op.shape[0]
        si = np.tile(np.array([1, 0, 0, CIRCLE_R, CIRCLE_R, CIRCLE_R, CIRCLE_R, 0.4], np.float32), (N, 1))
        ori = np.zeros(N, np.float32); st = np.zeros(N, np.int32)
        for t in ts:
            pos = traj[e, t]; nxt = traj[e, t + 1]; vel = nxt - pos
            h = float(np.arctan2(vel[1], vel[0])) if np.linalg.norm(vel) > 1e-6 else 0.0
            scan = np.asarray(simulate_lidar_2d_with_obstacles(
                robot_pos=jnp.asarray(pos), robot_heading=h, obstacle_positions=jnp.asarray(op),
                obstacle_shape_info=jnp.asarray(si), obstacle_orientations=jnp.asarray(ori),
                obstacle_shape_types=jnp.asarray(st), num_beams=num_lidar, max_range=max_range,
                rng_key=jax.random.PRNGKey(0), room_xdim=30.0, room_ydim=30.0, invert_lidar=False))
            gvec = goals[e] - pos; gd = float(np.clip(np.linalg.norm(gvec) / ref_dist, 0, 1))
            gang = np.arctan2(gvec[1], gvec[0]); nh = ((gang - h + np.pi) / (2 * np.pi) % 1.0) * 2 - 1
            hist = cmds[e, t - k_hist:t].flatten().astype(np.float32)
            out.append(np.concatenate([[gd, nh], scan, hist]).astype(np.float32))
            vyc.append(float(cmds[e, t, 2]))
    return (np.stack(out) if out else np.zeros((0, 75), np.float32)), np.array(vyc)


def estimate_alpha(eval_dir, eps, k_hist):
    traj = np.load(eval_dir + "/trajectories.npy"); goals = np.load(eval_dir + "/goal_positions.npy")
    cmds = np.load(eval_dir + "/commands.npy"); s2g = np.load(eval_dir + "/steps_to_goal.npy")
    de = []; vy = []
    for e in eps:
        T = min(int(s2g[e]) if s2g[e] > 0 else cmds.shape[1], cmds.shape[1]); en = []
        for t in range(k_hist, T - 1):
            pos = traj[e, t]; nxt = traj[e, t + 1]; vel = nxt - pos
            if np.linalg.norm(vel) < 1e-6: en.append(np.nan); continue
            h = float(np.arctan2(vel[1], vel[0])); gvec = goals[e] - pos
            gang = np.arctan2(gvec[1], gvec[0]); en.append(((gang - h + np.pi) / (2 * np.pi) % 1.0) * 2 - 1)
        en = np.array(en)
        for i in range(len(en) - 1):
            d = en[i + 1] - en[i]
            if np.isfinite(d) and abs(d) < 0.5: de.append(d); vy.append(float(cmds[e, k_hist + i, 2]))
    de = np.array(de); vy = np.array(vy)
    if len(vy) < 10 or vy.std() < 1e-6: return float("nan")
    return float(-np.cov(de, vy)[0, 1] / np.var(vy))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--condition", default="timeout", choices=["timeout", "all"])
    ap.add_argument("--num-samples", type=int, default=400)
    ap.add_argument("--max-episodes", type=int, default=12)
    ap.add_argument("--output-dim", type=int, default=2)
    ap.add_argument("--driver-idx", type=int, default=1)
    ap.add_argument("--hist-slots", default="68,71,74")
    ap.add_argument("--k-hist", type=int, default=3)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--ref-dist", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    hist_slots = [int(x) for x in a.hist_slots.split(",")]
    rng = np.random.default_rng(a.seed)

    s2g = np.load(a.eval_dir + "/steps_to_goal.npy"); Tmax = np.load(a.eval_dir + "/commands.npy").shape[1]
    timeout = np.where(s2g >= Tmax - 1)[0]
    eps = (timeout if a.condition == "timeout" and len(timeout) >= 3
           else np.arange(min(20, len(s2g))))
    eps = eps[:a.max_episodes]

    info = json.load(open(os.path.join(a.checkpoint, "best_info.json")))
    net, gd = jsr.build_net(info, a.num_lidar)
    params = jsr.restore_params(a.checkpoint, net, int(info["obs_dim"]))
    obs, _ = reconstruct_visited(a.eval_dir, eps, max(1, a.num_samples // max(1, len(eps))),
                                 a.k_hist, a.num_lidar, a.max_range, a.ref_dist, rng)
    alpha = estimate_alpha(a.eval_dir, eps, a.k_hist)

    fwd = lambda o: net.apply(params, o)
    J = np.asarray(jax.vmap(jax.jacrev(fwd))(jnp.asarray(obs)))  # (N,A,obs)
    od = a.output_dim
    k_e = J[:, od, a.driver_idx]; g = J[:, od, hist_slots]  # (N,), (N,3)
    N = len(k_e); dom = np.zeros(N); is_c = np.zeros(N, bool)
    for i in range(N):
        ke = k_e[i]; g0, g1, g2 = g[i]
        M = np.array([[1 - alpha * ke, -alpha * g0, -alpha * g1, -alpha * g2],
                      [0, 1, 0, 0], [0, 0, 1, 0], [ke, g0, g1, g2]], float)
        ev = np.linalg.eigvals(M); j = int(np.argmax(np.abs(ev)))
        dom[i] = abs(ev[j]); is_c[i] = abs(ev[j].imag) > 1e-6
    res = {"checkpoint": a.checkpoint, "eval_dir": a.eval_dir, "condition": a.condition,
           "n_states": int(N), "n_timeout_episodes": int(len(timeout)), "alpha_emp": alpha,
           "mean_k_e_driver": float(np.mean(k_e)), "mean_g_recent": float(np.mean(g[:, -1])),
           "dom_mag_mean": float(np.nanmean(dom)), "dom_mag_p90": float(np.nanpercentile(dom, 90)),
           "frac_complex": float(np.mean(is_c)), "frac_dom_ge_1": float(np.mean(dom >= 1.0)),
           "frac_complex_and_ge_0p9": float(np.mean(is_c & (dom >= 0.9))),
           "verdict": ("structured_oscillator" if np.mean(is_c & (dom >= 0.9)) > 0.1
                       else "damped_or_uncontrolled_tracker")}
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
