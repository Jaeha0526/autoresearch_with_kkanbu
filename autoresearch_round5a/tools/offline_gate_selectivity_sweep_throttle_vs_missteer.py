#!/usr/bin/env python3
"""offline_gate_selectivity_sweep_throttle_vs_missteer.py

Mechanism separator for an INFERENCE-TIME OUTPUT FILTER whose selectivity is a
single scalar threshold (e.g. a collision-cone inverse-TTC gate tau). It exercises
the ACTUAL filter function offline over a SWEEP of the threshold and, for each
value, co-reports the three quantities that discriminate the two ways such a filter
can fail:

  * FIRING FREQUENCY (duty cycle): fraction of representative states in which the
    filter fires. If the filter carries a per-step rate-cap (decel-cap), firing
    frequency == the rate-limiter's duty cycle. A LOW threshold that fires on
    almost every step means an ALWAYS-ON rate limiter that THROTTLES the policy's
    reactive steering (over-firing catastrophe) even with zero command rotation.
  * COMMAND DEFLECTION ANGLE (raw -> filtered): tests the competing "MIS-STEER by
    rotation" hypothesis. If deflection stays small while firing frequency
    explodes, the failure is throttle, NOT rotation.
  * IN-CONE / GATE-ACTIVE COUNT: corroborates that the firing-frequency change is
    driven by the gate opening up, not an artifact.

Distinct from offline_gate_firing_reconstruction.py and
deployed_speed_by_inverse_ttc_gate_firing.py, which both evaluate at a FIXED
threshold from logged geometry. This tool SWEEPS the threshold and runs the real
filter callable, producing the throttle-vs-missteer separation curve. Optionally,
from a logged eval bundle, it reports the raw policy's per-step command-change
DEMAND vs the filter's decel-cap (how disruptive an always-on rate limiter is).

The filter callable is pluggable via a dotted path; default targets the d07
collision-cone filter: navigation.utils.collision_cone_filter.collision_cone_regulate
with signature f(action(3,), obs(75,), threshold, delta_max=..). Representative
LIDAR fields are synthesized at a target obstacle areal density (robot embedded in
a forest) and true 64-beam ranges are raycast; the emitted command is a forward-
steering velocity. NO GPU, NO eval re-run required (jax runs on CPU).

INPUT : --filter-path (dotted callable), --taus (sweep list), --intensity (areal
        obstacle density), optional --eval-dir (a density-sweep dir with
        commands.npy + steps_to_goal.npy) + --decel-cap for the command-demand report.
OUTPUT: --output JSON (per-threshold firing freq / deflection / in-cone) + optional
        --plot PNG (firing frequency + deflection vs threshold).

Applicable when: explaining an INTERIOR optimum / catastrophe in a swept
selectivity scalar of an inference-time output filter — separating "fires too
rarely / under-covers", "fires just right", and "over-fires / rate-limiter
throttle", and falsifying a command-rotation ("mis-steer") explanation.

Usage:
  python offline_gate_selectivity_sweep_throttle_vs_missteer.py \
      --taus 0.5 1.0 1.5 2.5 --intensity 0.16 --output out.json [--plot out.png] \
      [--filter-path navigation.utils.collision_cone_filter.collision_cone_regulate] \
      [--obs-dim 75 --num-beams 64 --goal-dim 2 --max-range 10 --max-vel 1.5 0.8 1.2] \
      [--decel-cap 0.15 --eval-dir <.../density> --density 0.16 --n-fields 3000]
"""
import argparse, importlib, json, os, sys
import numpy as np


def load_callable(dotted):
    mod, _, fn = dotted.rpartition(".")
    sys.path.insert(0, "src")
    return getattr(importlib.import_module(mod), fn)


def raycast(obst, dirs, num_beams, maxr, r=0.3):
    out = np.full(num_beams, maxr)
    for c in obst:
        t = dirs @ c
        perp2 = (c @ c) - t * t
        hit = (t > 0) & (perp2 < r * r)
        d = t - np.sqrt(np.maximum(r * r - perp2, 0.0))
        out = np.where(hit & (d > 0) & (d < out), d, out)
    return out


def make_field(intensity, disk, rmin, rng):
    n = rng.poisson(intensity * np.pi * disk ** 2)
    obst, tries = [], 0
    while len(obst) < n and tries < 10 * n + 50:
        tries += 1
        p = rng.uniform(-disk, disk, size=2)
        if rmin < np.linalg.norm(p) < disk:
            obst.append(p)
    return np.array(obst) if obst else np.zeros((0, 2))


def deflection_deg(a, b):
    if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(
        a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.5])
    ap.add_argument("--intensity", type=float, default=0.16)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plot", default=None)
    ap.add_argument("--filter-path",
                    default="navigation.utils.collision_cone_filter.collision_cone_regulate")
    ap.add_argument("--obs-dim", type=int, default=75)
    ap.add_argument("--num-beams", type=int, default=64)
    ap.add_argument("--goal-dim", type=int, default=2)
    ap.add_argument("--max-range", type=float, default=10.0)
    ap.add_argument("--max-vel", type=float, nargs=3, default=[1.5, 0.8, 1.2])
    ap.add_argument("--decel-cap", type=float, default=0.15)
    ap.add_argument("--n-fields", type=int, default=3000)
    ap.add_argument("--rmin", type=float, default=0.55)
    ap.add_argument("--eval-dir", default=None, help="optional: logged density-sweep dir")
    ap.add_argument("--density", default="0.16")
    a = ap.parse_args()

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax; jax.config.update("jax_platform_name", "cpu")
    import jax.numpy as jnp
    regulate = load_callable(a.filter_path)

    MAXV = np.array(a.max_vel)
    ANG = np.linspace(0.0, 2 * np.pi, a.num_beams, endpoint=False)
    DIRS = np.stack([np.cos(ANG), np.sin(ANG)], axis=-1)
    rng = np.random.default_rng(0)

    NF = a.n_fields
    cmd_dir = rng.uniform(-0.5, 0.5, NF)
    cmd_spd = rng.uniform(1.0, 1.55, NF)
    obs_all, rawv = [], []
    for i in range(NF):
        rngs = raycast(make_field(a.intensity, a.max_range, a.rmin, rng),
                       DIRS, a.num_beams, a.max_range)
        v = cmd_spd[i] * np.array([np.cos(cmd_dir[i]), np.sin(cmd_dir[i])])
        o = np.zeros(a.obs_dim, np.float32)
        o[a.goal_dim:a.goal_dim + a.num_beams] = (rngs / a.max_range).astype(np.float32)
        if a.obs_dim >= a.goal_dim + a.num_beams + 3:
            o[a.obs_dim - 3:a.obs_dim - 1] = v.astype(np.float32)  # prev cmd = current
        obs_all.append(o); rawv.append(v)
    obs_all = np.array(obs_all, np.float32); rawv = np.array(rawv)
    acts = np.column_stack([rawv[:, 0] / MAXV[0], rawv[:, 1] / MAXV[1],
                            np.zeros(NF)]).astype(np.float32)

    rows = []
    for tau in a.taus:
        incone = np.zeros(NF)
        for i in range(NF):
            rngs = obs_all[i, a.goal_dim:a.goal_dim + a.num_beams] * a.max_range
            closing = DIRS @ rawv[i]
            inv_ttc = closing / np.maximum(rngs, 1e-6)
            incone[i] = int(np.sum((closing > 0) & (inv_ttc > tau)))
        fires = incone > 0
        fn = jax.vmap(lambda ac, ob: regulate(ac, ob, tau, delta_max=1e3))
        filt = np.array(fn(jnp.array(acts), jnp.array(obs_all)))[:, :2] * MAXV[:2]
        defl = np.array([deflection_deg(rawv[i], filt[i]) for i in range(NF)])
        df = defl[fires] if fires.sum() else np.array([0.0])
        rows.append(dict(threshold=float(tau), mean_in_cone=float(incone.mean()),
                         firing_frequency=float(fires.mean()),
                         median_deflection_deg=float(np.median(df)),
                         p95_deflection_deg=float(np.percentile(df, 95)),
                         frac_deflection_gt_45=float(np.mean(df > 45))))
    result = dict(intensity=a.intensity, filter=a.filter_path, sweep=rows)

    if a.eval_dir:
        den = a.density.replace(".", "_")
        d = os.path.join(a.eval_dir, "density", f"intensity_{den}")
        d = d if os.path.isdir(d) else os.path.join(a.eval_dir, f"intensity_{den}")
        c = np.load(os.path.join(d, "commands.npy"))
        st = np.load(os.path.join(d, "steps_to_goal.npy"))
        dv = []
        for i in range(c.shape[0]):
            T = int(st[i]) if st[i] < c.shape[1] else c.shape[1]
            seg = c[i, :T, :2]
            if len(seg) > 2:
                dv.append(np.linalg.norm(np.diff(seg, axis=0), axis=1))
        dv = np.concatenate(dv) if dv else np.zeros(0)
        result["raw_policy_command_demand"] = dict(
            decel_cap=a.decel_cap,
            median_step_change=float(np.median(dv)),
            p90_step_change=float(np.percentile(dv, 90)),
            frac_over_cap=float(np.mean(dv > a.decel_cap)),
            note="frac_over_cap = fraction of steps the raw policy demands a command "
                 "change exceeding the decel-cap; an always-on rate limiter clips these.")

    with open(a.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        taus = [r["threshold"] for r in rows]
        fig, ax1 = plt.subplots(figsize=(10, 6), dpi=100)
        ax1.plot(taus, [r["firing_frequency"] * 100 for r in rows], "^-",
                 color="tab:blue", lw=2, label="% states filter fires (rate-limiter duty cycle)")
        ax1.set_xlabel("selectivity threshold"); ax1.set_ylabel("% states fires", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(taus, [r["median_deflection_deg"] for r in rows], "o--",
                 color="tab:red", label="median command deflection (deg)")
        ax2.set_ylabel("deflection (deg)", color="tab:red")
        ax1.legend(loc="upper right", fontsize=8); ax2.legend(loc="center right", fontsize=8)
        ax1.set_title("throttle (firing freq up at low threshold) vs mis-steer (deflection)")
        fig.tight_layout(); fig.savefig(a.plot)
        print(f"saved plot {a.plot}")


if __name__ == "__main__":
    main()
