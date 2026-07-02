"""Analytic surrogate for a Jacobian-penalty (Stable-BC) collapse — without retraining.

Promoted from pil_control-B1 mechanism analysis. Given one or more trained BC student
checkpoints (e.g. a lambda sweep) and the demo set, it computes the quantities that
diagnose whether/why an input-Jacobian penalty collapses a BC policy, so you can read
the mechanism off the checkpoints instead of paying for more training runs:

  * constant-output floor = marginal-target-variance (the MSE of a policy that just
    predicts the dataset-mean action) — the value the BC loss floors at on collapse;
  * penalty MASS = mean sum-sq Jacobian (the exact L_stability term) decomposed by
    obs region (goal / LIDAR / prev-action), per checkpoint;
  * crossover lambda* at which the constant-output policy beats the fully-fit
    reference policy, for a FULL-obs penalty vs each REGION-restricted penalty
    (lambda* = (const_mse - ref_bc_mse) / penalty_mass_region). A small full-obs
    lambda* with a much larger region-restricted lambda* is the fingerprint that the
    regularizer and the policy disagree about which dims are nuisance;
  * per-output-dim x per-region Jacobian mass for the reference checkpoint.

The "reference" (fully-fit) checkpoint is the one with the lowest BC-MSE (typically the
lambda=0 control). CPU-only; restores GPU-saved Orbax checkpoints via SingleDeviceSharding.

INPUT:
  --checkpoints  comma-separated list of `checkpoints/best` dirs (one per arm).
  --labels       optional comma-separated labels (e.g. lambda values); defaults to dir names.
  --demo         HDF5 demo bundle (observations, actions).
  --output       JSON path.
OUTPUT (JSON): per-checkpoint bc_mse + penalty mass by region, the constant-output
  floor, and crossover lambda* (full vs region-restricted) for the reference arm.

Usage:
  PYTHONPATH=<repo>/src python autoresearch_round5b/tools/jacobian_penalty_collapse_surrogate.py \
    --checkpoints '<best_a>,<best_b>,<best_c>' --labels '0.0,1.5,2.0' \
    --demo <demos.hdf5> --output collapse.json [--num-samples 2000] [--num-lidar 64]
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import orbax.checkpoint as ocp

# Reuse the checkpoint/region helpers from the companion tool.
from jacobian_sensitivity_by_region import build_net, restore_params, regions


def main():
    import h5py
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", required=True,
                    help="comma-separated checkpoints/best dirs")
    ap.add_argument("--labels", default="", help="comma-separated arm labels")
    ap.add_argument("--demo", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-samples", type=int, default=2000)
    ap.add_argument("--num-lidar", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cks = [c.strip() for c in a.checkpoints.split(",") if c.strip()]
    labels = [l.strip() for l in a.labels.split(",")] if a.labels else \
        [os.path.basename(os.path.dirname(os.path.dirname(c))) for c in cks]

    with h5py.File(a.demo, "r") as f:
        tot = f["observations"].shape[0]
        idx = np.sort(np.random.default_rng(a.seed).choice(
            tot, size=min(a.num_samples, tot), replace=False))
        obs = jnp.asarray(f["observations"][idx].astype(np.float32))
        act = np.asarray(f["actions"][idx].astype(np.float32))

    const_mse = float(np.mean((act - act.mean(0)) ** 2))  # marginal-target-variance

    arms = []
    for ck, lab in zip(cks, labels):
        info = json.load(open(os.path.join(ck, "best_info.json")))
        obs_dim = int(info["obs_dim"])
        net, goal_dim = build_net(info, a.num_lidar)
        params = restore_params(ck, net, obs_dim)
        fwd = lambda o: net.apply(params, o)
        REG = regions(goal_dim, a.num_lidar, obs_dim)
        outs = np.asarray(jax.vmap(fwd)(obs))
        jac = np.asarray(jax.vmap(jax.jacrev(fwd))(obs))
        mass_total = float((jac ** 2).sum(axis=(1, 2)).mean())
        mass_reg = {r: float((jac[:, :, lo:hi] ** 2).sum(axis=(1, 2)).mean())
                    for r, (lo, hi) in REG.items()}
        arm = {"label": lab, "checkpoint": ck, "best_step": info.get("step"),
               "bc_mse": float(np.mean((outs - act) ** 2)),
               "penalty_mass_total": round(mass_total, 6),
               "penalty_mass_region": {r: round(v, 6) for r, v in mass_reg.items()},
               "_jac": jac, "_REG": REG}  # transient
        arms.append(arm)

    ref = min(arms, key=lambda x: x["bc_mse"])  # fully-fit reference
    jac, REG = ref.pop("_jac"), ref.pop("_REG")
    cross = {}
    gap = const_mse - ref["bc_mse"]
    cross["full_obs"] = round(gap / ref["penalty_mass_total"], 6) \
        if ref["penalty_mass_total"] > 0 else None
    for r, m in ref["penalty_mass_region"].items():
        cross[f"{r}_only"] = round(gap / m, 4) if m > 0 else None
    # per-output x region mass for the reference arm
    per_out = {}
    A = jac.shape[1]
    for oi in range(A):
        per_out[f"out_{oi}"] = {r: round(float((jac[:, oi, lo:hi] ** 2).sum(1).mean()), 5)
                               for r, (lo, hi) in REG.items()}

    for arm in arms:
        arm.pop("_jac", None); arm.pop("_REG", None)
    res = {"constant_output_mse_floor": round(const_mse, 6),
           "reference_arm": ref["label"], "arms": arms,
           "crossover_lambda_star": cross,
           "reference_per_output_region_mass": per_out,
           "n_samples": int(obs.shape[0])}
    json.dump(res, open(a.output, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
