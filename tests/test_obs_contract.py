"""Regression tests for the eval obs-skew fix (round5_rerun_fixes/FIX3).

Pure-Python; no GPU. Guards the k=1/k=3 obs-skew (state/k1_eval_obs_skew_correction.md).
"""
import numpy as np

from navigation.imitation.bc_trainer.observation_utils import (
    apply_obs_mask,
    parse_obs_mask,
)


def test_parse_obs_mask_v5_width_keeps_newest_action():
    # FIX3-A: default obs_dim=70 crashes on idx>=70; V5 native width is 75.
    idx = parse_obs_mask("0:66,72:75", obs_dim=75)
    assert len(idx) == 69, idx
    assert idx[:3] == [0, 1, 2]
    assert idx[-3:] == [72, 73, 74]  # newest action retained at the trained position


def _fed_width(action_history_len, mask_indices):
    env_obs_dim = 66 + 3 * action_history_len  # 2 base + 64 LIDAR + 3k (env L69)
    return len(mask_indices) if mask_indices is not None else env_obs_dim


def test_obs_contract_detects_skew():
    # FIX3-B: k=1 net (69D) in default k=3 env (75D) with no mask -> mismatch (assertion fires)
    assert _fed_width(3, None) != 69
    # with the 69-index mask, or native k=1 env -> match (passes)
    assert _fed_width(3, list(range(69))) == 69
    assert _fed_width(1, None) == 69


def test_fix3d_sentinel_newest_action_survives_mask_to_trained_position():
    # FIX3-D: the earlier smoke test pushed a 69D synthetic obs, which could not catch a
    # 75D-env obs-skew. Push a real 75D env-width obs with a sentinel in the env's NEWEST-action
    # slot [72:75] and confirm that after the V3-pre-slice mask "0:66,72:75" the sentinel lands
    # at the 69D net's TRAINED newest-action position [66:69] -- i.e., the slice the net reads
    # as "current action". This is the structural assertion that the k=1 obs-skew is gone.
    obs = np.arange(75, dtype=np.float32)
    SENTINEL = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    obs[72:75] = SENTINEL

    idx = parse_obs_mask("0:66,72:75", obs_dim=75)
    masked = apply_obs_mask(obs, idx)

    # (a) post-mask width matches the 69D trained obs_dim
    assert masked.shape == (69,), masked.shape
    # (b) newest action survives at the trained position [66:69]
    assert np.array_equal(masked[66:69], SENTINEL), masked[66:69]
    # (c) base/LIDAR section [0:66] is preserved verbatim
    assert np.array_equal(masked[:66], obs[:66])
    # (d) and the env's OLDEST-action slot [66:69] is NOT what the trained net reads at [66:69]
    # (the bug being fixed: previously obs[66:69] was the OLDEST action, not the newest)
    assert not np.array_equal(masked[66:69], obs[66:69])


def test_fix3d_sentinel_batched_obs_survives_mask():
    # Same FIX3-D assertion but vmap-shaped (B, 75) -- the parallel eval path feeds batched obs.
    B = 4
    obs = np.tile(np.arange(75, dtype=np.float32), (B, 1))
    SENTINEL = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    obs[:, 72:75] = SENTINEL

    idx = parse_obs_mask("0:66,72:75", obs_dim=75)
    masked = apply_obs_mask(obs, idx)

    assert masked.shape == (B, 69), masked.shape
    assert np.array_equal(masked[:, 66:69], np.tile(SENTINEL, (B, 1)))
    assert np.array_equal(masked[:, :66], obs[:, :66])


def test_parallel_velocity_inference_applies_obs_mask():
    # Regression for audit action item #2: the parallel/vmap VELOCITY inference path
    # previously DROPPED obs_mask_indices (only the sequential + trajectory paths applied
    # it), silently feeding a wrong-width obs to a k-sliced student. Confirm it now masks.
    import pytest
    jnp = pytest.importorskip("jax.numpy")
    from navigation.imitation.evaluate_forest.parallel_episode_runner import (
        create_batched_velocity_inference,
    )
    # network echoes the obs width it actually received, so we can assert masking happened
    net = lambda params, obs: jnp.array([obs.shape[-1], 0.0, 0.0])
    mask = jnp.array(list(range(66)))  # keep 66 of a 75D env obs (k=0/66D student)
    masked = create_batched_velocity_inference(net, {}, obs_mask_indices=mask)(jnp.zeros((4, 75)))
    unmasked = create_batched_velocity_inference(net, {})(jnp.zeros((4, 75)))
    assert int(masked[0, 0]) == 66, masked     # mask applied -> 66
    assert int(unmasked[0, 0]) == 75, unmasked  # no mask -> full env width 75
