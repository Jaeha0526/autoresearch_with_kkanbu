"""Slice V5 75D demos to 69D "previous-action-only" demos (action_history_len=1).

This is the middle column of the history-length sweep {0, 1, 3} for the
V3-vs-V5 obs ablation (round5_preparation/v3_vs_v5_prereq.md):

    len=0  -> 66D  (V3, slice_obs_to_v3.py: obs[:, :66])
    len=1  -> 69D  (THIS FILE)
    len=3  -> 75D  (V5, original)

CRITICAL — the slice is NON-CONTIGUOUS. The V5 9D action-history block is
stored OLDEST-FIRST (go1_navigation_forest_env_v5.py:272):

    obs = [ base(2) | lidar(64) | a_{t-3}(3) | a_{t-2}(3) | a_{t-1}(3) ]
            0:2       2:66        66:69        69:72        72:75

The most-recent action a_{t-1} is the LAST 3 dims (72:75), NOT a prefix.
A naive obs[:, :69] would capture a_{t-3} (the OLDEST action) and be wrong.
The correct 69D layout, matching what a `action_history_len=1` env emits
(base + lidar + single newest action), is:

    obs_69 = concat([ obs[:, :66], obs[:, 72:75] ])

All non-`observations` keys are copied verbatim (actions, trajectories,
episode_starts, robot_positions, robot_headings).

Run once from repo root:  python autoresearch_round5b/tools/slice_obs_to_hist1.py
"""
import h5py
import numpy as np

PAIRS = [
    (
        "data/imitation/forest/v5_clean.hdf5",
        "data/imitation/forest/h1_clean.hdf5",
    ),
    # Trajectory: use the post-fix v2 conversion (saved_positions_v2), the
    # R5-pinned trajectory dataset. The pre-fix v5_clean_trajectory.hdf5 only
    # reproduces the ~1% baseline — see round5_preparation/pil_traj_diag/04_findings.md.
    (
        "data/imitation/forest/v5_clean_trajectory_v2.hdf5",
        "data/imitation/forest/h1_clean_trajectory_v2.hdf5",
    ),
]
CHUNK = 500_000

# newest action lives at obs[:, NEWEST_LO:NEWEST_HI] (oldest-first storage)
NEWEST_LO, NEWEST_HI = 72, 75
BASE_LIDAR = 66  # base(2) + lidar(64)


def slice_one(src: str, dst: str) -> None:
    import os
    if not os.path.exists(src):
        print(f"\n=== SKIP {src} (not present locally) ===")
        return
    print(f"\n=== {src} -> {dst} ===")
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        for ak, av in fin.attrs.items():
            fout.attrs[ak] = av
        for key in fin.keys():
            d = fin[key]
            if key == "observations":
                n, c = d.shape
                assert c == 75, f"expected 75D obs, got {c}"
                out = fout.create_dataset("observations", shape=(n, 69), dtype=d.dtype)
                for lo in range(0, n, CHUNK):
                    hi = min(lo + CHUNK, n)
                    block = d[lo:hi]
                    out[lo:hi] = np.concatenate(
                        [block[:, :BASE_LIDAR], block[:, NEWEST_LO:NEWEST_HI]], axis=1
                    )
                print(f"  observations {d.shape} -> {out.shape} (base+lidar+a_t-1)")
            else:
                fout.create_dataset(key, data=d[...])
                print(f"  {key}: {d.shape} {d.dtype} (copied verbatim)")

        # sanity on a sample:
        sn = min(1024, fin["observations"].shape[0])
        v5 = fin["observations"][:sn]
        h1 = fout["observations"][:sn]
        assert np.array_equal(h1[:, 2:66], v5[:, 2:66]), "LIDAR block changed!"
        assert np.array_equal(h1[:, 66:69], v5[:, 72:75]), (
            "history slot != V5 newest action (a_{t-1}) — ordering bug!"
        )
        # guard against the prefix-slice mistake: h1 tail must NOT equal the
        # oldest action a_{t-3} (unless a_{t-1}==a_{t-3}, which is rare)
        print(f"  sanity: h1[2:66]==V5[2:66] (lidar) and h1[66:69]==V5[72:75] (newest) OK")


if __name__ == "__main__":
    for src, dst in PAIRS:
        slice_one(src, dst)
    print("\nDone. Train students on the 69D files; eval with env action_history_len=1.")
