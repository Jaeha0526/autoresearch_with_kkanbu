"""Slice V5 75D demos to V3 66D demos by dropping the 9D action-history tail.

V5 obs layout: concat([base(2), lidar(64), action_history(9)])
V3 obs layout: concat([base(2), lidar(64)])  == V5[:, :66]

Used by the V3-vs-V5 obs ablation (round5_preparation/v3_vs_v5_prereq.md §4).
All non-`observations` keys are copied verbatim — actions, trajectories,
episode_starts, robot_positions, robot_headings.
"""
import h5py
import numpy as np

PAIRS = [
    (
        "data/imitation/forest/v5_clean.hdf5",
        "data/imitation/forest/v3_clean.hdf5",
    ),
    (
        "data/imitation/forest/v5_clean_trajectory.hdf5",
        "data/imitation/forest/v3_clean_trajectory.hdf5",
    ),
    # pil_traj_diag Phase 3 used the v2 re-conversion (saved_positions_v2);
    # the pre-fix v5_clean_trajectory.hdf5 above only reproduces the ~1%
    # baseline. See round5_preparation/pil_traj_diag/{03_gate_decision,
    # 04_findings}.md.
    (
        "data/imitation/forest/v5_clean_trajectory_v2.hdf5",
        "data/imitation/forest/v3_clean_trajectory_v2.hdf5",
    ),
]
CHUNK = 500_000


def slice_one(src: str, dst: str) -> None:
    print(f"\n=== {src} -> {dst} ===")
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        for ak, av in fin.attrs.items():
            fout.attrs[ak] = av
        for key in fin.keys():
            d = fin[key]
            if key == "observations":
                n, c = d.shape
                assert c == 75, f"expected 75D obs, got {c}"
                out = fout.create_dataset(
                    "observations", shape=(n, 66), dtype=d.dtype
                )
                for lo in range(0, n, CHUNK):
                    hi = min(lo + CHUNK, n)
                    out[lo:hi] = d[lo:hi, :66]
                print(f"  observations {d.shape} -> {out.shape}")
            else:
                fout.create_dataset(key, data=d[...])
                print(f"  {key}: {d.shape} {d.dtype} (copied verbatim)")

        sample_n = min(1024, fin["observations"].shape[0])
        v5_lidar = fin["observations"][:sample_n, 2:66]
        v3_lidar = fout["observations"][:sample_n, 2:66]
        assert np.array_equal(v5_lidar, v3_lidar), (
            "V3 obs[2:66] must equal V5 obs[2:66] — LIDAR block changed!"
        )
        print(f"  sanity: V3[2:66] == V5[2:66] on first {sample_n} rows OK")


if __name__ == "__main__":
    for src, dst in PAIRS:
        slice_one(src, dst)
    print("\nDone.")
