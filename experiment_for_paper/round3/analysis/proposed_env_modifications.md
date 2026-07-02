# Proposed Environment Modifications for Future Hypothesis Testing

This document describes environment changes needed for two evaluation scenarios
that are NOT supported by the current `go1_navigation_forest_env_v2.py` code.
These are deferred until after initial hypothesis-testing results are available.

## 1. Spatially-Varying Obstacle Density (Density Gradients)

### Current Limitation

`_spawn_obstacles()` in `src/navigation/envs/go1_navigation_forest_env_v2.py` (lines 612-639)
uses a single scalar `self.intensity` with uniform random placement:

```python
def _spawn_obstacles(self, rng):
    area = self.room_xdim * self.room_ydim
    lambda_param = area * self.intensity  # Single global intensity
    num_obstacles = jax.random.poisson(poisson_key, lambda_param)
    all_positions = jax.random.uniform(pos_key, shape=(max_obstacles, 2),
        minval=[-room_xdim/2, -room_ydim/2],
        maxval=[room_xdim/2, room_ydim/2])  # Uniform placement
```

### Proposed Change: Inhomogeneous Poisson Process

Add a `density_mode` parameter to `obstacle_config` that controls spatial distribution:

```python
obstacle_config=config_dict.create(
    intensity=0.04,
    density_mode="uniform",          # NEW: "uniform", "gradient_x", "gradient_y", "radial"
    density_gradient_strength=1.0,   # NEW: How strong the gradient is (1.0 = linear)
    ...
)
```

Implementation approach using **thinning** (acceptance-rejection on a homogeneous process):

```python
def _spawn_obstacles(self, rng):
    density_mode = getattr(self, 'density_mode', 'uniform')

    if density_mode == 'uniform':
        # Existing code (unchanged)
        ...
    else:
        # Step 1: Generate MORE obstacles than needed using max intensity
        max_intensity = self.intensity * 2  # Upper bound for thinning
        area = self.room_xdim * self.room_ydim
        lambda_max = area * max_intensity
        rng, poisson_key = jax.random.split(rng)
        num_candidates = jax.random.poisson(poisson_key, lambda_max)
        num_candidates = jp.clip(num_candidates, 0, self.max_obstacles)

        # Step 2: Generate candidate positions uniformly
        rng, pos_key = jax.random.split(rng)
        candidates = jax.random.uniform(pos_key, shape=(self.max_obstacles, 2),
            minval=jp.array([-self.room_xdim/2, -self.room_ydim/2]),
            maxval=jp.array([self.room_xdim/2, self.room_ydim/2]))

        # Step 3: Compute local density at each position
        if density_mode == 'gradient_x':
            # Density increases from left to right
            local_density = self.intensity * (1 + self.density_gradient_strength *
                candidates[:, 0] / (self.room_xdim / 2))
        elif density_mode == 'gradient_y':
            local_density = self.intensity * (1 + self.density_gradient_strength *
                candidates[:, 1] / (self.room_ydim / 2))
        elif density_mode == 'radial':
            # Density increases toward center
            dist_from_center = jp.linalg.norm(candidates, axis=1)
            max_dist = jp.sqrt((self.room_xdim/2)**2 + (self.room_ydim/2)**2)
            local_density = self.intensity * (1 + self.density_gradient_strength *
                (1 - dist_from_center / max_dist))

        # Step 4: Accept/reject based on local density
        acceptance_prob = local_density / max_intensity
        rng, accept_key = jax.random.split(rng)
        accept = jax.random.uniform(accept_key, shape=(self.max_obstacles,)) < acceptance_prob

        # Step 5: Mask rejected obstacles
        indices = jp.arange(self.max_obstacles)
        mask = (indices < num_candidates) & accept
        obstacle_positions = jp.where(mask[:, None], candidates,
            jp.full((self.max_obstacles, 2), -1000.0))

        return obstacle_positions
```

**Estimated effort:** ~50-80 lines of code, moderate complexity due to JAX compatibility.

**Why it matters:** Tests whether attention can adapt to varying obstacle density within
a single episode (e.g., sparse area -> dense area), which is common in real forests.

---

## 2. True Corridor Construction (Fixed Obstacle Placement)

### Current Limitation

All obstacles are placed randomly via the Poisson point process. There is no way
to specify fixed obstacle positions to construct structured environments like corridors,
mazes, or specific obstacle arrangements.

### Proposed Change: Fixed + Random Obstacle Hybrid

Add a `fixed_obstacles` parameter to `obstacle_config`:

```python
obstacle_config=config_dict.create(
    intensity=0.02,  # Random obstacles (can be 0 for purely fixed)
    fixed_obstacles=[  # NEW: List of fixed obstacle positions and properties
        {"pos": [0, -5], "shape": "rectangle", "width": 20, "length": 0.5, "orientation": 0},
        {"pos": [0, 5], "shape": "rectangle", "width": 20, "length": 0.5, "orientation": 0},
    ],
    ...
)
```

Implementation in `_spawn_obstacles()`:

```python
def _spawn_obstacles(self, rng):
    # Place fixed obstacles first
    fixed = getattr(self, 'fixed_obstacles', [])
    n_fixed = len(fixed)

    if n_fixed > 0:
        fixed_positions = jp.array([[o['pos'][0], o['pos'][1]] for o in fixed])
        # Also need fixed shapes, orientations stored in info dict
    else:
        fixed_positions = jp.zeros((0, 2))

    # Then place random obstacles in remaining slots
    remaining_slots = self.max_obstacles - n_fixed
    area = self.room_xdim * self.room_ydim
    lambda_param = area * self.intensity
    rng, poisson_key = jax.random.split(rng)
    num_random = jax.random.poisson(poisson_key, lambda_param)
    num_random = jp.clip(num_random, 0, remaining_slots)

    # Generate random positions (existing code)
    rng, pos_key = jax.random.split(rng)
    random_positions = jax.random.uniform(pos_key, shape=(remaining_slots, 2), ...)

    # Combine fixed + random
    obstacle_positions = jp.concatenate([fixed_positions, random_positions], axis=0)
    # Pad to max_obstacles
    ...
    return obstacle_positions
```

**Estimated effort:** ~30-50 lines, low-moderate complexity. Main challenge is handling
the fixed obstacle shapes/orientations alongside the random ones in the info dict.

**Why it matters:** Enables:
- True corridor environments (parallel walls forming a passage)
- Bottleneck scenarios (two walls with a narrow gap)
- Slalom courses (alternating obstacles)
- Any structured test environment for controlled experiments

### Example Corridor Config

```python
# Two parallel walls at y=-3 and y=3, creating a 6m-wide corridor
obstacle_config=config_dict.create(
    intensity=0.02,  # Some random obstacles within the corridor
    fixed_obstacles=[
        {"pos": [0, -3], "shape": "rectangle", "width": 50, "length": 0.5, "orientation": 0},
        {"pos": [0, 3], "shape": "rectangle", "width": 50, "length": 0.5, "orientation": 0},
    ],
    max_obstacles=300,
    ...
)
```

---

## Priority

1. **Density gradients** - Higher priority. Common in real-world forests (edge vs interior).
   Tests attention's ability to dynamically adjust to changing obstacle density.

2. **Fixed obstacles** - Lower priority but more versatile. Enables many structured test
   scenarios. Consider implementing after density gradient results are analyzed.

Both modifications are backward-compatible (default behavior unchanged when new params
are not specified).
