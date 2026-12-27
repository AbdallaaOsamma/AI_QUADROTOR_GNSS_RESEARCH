# Logged data

All files are plain CSV. `paper/data.py` loads them.

## Runs

| Run | Algorithm | Frames | Reward | Steps | Original run name |
|---|---|---|---|---|---|
| A | PPO | 4 | default | 301,056 | `abl1_full_reward` |
| B | PPO | 4 | default | 301,056 | `abl2_frames_4` |
| C | PPO | 4 | default | 301,056 | `abl3_with_dr` (randomisation was not active) |
| D | PPO | 4 | no smoothness term | 301,056 | `abl1_no_smoothness` |
| E | PPO | 4 | progress term only | 301,056 | `abl1_progress_only` |
| F | PPO | 1 | default | 301,056 | `abl2_frames_1` |
| G | PPO | 4 | default | 531,888 | `ppo_baseline`, resumed at 110,000 as `ppo_20260307_002628` |
| H | PPO, rollouts of 1,024 | 4 | default | 500,736 | `ppo_base` |
| I | PPO | 4 | default | 771,040 | `ppo_20260425_160853`, resumed from B at 300,000 |
| S | SAC | 1 | default | 200,000 | `sac_20260403_195513` |
| C_randomised | PPO | 4 | default plus drift penalty | 506,848 | `ppo_20260330_164423`, resumed from C at 300,000 with `train_ppo_dr.yaml` |

Runs G, H, I and C_randomised have no 20-episode evaluation of their final models.

## `training/run_<X>.csv`

One row per logged update, exported from TensorBoard.

| Column | Meaning |
|---|---|
| `step` | environment steps so far |
| `episode_return`, `episode_length` | mean over the last 100 training episodes |
| `r_progress`, `r_collision`, `r_smoothness`, `r_drift` | mean reward per step from each term since the last update |

With the default weight of 100, `-10 * r_collision` is the number of collisions per 1,000 steps. In run E the collision weight is zero, so collisions do not appear. In run S the reward terms are logged too rarely to count collisions.

## `checkpoints/run_G.csv`

Five deterministic episodes for each of 106 checkpoints, every 5,000 steps: `step`, `episode`, `return`, `length`. A length of 1,024 means that the episode reached the time limit without a collision.

## `flights/run_<X>/episode_<NN>.csv`

Twenty deterministic evaluation flights per policy, one row per control step (0.1 s).

| Column | Meaning |
|---|---|
| `step` | step in the episode |
| `x`, `y`, `z` | position in metres (north, east, down) |
| `vx_body` | forward velocity in the body frame (m/s) |
| `reward` | reward for the step, with the default weights for every run |

**The position in the last row is not part of the flight.** It was recorded after the simulator had reset the vehicle to its start. The reward in that row is valid.

## Evaluated models

| Run | Checkpoint | SHA-256 |
|---|---|---|
| A | 300,000 steps | `1db2b5e2005740d1250222726f7c4c93f471195209e1d8f3da3bb26ce2517e36` |
| B | 300,000 steps | `b22d4f387876942184d67db44b67ec1a45200a64df8f821a4b50075a238d44be` |
| C | 300,000 steps | `3c38723649acc6af7d37d94bed3fcde505015cc11f52e3fb55f92264c0d0f424` |
| D | 300,000 steps | `a7b39ae92ce2a2e4156623810f4db50b3985a55e3e7489d6d3bd6c5df3e23b29` |
| E | 300,000 steps | `36b981eae475918dfcb562c82cc9e57157377409409ab2f25e92a3fad73b82f1` |
| F | 301,056 steps | `2d9f33a1fb7b80a5bdd35fa3dccfad294140b4b5f6ade4a449ff8fc449de48f7` |
| S | 200,000 steps | `56e74dd199ab3f864d0b3652a9117a01d8c551e4e431ff02b8f645c13cae86e8` |

The models were trained with Stable-Baselines3 2.7.1 and PyTorch 2.10.0 on Python 3.11.
