# Depth-Based Reinforcement Learning for Quadrotor Flight in AirSim

[![Tests](https://github.com/AbdallaaOsamma/AI_QUADROTOR_GNSS_RESEARCH/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdallaaOsamma/AI_QUADROTOR_GNSS_RESEARCH/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code, configuration and logged data for the paper *Deep Reinforcement Learning for Autonomous Quadrotor Navigation in GNSS-Denied Environments via Depth-Only Perception* (A. Shoaeb, Heriot-Watt University Dubai).

PPO and SAC agents fly a simulated quadrotor from an 84×84 depth image and the body-frame velocity, without position or a map. The paper compares single-frame with four-frame depth input, tests the reward terms, and examines how far collision rate can be trusted as a measure of navigation.

![Flight paths of three policies seen from above. Run F repeats a circle.](paper/figures/fig5_paths.png)

*First evaluation flight of three policies, seen from above. Run F had no collisions in 20 flights because it circles near its start.*

## Main results

| Finding | Evidence |
|---|---|
| Single-frame input survived longer in training than three four-frame runs | 440 against 287 to 325 steps per episode |
| No reward term had an effect larger than the variation between identical runs | runs A to E |
| The evaluation result depends strongly on the checkpoint | 5 of 106 checkpoints of one run were collision-free, and each failed 5,000 steps later |
| No collisions does not mean navigation | the policy with the best collision record flew in circles |

## Reproduce the tables and figures

This needs neither AirSim nor a GPU, and takes a few seconds.

```bash
git clone https://github.com/AbdallaaOsamma/AI_QUADROTOR_GNSS_RESEARCH.git
cd AI_QUADROTOR_GNSS_RESEARCH
pip install -r paper/requirements.txt

python paper/make_tables.py     # Tables I and II and the numbers quoted in the text
python paper/make_figures.py    # Figs. 1 to 5, written to paper/figures/
```

`tests/test_paper_results.py` checks the logged data against the numbers printed in the paper. The data is described in [results/README.md](results/README.md).

## Train and evaluate

This needs Windows, Python 3.11 and the [AirSim 1.8.1](https://github.com/microsoft/AirSim/releases) Neighbourhood binary (AirSimNH). Copy `configs/settings_training.json` to `Documents/AirSim/settings.json` and start AirSim first.

```bash
pip install -e ".[dev]"
make check-env
```

| Runs | Command |
|---|---|
| A to E | `python -m scripts.run_ablations --timesteps 300000 --only full_reward frames_4 no_smoothness progress_only` |
| F | `python -m scripts.run_ablations --timesteps 300000 --only frames_1` |
| S (SAC) | `python -m src.training.train --algo sac --config configs/train_sac.yaml --total_timesteps 200000` |
| Evaluation | `python -m scripts.run_full_eval --model <model.zip> --algo ppo --episodes 20` |

PPO collects whole rollouts of 2,048 steps, so a budget of 300,000 steps ends at 301,056. One such run took about 14 h at six control steps per second. Runs A, B and C share one configuration, so repeat `full_reward` to add another. Seeds were not fixed, so new runs will not match the logged ones exactly.

## Method in brief

| Item | Setting |
|---|---|
| Observation | depth image, 84×84, clipped at 20 m, 1 or 4 frames; body-frame velocity (`v_x`, `v_y`, yaw rate) |
| Action | forward ±3 m/s, lateral ±1 m/s, yaw ±45°/s, at 10 Hz; altitude held by AirSim |
| Reward | `0.5·v_x − 100·collision − 0.1·‖a_t − a_{t−1}‖` |
| Network | fully connected on the flattened image: 64-64 (PPO), 256-256 (SAC) |
| Episode limit | 1,024 steps (102.4 s) |

A rule-based safety monitor ([`src/safety/monitor.py`](src/safety/monitor.py)) limits velocity, slows near obstacles ahead, pushes away from obstacles at the side, flags altitude errors and stops on command. It is a deployment component and was not active in the reported experiments.

## Known limitations

- **Velocity is simulator ground truth.** A real vehicle would have to estimate it. A simple drift model is included (`configs/train_ppo_dr.yaml`) but is not used in the main results.
- **The networks have no convolutional layers.** Stable-Baselines3 only selects its image encoder for 8-bit images, and this environment supplies floating-point depth.
- **One scene, one start pose, one trained agent per setting.** Deterministic evaluation flights are near-repetitions and not independent trials.
- **Run C was launched as a domain-randomisation run but trained without it,** because the ablation script did not enable randomisation. The script is now fixed, and the paper treats run C as a repeat of run A.
- **The logged flights predate a logging fix.** The last row of each file is the position after the automatic reset. `paper/data.py` drops it, and `scripts/run_full_eval.py` no longer records it.
- **Nothing here has flown on hardware.** The ROS 2 nodes in `ros_ws/` are untested outside unit tests.

## Repository layout

```
paper/      scripts that rebuild every table and figure, and the figures
results/    logged data behind the paper (training, checkpoints, flights)
src/        environment, rewards, training, evaluation, safety monitor, deployment
scripts/    ablations, evaluation, batch comparison, export
configs/    all training, reward, environment and safety settings
tests/      unit tests, which run without AirSim
ros_ws/     ROS 2 nodes for inference and the safety monitor (experimental)
```

Trained models are not included because of their size. They are available from the author on request, and [results/README.md](results/README.md) lists their checksums.

## Citation

The paper has not been published yet. Until then, please cite the repository using [CITATION.cff](CITATION.cff) (on GitHub: *Cite this repository*).

## License

[MIT](LICENSE)
