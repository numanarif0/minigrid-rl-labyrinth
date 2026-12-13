# PPO vs DQN on MiniGrid LavaCrossing

A controlled comparison of **Proximal Policy Optimization (PPO)** and **Deep Q-Network (DQN)** on the MiniGrid LavaCrossing environments. Both agents share the same CNN and the same BFS-based potential reward shaping, so the difference comes from the algorithm and the training strategy.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.8-555?style=flat-square)
![Gymnasium](https://img.shields.io/badge/Gymnasium-MiniGrid-555?style=flat-square)

Machine Learning course project, Software Engineering, Kocaeli University. By **Numan Arif Deniz** and **Utkuhan Bulut**.

---

## Highlights

- **BFS-based potential reward shaping** that turns the sparse goal reward into a dense progress signal
- **One shared CNN** for both algorithms for a fair comparison
- **Two training strategies:** curriculum learning vs. multi-environment training
- **Generalization test** on SimpleCrossing environments the agents never saw

## Environments

The agent has to cross lava rivers on a grid to reach the goal square. Four difficulty levels are used:

| Environment | Grid | Lava rivers |
|---|---|---|
| S9N1 | 9×9 | 1 |
| S9N2 | 9×9 | 2 |
| S9N3 | 9×9 | 3 |
| S11N5 | 11×11 | 5 |

## Results

### Success rate (100 deterministic episodes)

| Version | S9N1 | S9N2 | S9N3 | S11N5 |
|---|---|---|---|---|
| PPO V1 (curriculum) | 20% | 24% | 44% | 40% |
| **PPO V2 (multi-env)** | **99%** | **74%** | **61%** | **50%** |
| DQN V1 (curriculum) | 0% | 0% | 0% | 0% |
| DQN V2 (multi-env, uniform) | 39% | 17% | 18% | 2% |
| **DQN V3 (multi-env, weighted)** | **44%** | **26%** | **41%** | **10%** |

### Generalization (SimpleCrossing, never seen in training)

| Environment | PPO V1 | PPO V2 | DQN V3 |
|---|---|---|---|
| S9N1 | 0% | 18% | 6% |
| S9N3 | 0% | 17% | 7% |
| S11N5 | 0% | 17% | 0% |

### Key findings

1. Multi-environment training beats curriculum learning on every metric. Curriculum training overfits to the last stage and forgets earlier ones.
2. PPO is clearly stronger than DQN in this visual, sparse-reward setting.
3. PPO generalizes better, with roughly 4× the success rate of DQN on unseen layouts.

## Method

**BFS reward shaping**

```
r_t = r_terminal + (d_t - d_{t+1}) × 0.1 - 0.001
```

- `d_t`: BFS distance from the agent to the goal, with lava treated as walls
- Successful terminal: +1.0
- Failed terminal: −1.0
- Time penalty: −0.001 per step

**Shared CNN**

```
Conv2D(3→16, 2×2) → ReLU
Conv2D(16→32, 2×2) → ReLU
Conv2D(32→64, 2×2) → ReLU
Flatten → Linear(128) → ReLU
```

## Versions

| Algorithm | Version | Strategy | Steps | Notes |
|---|---|---|---|---|
| PPO | V1 | Curriculum (4 stages) | 1M | Overfits to the last stage |
| PPO | **V2** | Multi-env (8 envs) | 5M | **Best**, stable 95%+ rollout success |
| DQN | V1 | Curriculum | 7M | 0% success, catastrophic forgetting |
| DQN | V2 | Multi-env (uniform) | 5M | First working DQN configuration |
| DQN | **V3** | Multi-env (S11N5 ×3) | 7M | **Best DQN**, weighted toward the hardest map |

## Getting started

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows
source .venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
```

Python 3.10+ and a CUDA GPU with about 4 GB of memory are recommended. `requirements.txt` pins a CUDA 12.8 build of PyTorch; install the build that matches your system from [pytorch.org](https://pytorch.org/get-started/locally/) if needed.

### Training

```bash
python ppotrain.py        # PPO V1, curriculum
python ppotrain_v2.py     # PPO V2, multi-env (best)
python dqntrain.py        # DQN V1, curriculum
python dqntrain_v2.py     # DQN V2, multi-env uniform
python dqntrain_v3.py     # DQN V3, multi-env weighted (best DQN)
```

### Evaluation

Each script runs the training environments and the SimpleCrossing generalization test.

```bash
python ppoevaulate.py
python ppoevaulate_v2.py
python dqnevaluate.py
python dqnevaluate_v2.py
python dqnevaluate_v3.py
```

### TensorBoard

```powershell
.\tensorboard_compare.ps1
```

or

```bash
tensorboard --logdir_spec "PPO_V1:ppo_tensorboard,PPO_V2:ppo_tensorboard_v2,DQN_V2:dqn_tensorboard_v2,DQN_V3:dqn_tensorboard_v3"
```

## Project structure

```
minigrid-rl-labyrinth/
├── env_wrapper.py           # BFS reward shaping + Monitor wrapper
├── ppotrain.py              # PPO V1 (curriculum)
├── ppotrain_v2.py           # PPO V2 (multi-env, best)
├── ppoevaulate.py           # PPO V1 evaluation
├── ppoevaulate_v2.py        # PPO V2 evaluation
├── dqntrain.py              # DQN V1 (curriculum)
├── dqntrain_v2.py           # DQN V2 (multi-env, uniform)
├── dqntrain_v3.py           # DQN V3 (multi-env, weighted, best)
├── dqnevaluate*.py          # DQN evaluation scripts
├── tensorboard_compare.ps1  # Opens all TensorBoard logs together
└── best_model/              # Trained models
    ├── ppo_runs_cf/         # PPO V1
    ├── ppo_runs_v2/         # PPO V2
    ├── dqn_runs_v2/         # DQN V2
    └── dqn_runs_v3/         # DQN V3
```

## References

- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.*
- Mnih et al. (2015). *Human-level control through deep reinforcement learning.* Nature.
- Chevalier-Boisvert et al. (2023). *Minigrid & Miniworld: Modular & Customizable Reinforcement Learning Environments.* NeurIPS.
- Raffin et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR.

## License

Academic project, released under the MIT License.
