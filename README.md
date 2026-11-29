<div align="center">

# BAKE <br> [![License](https://img.shields.io/badge/License-MIT-f15a24?style=flat-square)](#license)
</div>

**`bake`** is a *reinforcement learning framework* written from scratch in **Rust**, using [`burn`](https://burn.dev/). Created to study reinforcement learning algorithms and their implementation details.

## Training Sanity Checks
### PPO trained on LunarLander-v4 environment
Following is the mean reward (latest 100 episodes) of PPO trained on 16 vectorized LunarLander-v4 environments.
![PPO LunarLander-v4](docs/figures/ppo_lunar_lander.png)
### Dueling Double DQN with Prioritized Experience Replay trained on CartPole-v1 environment
Following is the mean reward (latest 100 episodes) of Dueling Double DQN with Prioritized Experience Replay on CartPole-v1 environment.
![Dueling DDQN CartPole-v1](docs/figures/dueling_ddqn_cartpole.png)
## Implemented Algorithms and Features
### Algorithms
#### Deep Reinforcement Learning Algorithms
|algorithm|code|
|:---:|:---:|
|Deep Q-Network|[dqn.rs](crates/bake-rl/src/deep/algorithms/dqn.rs)|
|Double Deep Q-Network|[double_dqn.rs](crates/bake-rl/src/deep/algorithms/double_dqn.rs)|
|REINFORCE|[reinforce.rs](crates/bake-rl/src/deep/algorithms/reinforce.rs)|
|Advantage Actor Critic|[a2c.rs](crates/bake-rl/src/deep/algorithms/a2c.rs)|
|Proximal Policy Optimization|[ppo.rs](crates/bake-rl/src/deep/algorithms/ppo.rs)|

Continuous actions are not supported yet. Will be implemented soon.
#### Tabular Reinforcement Learning Algorithms
|algorithm|code|
|:---:|:---:|
|on-policy Monte Carlo|[monte_carlo/on_policy.rs](crates/bake-rl/src/tabular/algorithms/monte_carlo/on_policy.rs)|
|off-policy Monte Carlo|[monte_carlo/off_policy.rs](crates/bake-rl/src/tabular/algorithms/monte_carlo/off_policy.rs)|
|Q-Learning|[q_learning.rs](crates/bake-rl/src/tabular/algorithms/q_learning.rs)|
|SARSA|[sarsa.rs](crates/bake-rl/src/tabular/algorithms/sarsa.rs)|
|n-step SARSA|[n_step_sarsa.rs](crates/bake-rl/src/tabular/algorithms/n_step_sarsa.rs)|
|Q($`\sigma`$)|not implemented yet|

### Possible Algorithm Variants
|algorithm variants|how?|
|:---:|:---:|
|Dueling variants for DQN-like algorithms|via `#[qnet(dueling)]` attribute macro|
|Priority Experience Replay for DQN-like algorithms|via `ReplayBuffer::with_priority_sampler` function|
|NoisyNet|via [`NoisyLinear`](crates/bake-rl/src/deep/network/layer/noisy_linear.rs) layer|

### Exploration Strategies
|exploration strategies|code|
|:---:|:---:|
|Greedy|[greedy.rs](crates/bake-rl/src/exploration/greedy.rs)|
|Epsilon Greedy|[epsilon_greedy.rs](crates/bake-rl/src/exploration/epsilon_greedy.rs.rs)|
|Boltzmann|[boltzmann.rs](crates/bake-rl/src/exploration/boltzmann.rs)|

### Environments
#### Rust Native Environments
|environment|code|
|:---:|:---:|
|`CartPole`|[cartpole.rs](crates/bake-rl/src/env/classic/cartpole.rs)|
|`CliffWalking`|[cliff_walking.rs](crates/bake-rl/src/env/classic/cliff_walking.rs)|
|`MaskedCliffWalking`|[masked_cliff_walking.rs](crates/bake-rl/src/env/classic/masked_cliff_walking.rs)|

#### Gymnasium Binding with `pyo3`
- All `toy-text` environments
- All `box2d` environments
- All `classic-control` environments
- All `mujoco` environments
- All `ALE` environments, except `Backgammon` and `VideoCheckers`, with preprocessing (frame stack with 4 frames, and frame skip 4)

#### Vectorization of non-vectorized Environments
Possible via [`SynchronizedBatchedEnvironment`](crates/bake-rl/src/env/wrapper/sync_env.rs) wrapper. 

## Examples
For Gymnasium environment binding, python virtual environment is required. This project uses [uv](https://docs.astral.sh/uv/).
```bash
git clone https://github.com/joonjoon0425/bake.git
cd bake
cargo run --release --example a2c
cargo run --release --example ppo_test
uv sync
source .venv/bin/activate
cargo run --release --example ppo_vec_lunar_lander
```
<details>
<summary>Total example lists</summary>

#### Tabular RL
|Example name|Environment|
|:---:|:---:|
|[q_learning_taxi](crates/bake-rl/examples/tabular/q_learning_taxi.rs)|`GymnasiumEnvironment::taxi`|
|[sarsa_cliff_walking](crates/bake-rl/examples/tabular/sarsa_cliff_walking.rs)|`GymnasiumEnvironment::cliff_walking`|
|[n_step_sarsa_taxi](crates/bake-rl/examples/tabular/n_step_sarsa_taxi.rs)|`GymnasiumEnvironment::taxi`|
|[off_policy_monte_carlo_taxi](crates/bake-rl/examples/tabular/off_policy_monte_carlo_taxi.rs)|`GymnasiumEnvironment::taxi`|
|[on_policy_monte_carlo_frozen_lake](crates/bake-rl/examples/tabular/off_policy_monte_carlo_taxi.rs)|`GymnasiumEnvironment::frozen_lake`|

#### Deep RL
|Example name|Environment|
|:---:|:---:|
|[a2c_cartpole](crates/bake-rl/examples/a2c/cartpole.rs)|`CartPole`|
|[dqn_cliff_walking](crates/bake-rl/examples/dqn/cliff_walking.rs)|`MaskedCliffWalking`|
|[dueling_ddqn_cartpole](crates/bake-rl/examples/dqn/dueling_ddqn_cartpole.rs)|`GymnasiumEnvironment::cart_pole`|
|[ppo_lunar_lander](crates/bake-rl/examples/ppo/lunar_lander.rs)|`BatchedGymnasiumEnvironment::lunar_lander`|
|[ppo_lunar_lander_single](crates/bake-rl/examples/ppo/lunar_lander_single.rs)|`GymnasiumEnvironment::lunar_lander`|
|[reinforce_cartpole](crates/bake-rl/examples/reinforce/cartpole.rs)|`CartPole`|


</details>

## Quick Start

## License
Licensed under the [MIT License](LICENSE).