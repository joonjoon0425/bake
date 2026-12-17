<div align="center">

# BAKE-RL <br> [![License](https://img.shields.io/badge/License-MIT-f15a24?style=flat-square)](#license)
</div>

**`bake-rl` is part of the project `bake`.**

**`bake-rl`** is a *reinforcement learning framework* written from scratch in **rust**, using [`burn`](https://burn.dev/). Created to study reinforcement learning algorithms and their implementation details.

> [!NOTE]
> `bake-rl` is for my personal study, so it may not fit your needs...

## Training Sanity Checks
### PPO trained on LunarLander-v4 environment
Following is the mean reward (latest 100 episodes) of PPO trained on 16 vectorized LunarLander-v4 environments.
![PPO LunarLander-v4](../../docs/figures/ppo_lunar_lander.png)
### Dueling Double DQN with Prioritized Experience Replay trained on CartPole-v1 environment
Following is the mean reward (latest 100 episodes) of Dueling Double DQN with Prioritized Experience Replay on CartPole-v1 environment.
![Dueling DDQN CartPole-v1](../../docs/figures/dueling_ddqn_cartpole.png)
## Implemented Algorithms and Features
### Algorithms
#### Deep Reinforcement Learning Algorithms
|algorithm|code|
|:---:|:---:|
|Deep Q-Network|[dqn.rs](src/algorithm/deep/algorithm/dqn.rs)|
|Double Deep Q-Network|[double_dqn.rs](src/algorithm/deep/algorithm/double_dqn.rs)|
|REINFORCE|[reinforce.rs](src/algorithm/deep/algorithm/reinforce.rs)|
|Advantage Actor Critic|[a2c.rs](src/algorithm/deep/algorithm/a2c.rs)|
|Proximal Policy Optimization|[ppo.rs](src/algorithm/deep/algorithm/ppo.rs)|

Continuous actions are not supported yet. Will be implemented soon.
#### Tabular Reinforcement Learning Algorithms
|algorithm|code|
|:---:|:---:|
|on-policy Monte Carlo|[monte_carlo/on_policy.rs](src/algorithm/tabular/algorithm/monte_carlo/on_policy.rs)|
|off-policy Monte Carlo|[monte_carlo/off_policy.rs](src/algorithm/tabular/algorithm/monte_carlo/off_policy.rs)|
|Q-Learning|[q_learning.rs](src/algorithm/tabular/algorithm/q_learning.rs)|
|SARSA|[sarsa.rs](src/algorithm/tabular/algorithm/sarsa.rs)|
|n-step SARSA|[n_step_sarsa.rs](src/algorithm/tabular/algorithm/n_step_sarsa.rs)|
|Q($`\sigma`$)|not implemented yet|

### Possible Algorithm Variants
|algorithm variants|how?|
|:---:|:---:|
|Dueling variants for DQN-like algorithms|via `#[qnet(dueling)]` attribute macro|
|Priority Experience Replay for DQN-like algorithms|via `ReplayBuffer::with_priority_sampler` function|
|NoisyNet|via [`NoisyLinear`](src/algorithm/deep/nn/layer/noisy_linear.rs) layer|

### Exploration Strategies
|exploration strategies|code|
|:---:|:---:|
|Greedy|[greedy.rs](src/exploration/greedy.rs)|
|Epsilon Greedy|[epsilon_greedy.rs](src/exploration/epsilon_greedy.rs)|
|Boltzmann|[boltzmann.rs](src/exploration/boltzmann.rs)|

### Environments
#### Rust Native Environments
|environment|code|
|:---:|:---:|
|`CartPole`|[cartpole.rs](src/env/collections/classic/cartpole.rs)|
|`CliffWalking`|[cliff_walking.rs](src/env/collections/classic/cliff_walking.rs)|
|`MaskedCliffWalking`|[masked_cliff_walking.rs](src/env/collections/classic/masked_cliff_walking.rs)|

#### Gymnasium Binding with `pyo3`
- All [`toy-text`](src/env/collections/gym/env/collection/toy_text.rs) environments, except `Blackjack`
- All [`box2d`](src/env/collections/gym/env/collection/box2d.rs) environments
- All [`classic-control`](src/env/collections/gym/env/collection/classic_control.rs) environments
- All [`mujoco`](src/env/collections/gym/env/collection/mujoco.rs) environments
- All [`ALE`](src/env/collections/gym/env/collection/atari.rs) environments, except `Backgammon` and `VideoCheckers`, with preprocessing (frame stack with 4 frames, and frame skip 4)
- But I'm planning to remove python dependency when the `bake-physics` is ready...
#### Vectorization of non-vectorized Environments
Possible via [`SynchronizedBatchedEnvironment`](src/env/wrapper/sync_env.rs) wrapper. 

## Examples
For Gymnasium environment binding, python virtual environment is required. This project uses [uv](https://docs.astral.sh/uv/).
```bash
git clone https://github.com/joonjoon0425/bake.git
cd bake
cargo run --release --example a2c_cartpole
cargo run --release --example dqn_cliff_walking
uv sync
source .venv/bin/activate
cargo run --release --example ppo_lunar_lander
```
<details>
<summary>Total example lists</summary>

#### Tabular RL
|Example name|Environment|
|:---:|:---:|
|[q_learning_taxi](examples/tabular/q_learning_taxi.rs)|`GymnasiumEnvironment::taxi`|
|[sarsa_cliff_walking](examples/tabular/sarsa_cliff_walking.rs)|`GymnasiumEnvironment::cliff_walking`|
|[n_step_sarsa_taxi](examples/tabular/n_step_sarsa_taxi.rs)|`GymnasiumEnvironment::taxi`|
|[off_policy_monte_carlo_taxi](examples/tabular/off_policy_monte_carlo_taxi.rs)|`GymnasiumEnvironment::taxi`|
|[on_policy_monte_carlo_frozen_lake](examples/tabular/off_policy_monte_carlo_taxi.rs)|`GymnasiumEnvironment::frozen_lake`|

#### Deep RL
|Example name|Environment|
|:---:|:---:|
|[a2c_cartpole](examples/a2c/cartpole.rs)|`CartPole`|
|[dqn_cliff_walking](examples/dqn/cliff_walking.rs)|`MaskedCliffWalking`|
|[dueling_ddqn_cartpole](examples/dqn/dueling_ddqn_cartpole.rs)|`GymnasiumEnvironment::cart_pole`|
|[dqn_mountain_car](examples/dqn/mountain_car.rs)|`BatchedGymnasiumEnvironment::mountain_car`|
|[noisy_dqn_cartpole](examples/dqn/noisy_dqn_cartpole.rs)|`BatchedGymnasiumEnvironment::cart_pole`|
|[ppo_lunar_lander](examples/ppo/lunar_lander.rs)|`BatchedGymnasiumEnvironment::lunar_lander`|
|[ppo_lunar_lander_single](examples/ppo/lunar_lander_single.rs)|`GymnasiumEnvironment::lunar_lander`|
|[reinforce_cartpole](examples/reinforce/cartpole.rs)|`CartPole`|


</details>

## Quick Start

```rust
use bake_rl::env::wrapper::BatchedRecordEpisodeStatistics;
use bake_rl::scheduler::{Scheduler, LinearScheduler};
use bake_rl::env::gym::BatchedGymnasiumEnvironmentConfig;
use bake_rl::deep::prelude::*;
use bake_rl::logger::{CsvSink, JsonLineSink, LogCollector, StdoutSink};
use burn::prelude::*;
use burn::nn::*;
use burn::nn::activation::{Activation, ActivationConfig};
use burn::optim::*;

use std::time::Instant;

pub fn main() {
    let s = Instant::now();

    // set seed and device
    let seed: u64 = 120;
    let device = Device::default();
    device.seed(seed);

    // the log collector with two sinks: stdout and json line
    let mut collector = LogCollector::new();
    let stdout = StdoutSink::new("PPO - LunarLander Log");
    let json = JsonLineSink::new("log.jsonl").unwrap();
    let mut sink = (stdout, json);

    // state (hyperparameters) for PPO
    let mut state =
        PPOState {
            gamma: 0.99,
            c_e: 0.02,
            c_c: 0.0, 
            eps: 0.2,
            advantage: AdvantageEstimator::Gae { lambda: 0.95 },
            loss_fn: LossFn::MseLoss,
        };
    // batched `LunarLander-v4` environment (same as that of Gymnasium's vectorized environment)
    let env = BatchedGymnasiumEnvironmentConfig::lunar_lander().seed(seed).init(16, &device);
    // wrap it with `BatchedRecordEpisodeStatistics`, which records various environment statistics
    let env = BatchedRecordEpisodeStatistics::new(env, 100);

    // the network for actor and critic (separated)
    let mut ac = TestNet::new(vec![env.obs_space().shape()[1], 128, env.action_space().n()], ActivationConfig::Relu, &device);
    // learning rates for actor and critic
    let lr_a = 1e-3;
    let lr_c = 1e-2;
    // optimizers for actor and critic
    let mut opt_a = AdamConfig::new().init();
    let mut opt_c = AdamConfig::new().init();

    // rollout buffer
    let mut buffer = RolloutBuffer::new(256);
    // shuffler for minibatch
    let sampler = ShuffleSampler;
    // the `Tape` struct. It manages environment step, autoreset and creates transition for us.
    // currently, the autorest mode is true
    let mut tape = BatchedTape::new(env, true);

    let total_steps = 100000;
    // linear scheduler for entropy coefficient of `PPOState`
    let c_e_sch = LinearScheduler::new(state.c_e, 0.002, total_steps, 1.0);

    for count in 0..total_steps {
        // compute the action distribution
        let dist = ac.dist(tape.obs.clone(), tape.constraint.clone());
        // sample the action from distribution
        let action = dist.sample();
        // take environment step
        let (mut t, _) = tape.step(action.clone());
        // insert the log probability of action into transition using the typed key
        t.insert(batched_key::log_prob, dist.log_probs(action)).unwrap();

        buffer.push(t);

        if buffer.is_full() {
            // empty the buffer and retrieve batches
            let mut batch = buffer.pop();
            // compute the advantage and return from currnet actor-critic and batch
            let (adv, ret) = state.advantage.normalized_advantage(&ac, batch.clone(), state.gamma);
            // insert the computed advantage and return into ibatch using the typed key
            batch.insert(batched_key::adv, adv).unwrap(); batch.insert(batched_key::ret, ret).unwrap();
            // flatten the batch shape of batch, so that the sampler picks random sample from any environment
            let batch = batch.flatten();
            for _ in 0..4 {
                // sample minibatch using the sampler
                for minibatch in sampler.iter(128, &batch, &device) {
                    // compute the ppo loss
                    let (net, loss) = ppo_loss(&state, ac, minibatch.sample);
                    // update the actor-critic network
                    ac = net.update(loss.clone(), lr_a, lr_c, &mut opt_a, &mut opt_c);
                    // record to collector
                    collector.record_mean(2, "loss", loss.loss);
                    collector.record_mean(2, "value_loss", loss.value_loss);
                    collector.record_mean(2, "entropy", loss.entropy);
                    collector.record_mean(2, "approx_kl", loss.approx_kl);
                    collector.record_mean(2, "clip_fraction", loss.clip_fraction);
                }
            }
        }

        if count % 5000 == 0 {
            // log
            collector.record(1, "ep/reward_mean", tape.env().reward_mean());
            collector.record(1, "ep/length_mean", tape.env().length_mean());
            collector.record(1, "ep/time_mean", tape.env().time_mean());
            collector.record(-1, "elapsed time", s.elapsed().as_secs_f64());
            collector.dump_to(count, &mut sink).expect("unexpected error");
        }
        // schedule entropy coefficient
        state.c_e = c_e_sch.value(count) as f32;
    }

    // create single `LunarLander-v4` environment, with `render_mode="human"`
    let env = BatchedGymnasiumEnvironmentConfig::lunar_lander().kwarg("render_mode", "human").init(1, &device);

    // here, we control the reset by ourselves
    let mut tape = BatchedTape::new(env, false);
    for _ in 0..5 {
        loop {
            // sample the best action
            let action = ac.dist(tape.obs.clone(), tape.constraint.clone()).mode();
            tape.step(action);
            if tape.done().clone().into_scalar() {
                tape.reset(None);
                break;
            }
        }
    }
}

#[derive(Module, Debug)]
pub struct TestNet {
    a_lv: Vec<Linear>,
    c_lv: Vec<Linear>,
    activation: Activation
}

// this attribute macro creates actor-critic network with separated encoder and categorical distribution
#[actor_critic(distribution = Categorical)]
impl TestNet {
    pub fn new(dims: Vec<usize>, activation: ActivationConfig, device: &Device) -> Self {
        let n = dims.len();
        let mut a_lv = Vec::with_capacity(n);
        let mut c_lv = Vec::with_capacity(n);
        for i in 0..(n - 1) {
            a_lv.push(LinearConfig::new(dims[i], dims[i + 1]).init(device));
            if i == n - 2 {
                c_lv.push(LinearConfig::new(dims[i], 1).init(device));
            } else {
                c_lv.push(LinearConfig::new(dims[i], dims[i + 1]).init(device));
            }
        }

        Self {
            a_lv,
            c_lv,
            activation: activation.init(device),
        }
    }

    pub fn actor(&self, mut obs: Tensor<2>) -> Tensor<2> {
        let n = self.a_lv.len();
        for i in 0..(n - 1) {
            obs = self.activation.forward(self.a_lv[i].forward(obs));
        }
        obs = self.a_lv[n - 1].forward(obs);
        obs
    }

    pub fn critic(&self, mut obs: Tensor<2>) -> Tensor<1> {
        let n = self.c_lv.len();
        for i in 0..(n - 1) {
            obs = self.activation.forward(self.c_lv[i].forward(obs));
        }
        obs = self.c_lv[n - 1].forward(obs);
        obs.squeeze_dim(1)
    }
}
```


## License
Licensed under the [MIT License](LICENSE).