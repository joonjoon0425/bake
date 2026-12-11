//! # `bake-rl`: reinforcement learning framework in Rust.
//! `bake-rl` is a reinforcement learning framework in Rust, built on `burn`.
//! - components:
//!     - `core` module: core components of `bake-rl`
//!     - `kernel` module: custom kernels for `bake-rl`
//!     - `env` module: collection of reinforcement learning environments and wrappers
//!         - `gym` module: collection of Farama Foundation's gymnasium environments, binded with `PyO3`
//!     - `exploration` module: collection of exploration strategies
//!     - `logger` module: logger for `bake-rl`
//!     - `deep` module: collection of deep reinforcement learning algorithms
//!     - `linear` module: collection of TD-linear reinforcement learning algorithms
//!     - `tabular` module: collection of tabular reinforcement learning algorithms
#![warn(missing_docs)]
pub mod algorithm;
pub mod constraint;
pub mod data;
pub mod env;
pub mod exploration;
pub mod kernel;

pub mod logger;
pub mod scheduler;

/// re-exportation
extern crate self as bake_rl;
pub extern crate bake_rl_macros;
pub extern crate burn;
pub extern crate rand;

/// prelude module
pub mod prelude {
    pub use crate::algorithm::{
        deep::{
            a2c::*,
            double_dqn::*,
            dqn::*,
            ppo::*,
            reinforce::*,

            contract::*,
            distribution::*,
            nn::loss::LossFn,
            nn::Network,
            value::AdvantageEstimator,
        },
        tabular::{
            monte_carlo::*,
            n_step_sarsa::*,
            q_learning::*,
            sarsa::*,

            qtable::QTable,
        }
    };

    pub use crate::constraint::{
        DiscreteConstraint, BatchedDiscreteConstraint
    };

    pub use crate::data::{
        BatchOps,
        buffer::{ReplayBuffer, RolloutBuffer, EpisodeBuffer, BatchedEpisodeBuffer, WindowBuffer},
        buffer::sampler::{Sample, Sampler, EpochSampler},
        buffer::sampler::prioritized::PrioritizedSampler,
        buffer::sampler::uniform::UniformSampler,
        buffer::sampler::shuffle::ShuffleSampler,
        
        BatchedDict, BatchedDictLeaf, batched_key, Shaped,
        dict::key, dict::Dict, dict::DictLeaf,
        
        tape::BatchedTape, tape::Tape,

        Transition, BatchedTransition,
    };

    pub use crate::exploration::{
        BatchedBoltzmann, Boltzmann,
        BatchedEpsilonGreedy, EpsilonGreedy,
        BatchedGreedy, Greedy,
    };

    pub use crate::env::{BatchedEnvironment, BatchedEnvironmentConfig, Environment, EnvironmentConfig};

    pub use bake_rl_macros::{actor_critic, policy, qnet};
}