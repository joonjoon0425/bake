//! reward component of managed environment

use crate::data::BatchOps;

/// reward manager component of managed environment
pub trait RewardManager<State> {
    /// reward type
    type Reward: Clone;

    /// compute the reward
    fn reward(&self, state: &State) -> Self::Reward;
}

/// reward manager component of batched managed environment
pub trait BatchedRewardManager<State> {
    /// reward type
    type Reward: BatchOps;

    /// compute the reward
    fn reward(&self, state: &State) -> Self::Reward;
}