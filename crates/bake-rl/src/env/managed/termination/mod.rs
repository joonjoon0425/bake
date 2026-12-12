//! termination component of managed environment
use burn::prelude::*;

/// termination manager component of managed environment
pub trait TerminationManager<State> {
    /// compute the termination and truncation
    fn termination_truncation(&self, state: &State) -> (bool, bool);
}

/// termination manager component of batched managed environment
pub trait BatchedTerminationManager<State> {
    /// compute the termination and truncation
    fn termination_truncation(&self, state: &State) -> (Tensor<1, Bool>, Tensor<1, Bool>);
}