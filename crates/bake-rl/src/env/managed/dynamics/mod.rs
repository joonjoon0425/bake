//! dynamics component of managed environment
use burn::prelude::*;
use crate::env::space::{Space, BatchedSpace};

/// dynamics component of managed environment
pub trait Dynamics {
    /// state type of dynamics
    /// - used to create obervation, reward, termination etc...
    type State: Clone;
    /// action space type for dynamics
    /// - the action is used to take a step of dynamics
    /// - the 'step' here is different from the 'step' as environment
    type ActionSpace: Space;

    /// take one step with given action
    fn step(&mut self, action: <Self::ActionSpace as Space>::Element);

    /// reset the dynamics
    fn reset(&mut self);

    /// show current state
    fn state(&self) -> &Self::State;
}

/// dynamics component of batched managed environment
pub trait BatchedDynamics {
    /// state type of dynamics
    /// - used to create obervation, reward, termination etc...
    type State: Clone;
    /// action space type for dynamics
    /// - the action is used to take a step of dyanamics
    /// - the 'step' here is different from the 'step' as environment
    type ActionSpace: BatchedSpace;
    
    /// take one step with given action
    fn step(&mut self, action: <Self::ActionSpace as BatchedSpace>::Element);

    /// reset the dynamics
    fn reset(&mut self, mask: Option<Tensor<1, Bool>>);

    /// show current state
    fn state(&self) -> &Self::State;
}

pub mod grid;
// private currently
mod robot;