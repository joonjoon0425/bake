//! batched managed environment
use crate::env::BatchedEnvironment;
use crate::env::space::BatchedSpace;

use super::dynamics::BatchedDynamics;
use super::observation::BatchedObservationManager;
use super::constraint::BatchedConstraintManager;
use super::reward::BatchedRewardManager;
use super::termination::BatchedTerminationManager;

use burn::prelude::*;

/// `BatchedManagedEnviroment` struct
/// - combine the components and control termination, reward, constraint and observation without additional compile
pub struct BatchedManagedEnvironment<D, O, C, R, T>
where 
    D: BatchedDynamics,
    O: BatchedObservationManager<D::State>,
    C: BatchedConstraintManager<D::State>,
    R: BatchedRewardManager<D::State>,
    T: BatchedTerminationManager<D::State>,
{
    dynamics: D,
    obs_manager: O,
    constraint_manager: C,
    reward_manager: R,
    termination_manager: T,

    obs_space: O::ObsSpace,
    action_space: D::ActionSpace,

    n_envs: usize,
    device: Device,
}

impl<D, O, C, R, T> BatchedManagedEnvironment<D, O, C, R, T>
where 
    D: BatchedDynamics,
    O: BatchedObservationManager<D::State>,
    C: BatchedConstraintManager<D::State>,
    R: BatchedRewardManager<D::State>,
    T: BatchedTerminationManager<D::State>,
{
    /// create `ManagedEnvironment` directly
    /// # Warning
    /// - recommanded to not use this function directly; Implement a struct with `EnvironmentConfig` and use this function inside `EnvironmentConfig::init`
    pub fn new(dynamics: D, obs_manager: O, constraint_manager: C, reward_manager: R, termination_manager: T, obs_space: O::ObsSpace, action_space: D::ActionSpace) -> Self {
        assert!(obs_space.n_batches() == action_space.n_batches(), "`BatchedManagedEnvironment::new`: obs_space and action_space n_batches mismatch");
        assert!(obs_space.device() == action_space.device(), "`BatchedManagedEnvironment::new`: obs_space and action_space device mismatch");
        let n_envs = obs_space.n_batches();
        let device = obs_space.device();

        Self {
            dynamics, obs_manager, constraint_manager, reward_manager, termination_manager,
            obs_space, action_space,
            n_envs,
            device,
        }
    }
}

/// references and mutable references
impl<D, O, C, R, T> BatchedManagedEnvironment<D, O, C, R, T>
where 
    D: BatchedDynamics,
    O: BatchedObservationManager<D::State>,
    C: BatchedConstraintManager<D::State>,
    R: BatchedRewardManager<D::State>,
    T: BatchedTerminationManager<D::State>,
{
    /// return the reference of current dynamics
    pub fn dynamics(&self) -> &D {
        &self.dynamics
    }

    /// return the reference of observation manager
    pub fn obs_manager(&self) -> &O {
        &self.obs_manager
    }

    /// return the reference of constraint manager
    pub fn constraint_manager(&self) -> &C {
        &self.constraint_manager
    }

    /// return the reference of reward manager
    pub fn reward_manager(&self) -> &R {
        &self.reward_manager
    }

    /// return the reference of termination manager
    pub fn termination_manager(&self) -> &T {
        &self.termination_manager
    }

    /// return the mutable reference of current dynamics
    pub fn dynamics_mut(&mut self) -> &mut D {
        &mut self.dynamics
    }

    /// return the mutable reference of observation manager
    pub fn obs_manager_mut(&mut self) -> &mut O {
        &mut self.obs_manager
    }

    /// return the mutable reference of constraint manager
    pub fn constraint_manager_mut(&mut self) -> &mut C {
        &mut self.constraint_manager
    }

    /// return the mutable reference of reward manager
    pub fn reward_manager_mut(&mut self) -> &mut R {
        &mut self.reward_manager
    }

    /// return the mutable reference of termination manager
    pub fn termination_manager_mut(&mut self) -> &mut T {
        &mut self.termination_manager
    }
}

impl<D, O, C, R, T> BatchedEnvironment for BatchedManagedEnvironment<D, O, C, R, T>
where 
    D: BatchedDynamics,
    O: BatchedObservationManager<D::State>,
    C: BatchedConstraintManager<D::State>,
    R: BatchedRewardManager<D::State>,
    T: BatchedTerminationManager<D::State>,
{
    type ObsSpace = O::ObsSpace;
    type ActionSpace = D::ActionSpace;
    type Reward = R::Reward;
    type Constraint = C::Constraint;
    type Info = ();

    fn device(&self) -> Device {
        self.device.clone()
    }

    fn n_envs(&self) -> usize {
        self.n_envs
    }

    fn obs_space(&self) -> &Self::ObsSpace {
        &self.obs_space
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn reset(&mut self, mask: Option<Tensor<1, Bool>>) -> ((<Self::ObsSpace as BatchedSpace>::Element, Self::Constraint), Self::Info) {
        self.dynamics.reset(mask);

        let state = self.dynamics.state();
        let obs = self.obs_manager.obs(state);
        let constraint = self.constraint_manager.constraint(state);

        ((obs, constraint), ())
    }

    fn step(&mut self, action: <Self::ActionSpace as BatchedSpace>::Element) -> ((<Self::ObsSpace as BatchedSpace>::Element, Self::Constraint), Self::Reward, Tensor<1, Bool>, Tensor<1, Bool>, Self::Info) {
        self.dynamics.step(action);
        
        let state = self.dynamics.state();

        let obs = self.obs_manager.obs(state);
        let constraint = self.constraint_manager.constraint(state);
        let reward = self.reward_manager.reward(state);
        let (ter, tru) = self.termination_manager.termination_truncation(state);

        ((obs, constraint), reward, ter, tru, ())
    }
}