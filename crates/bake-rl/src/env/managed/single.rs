//! single managed environment
use crate::env::Environment;
use crate::env::space::Space;

use super::dynamics::Dynamics;
use super::observation::ObservationManager;
use super::constraint::ConstraintManager;
use super::reward::RewardManager;
use super::termination::TerminationManager;

/// `ManagedEnviroment` struct
/// - combine the components and control termination, reward, constraint and observation without additional compile
pub struct ManagedEnvironment<D, O, C, R, T>
where 
    D: Dynamics,
    O: ObservationManager<D::State>,
    C: ConstraintManager<D::State>,
    R: RewardManager<D::State>,
    T: TerminationManager<D::State>,
{
    dynamics: D,
    obs_manager: O,
    constraint_manager: C,
    reward_manager: R,
    termination_manager: T,

    obs_space: O::ObsSpace,
    action_space: D::ActionSpace,
}

impl<D, O, C, R, T> ManagedEnvironment<D, O, C, R, T>
where 
    D: Dynamics,
    O: ObservationManager<D::State>,
    C: ConstraintManager<D::State>,
    R: RewardManager<D::State>,
    T: TerminationManager<D::State>,
{
    /// create `ManagedEnvironment` directly
    /// # Warning
    /// - recommanded to not use this function directly; Implement a struct with `EnvironmentConfig` and use this function inside `EnvironmentConfig::init`
    pub fn new(dynamics: D, obs_manager: O, constraint_manager: C, reward_manager: R, termination_manager: T, obs_space: O::ObsSpace, action_space: D::ActionSpace) -> Self {
        Self {
            dynamics, obs_manager, constraint_manager, reward_manager, termination_manager,
            obs_space, action_space,
        }
    }
}

/// references and mutable references
impl<D, O, C, R, T> ManagedEnvironment<D, O, C, R, T>
where 
    D: Dynamics,
    O: ObservationManager<D::State>,
    C: ConstraintManager<D::State>,
    R: RewardManager<D::State>,
    T: TerminationManager<D::State>,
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

impl<D, O, C, R, T> Environment for ManagedEnvironment<D, O, C, R, T>
where 
    D: Dynamics,
    O: ObservationManager<D::State>,
    C: ConstraintManager<D::State>,
    R: RewardManager<D::State>,
    T: TerminationManager<D::State>,
{
    type ObsSpace = O::ObsSpace;
    type ActionSpace = D::ActionSpace;
    type Reward = R::Reward;
    type Constraint = C::Constraint;
    type Info = ();

    fn obs_space(&self) -> &Self::ObsSpace {
        &self.obs_space
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn reset(&mut self) -> ((<Self::ObsSpace as Space>::Element, Self::Constraint), Self::Info) {
        self.dynamics.reset();

        let state = self.dynamics.state();
        let obs = self.obs_manager.obs(state);
        let constraint = self.constraint_manager.constraint(state);

        ((obs, constraint), ())
    }

    fn step(&mut self, action: <Self::ActionSpace as Space>::Element) -> ((<Self::ObsSpace as Space>::Element, Self::Constraint), Self::Reward, bool, bool, Self::Info) {
        self.dynamics.step(action);
        
        let state = self.dynamics.state();

        let obs = self.obs_manager.obs(state);
        let constraint = self.constraint_manager.constraint(state);
        let reward = self.reward_manager.reward(state);
        let (ter, tru) = self.termination_manager.termination_truncation(state);

        ((obs, constraint), reward, ter, tru, ())
    }
}