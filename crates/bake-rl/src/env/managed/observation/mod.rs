//! observation component of managed environment
use crate::env::space::{Space, BatchedSpace};

/// observation manager component of managed environment
pub trait ObservationManager<State> {
    /// space of observation type
    type ObsSpace: Space;

    /// compute the observation
    fn obs(&self, state: &State) -> <Self::ObsSpace as Space>::Element;
}

/// observation manager component of batched managed environment
pub trait BatchedObservationManager<State> {
    /// space of observation type
    type ObsSpace: BatchedSpace;

    /// compute the observation
    fn obs(&self, state: &State) -> <Self::ObsSpace as BatchedSpace>::Element;
}