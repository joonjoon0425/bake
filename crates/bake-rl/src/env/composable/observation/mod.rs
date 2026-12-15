//! observation manager trait

use crate::env::space::Space;

/// observation manager
pub trait ObservationManager<Ctx> {
    /// the observation space type
    type ObsSpace: Space;

    /// get observation
    fn obs(&self, ctx: &Ctx) -> <Self::ObsSpace as Space>::Element;
}