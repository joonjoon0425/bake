//! constraint manager component of managed environment

use crate::data::BatchOps;

/// constraint manager component for managed environment
pub trait ConstraintManager<State> {
    /// constraint type
    type Constraint: Clone;

    /// return the constraint
    fn constraint(&self, state: &State) -> Self::Constraint;
}

/// constraint manager component for batched managed environment
pub trait BatchedConstraintManager<State> {
    /// constraint type
    type Constraint: BatchOps;

    /// return the constraint
    fn constraint(&self, state: &State) -> Self::Constraint;
}