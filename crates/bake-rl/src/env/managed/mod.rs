//! managed environments: create environments with composable components

pub mod dynamics;

pub mod observation;
pub mod constraint;
pub mod reward;
pub mod termination;

mod batched;
mod single;

pub use batched::BatchedManagedEnvironment;
pub use single::ManagedEnvironment;