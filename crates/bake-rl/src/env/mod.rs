//! environment implementations and wrappers

pub mod space;
pub mod space_transform;
pub mod composable;

mod batched;
mod single;

pub mod wrapper;

pub mod collections;

pub use batched::{BatchedEnvironment, BatchedEnvironmentConfig};
pub use single::{Environment, EnvironmentConfig};