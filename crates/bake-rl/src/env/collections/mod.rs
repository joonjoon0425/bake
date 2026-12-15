//! collections of reinforcement learning environments

pub mod classic;
#[cfg(feature = "gym")]
pub mod gym;

pub mod managed;