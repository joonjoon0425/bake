//! frequently used data types and traits

// pub mod batchable;
// pub use batchable::Batchable;
pub mod buffer;
pub mod batch_ops;
pub mod dict;
pub mod transition;
pub mod shaped;
pub mod tape;

pub use shaped::{
    Shaped,
};

pub use dict::{
    BatchedDict, BatchedDictLeaf, batched_key,
};

pub use batch_ops::BatchOps;
pub use bake_rl_macros::BatchOps;

pub use transition::{
    BatchedTransition, Transition
};