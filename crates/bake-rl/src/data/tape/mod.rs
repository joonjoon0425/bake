//! `Tape` and `BatchedTape`, which manages environment step, reset and creates transition for user

mod batched;
pub use batched::BatchedTape;

mod single;
pub use single::Tape;