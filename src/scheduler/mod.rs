//! Continuous batching: the radix prefix cache with recurrent checkpoints (`radix`), the paged
//! KV block / recurrent slot pool (`pool`) and the swarm batcher GPU worker (`batcher`).

pub mod batcher;
pub mod pool;
pub mod radix;
pub mod suffix_draft;
