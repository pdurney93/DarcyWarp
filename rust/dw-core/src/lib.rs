// SPDX-License-Identifier: AGPL-3.0-only
//! Double precision structured flow and its discrete adjoint.
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
pub type Result<T> = std::result::Result<T, String>;
macro_rules! ensure {
    ($cond:expr,$msg:expr) => {
        if !($cond) {
            return Err($msg.into());
        }
    };
}
mod derivatives;
mod flow;
mod history;
pub use history::HistoryResult;
pub mod land;
mod linear;
pub mod projection;
pub mod routing;
pub mod sequence;
pub mod setup;
pub mod terrain;
pub use derivatives::*;
pub use flow::*;
pub use linear::Solution;
pub use rayon::{ThreadPool, ThreadPoolBuilder};
