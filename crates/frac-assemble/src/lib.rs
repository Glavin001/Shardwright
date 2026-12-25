//! From cells to structural fragments: the asset with its typed interfaces
//! ([`assemble`]), the Level-1 segmentation by fracture modes ([`level1`])
//! and the repair of groups that are not manifold ([`manifold`]).
//!
//! These stages read and write no files, so they also build for browsers
//! (`frac-web`). `frac-pipeline` runs them as part of a bake.

pub mod assemble;
pub mod level1;
pub mod manifold;
