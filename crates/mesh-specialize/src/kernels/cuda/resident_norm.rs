mod extents;
mod norm;
#[cfg(test)]
mod row_selection;
#[cfg(test)]
mod tests;

pub(super) use norm::{Norm, Normalized, residual_add};
