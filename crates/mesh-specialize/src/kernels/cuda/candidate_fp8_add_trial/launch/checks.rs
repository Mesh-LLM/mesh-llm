pub(super) struct Readbacks<'a> {
    pub(super) input: &'a [u8],
    pub(super) weight: &'a [u8],
    pub(super) scale: &'a [u8],
    pub(super) residual: &'a [u8],
    pub(super) output: &'a [u8],
}

pub(super) struct Uploads<'a> {
    pub(super) input: &'a [u8],
    pub(super) weight: &'a [u8],
    pub(super) scale: &'a [u8],
    pub(super) residual: &'a [u8],
}

pub(super) fn inputs_unchanged(
    readbacks: Readbacks<'_>,
    uploads: Uploads<'_>,
    in_place: bool,
) -> bool {
    readbacks.input == uploads.input
        && readbacks.weight == uploads.weight
        && readbacks.scale == uploads.scale
        && if in_place {
            readbacks.residual == readbacks.output
        } else {
            readbacks.residual == uploads.residual
        }
}

#[cfg(test)]
#[path = "checks/tests.rs"]
mod tests;
