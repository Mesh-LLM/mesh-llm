const GUARD_BYTES: usize = 64;
const GUARD: u8 = 0xa5;

pub(super) fn words(values: &[u16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn guarded_bytes(live: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(live.len() + GUARD_BYTES);
    bytes.extend_from_slice(live);
    bytes.extend(std::iter::repeat_n(GUARD, GUARD_BYTES));
    bytes
}

pub(super) fn guarded_outputs(residual: &[u16], poison: u16, in_place: bool) -> (Vec<u8>, Vec<u8>) {
    let residual_live = words(residual);
    let residual_bytes = guarded_bytes(&residual_live);
    let output_bytes = if in_place {
        residual_bytes.clone()
    } else {
        guarded_bytes(&words(&vec![poison; residual.len()]))
    };
    (residual_bytes, output_bytes)
}
