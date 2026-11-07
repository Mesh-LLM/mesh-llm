//! The triple entry declines chunks that the default path runs on the large tile.

use super::triple_declines;

/// Attention Q|gate, K and V output widths of Qwen3.8-27B.
const QKV: [usize; 3] = [12_288, 1024, 1024];

#[test]
fn triple_declines_at_and_above_the_large_threshold() {
    for rows in [512, 513, 1024, 2048] {
        assert!(triple_declines(Some(512), rows, QKV), "{rows}");
    }
    assert!(triple_declines(Some(9), 9, QKV));
    // Q alone taking the large tile is enough, even when K/V would not pair on it.
    assert!(triple_declines(Some(512), 512, [12_288, 1024, 640]));
}

#[test]
fn triple_is_offered_below_the_large_threshold() {
    for rows in [9, 64, 106, 128, 511] {
        assert!(!triple_declines(Some(512), rows, QKV), "{rows}");
    }
    assert!(!triple_declines(Some(1024), 1023, QKV));
}

#[test]
fn triple_is_offered_at_every_row_count_with_large_off() {
    for rows in [9, 106, 511, 512, 1024, 2048] {
        assert!(!triple_declines(None, rows, QKV), "{rows}");
    }
}
