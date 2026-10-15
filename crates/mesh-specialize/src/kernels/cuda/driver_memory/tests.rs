use super::*;

#[test]
fn categories_track_live_and_peak_when_buffers_are_freed() {
    // Given independent categories and overlapping allocations.
    let memory = Accounting::default();
    let target = Attribution::new(Category::TargetKv, 100);
    let draft = Attribution::new(Category::DraftKv, 40);
    let arena = Attribution::new(Category::Arena, 60);
    memory.allocate(target);
    memory.allocate(draft);
    memory.allocate(arena);

    // When a buffer is freed and a different category reaches its own peak.
    memory.free(target);
    memory.allocate(Attribution::new(Category::Other, 80));

    // Then the total is the concurrent peak, not the sum of category peaks.
    let snapshot = memory.snapshot();
    assert_eq!(
        snapshot.target_kv,
        Usage {
            live_bytes: 0,
            high_water_bytes: 100
        }
    );
    assert_eq!(
        snapshot.draft_kv,
        Usage {
            live_bytes: 40,
            high_water_bytes: 40
        }
    );
    assert_eq!(
        snapshot.arena,
        Usage {
            live_bytes: 60,
            high_water_bytes: 60
        }
    );
    assert_eq!(
        snapshot.other,
        Usage {
            live_bytes: 80,
            high_water_bytes: 80
        }
    );
    assert_eq!(
        snapshot.total,
        Usage {
            live_bytes: 180,
            high_water_bytes: 200
        }
    );
}

#[test]
fn pooled_reuse_preserves_total_when_category_changes() {
    // Given a parked allocation containing KV and unrelated session state.
    let memory = Accounting::default();
    let target = Attribution {
        other_bytes: 20,
        ..Attribution::new(Category::TargetKv, 80)
    };
    memory.allocate(target);
    memory.park(target);
    assert_eq!(
        memory.snapshot().pool_parked,
        Usage {
            live_bytes: 100,
            high_water_bytes: 100
        }
    );
    let draft = Attribution::new(Category::DraftKv, 100);

    // When the same storage is reused, parked, and drained to the driver.
    memory.take(draft);
    let reused = memory.snapshot();
    memory.park(draft);
    memory.free(Attribution::new(Category::PoolParked, 100));

    // Then reuse did not allocate another 100 bytes, and drain frees exactly once.
    assert_eq!(reused.target_kv.live_bytes, 0);
    assert_eq!(reused.other.live_bytes, 0);
    assert_eq!(reused.pool_parked.live_bytes, 0);
    assert_eq!(
        reused.draft_kv,
        Usage {
            live_bytes: 100,
            high_water_bytes: 100
        }
    );
    assert_eq!(
        reused.total,
        Usage {
            live_bytes: 100,
            high_water_bytes: 100
        }
    );
    let drained = memory.snapshot();
    assert_eq!(drained.pool_parked.live_bytes, 0);
    assert_eq!(drained.draft_kv.live_bytes, 0);
    assert_eq!(
        drained.total,
        Usage {
            live_bytes: 0,
            high_water_bytes: 100
        }
    );
}

#[test]
fn reset_retains_live_weights_and_discards_loading_peak() {
    // Given persistent weights and a freed loading temporary.
    let memory = Accounting::default();
    memory.allocate(Attribution::new(Category::Weights, 1_000));
    let temporary = Attribution::new(Category::Other, 500);
    memory.allocate(temporary);
    memory.free(temporary);

    // When the session window starts and a smaller transient is allocated.
    let baseline = memory.reset();
    memory.allocate(Attribution::new(Category::Arena, 100));

    // Then the loading transient is excluded but resident weights remain live.
    assert_eq!(
        baseline.total,
        Usage {
            live_bytes: 1_000,
            high_water_bytes: 1_000
        }
    );
    assert_eq!(baseline.other.high_water_bytes, 0);
    assert_eq!(memory.snapshot().total.high_water_bytes, 1_100);
    assert_eq!(memory.snapshot().weights.live_bytes, 1_000);
}
