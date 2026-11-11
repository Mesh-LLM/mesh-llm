use super::*;

const BUFFER: Resource = Resource {
    kind: ResourceKind::Buffer,
    identity: 1,
};

#[test]
fn reused_raw_pointer_has_distinct_physical_lifetimes() {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(16);
    let first = owner.buffers.borrow()[&16];
    owner.freed_buffer(16, 0);
    owner.acquired_buffer(16);
    assert_ne!(first, owner.buffers.borrow()[&16]);
    owner.freed_buffer(16, 0);
    owner.destroyed_context(0);
    drop(owner);
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(snapshot.counts(ResourceKind::Buffer).acquired, 2);
    assert_eq!(snapshot.counts(ResourceKind::Buffer).released, 2);
    assert!(snapshot.releases_balanced(&[ResourceKind::Buffer, ResourceKind::Context]));
}

#[test]
fn physical_free_failure_survives_successful_context_destruction() {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(16);
    owner.freed_buffer(16, 201);
    owner.destroyed_context(0);
    drop(owner);
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(
        snapshot.counts(ResourceKind::Buffer),
        Counts {
            acquired: 1,
            released: 0,
            failed_releases: 1,
        }
    );
    assert_eq!(snapshot.counts(ResourceKind::Context).released, 1);
    assert_eq!(snapshot.cleanup_errors().len(), 1);
    assert!(snapshot.cleanup_errors()[0].contains("201"));
    assert!(!snapshot.releases_balanced(&[ResourceKind::Context]));
}

#[test]
fn failed_context_destruction_and_skipped_free_remain_observable() {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(16);
    owner.error("buffer free skipped", "context activation failed");
    owner.destroyed_context(201);
    drop(owner);
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(snapshot.counts(ResourceKind::Buffer).released, 0);
    assert_eq!(snapshot.counts(ResourceKind::Buffer).failed_releases, 0);
    assert_eq!(snapshot.counts(ResourceKind::Context).failed_releases, 1);
    assert_eq!(snapshot.cleanup_errors().len(), 2);
    assert!(!snapshot.releases_balanced(&[ResourceKind::Context]));
}

#[test]
fn mapping_anomalies_prevent_a_clean_receipt() {
    let observer = Observer::default();
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(16);
    owner.acquired_buffer(16);
    owner.freed_buffer(32, 0);
    owner.freed_buffer(16, 0);
    owner.freed_buffer(16, 0);
    owner.destroyed_context(0);
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(snapshot.counts(ResourceKind::Buffer).acquired, 1);
    assert_eq!(snapshot.counts(ResourceKind::Buffer).released, 1);
    assert_eq!(snapshot.cleanup_errors().len(), 3);
    assert!(!snapshot.releases_balanced(&[ResourceKind::Buffer]));
}

#[test]
fn nested_scopes_restore_observer_after_unwind() {
    let outer = Observer::default();
    let inner = Observer::default();
    outer.scope(|| {
        let result = std::panic::catch_unwind(|| inner.scope(|| panic!("scope unwind")));
        assert!(result.is_err());
        let owner = Ownership::acquired_context(Observer::active().unwrap());
        owner.destroyed_context(0);
    });
    assert!(Observer::active().is_none());
    assert_eq!(
        outer
            .snapshot()
            .unwrap()
            .counts(ResourceKind::Context)
            .acquired,
        1
    );
    assert_eq!(
        inner
            .snapshot()
            .unwrap()
            .counts(ResourceKind::Context)
            .acquired,
        0
    );
}

#[test]
fn identity_exhaustion_is_sticky_without_fabricating_acquisition() {
    let observer = Observer::default();
    observer.state.lock().unwrap().next_identity = u64::MAX;
    let owner = Ownership::acquired_context(observer.clone());
    owner.acquired_buffer(16);
    let snapshot = observer.snapshot().unwrap();
    assert!(snapshot.overflowed());
    assert_eq!(snapshot.counts(ResourceKind::Context).acquired, 0);
    assert_eq!(snapshot.counts(ResourceKind::Buffer).acquired, 0);
    assert_eq!(snapshot.cleanup_errors().len(), 2);
}

#[test]
fn retained_observer_preserves_releases_after_owner_drop() {
    let observer = Observer::default();
    {
        let owner_observer = observer.clone();
        owner_observer.acquire(BUFFER).unwrap();
        owner_observer
            .release(BUFFER, ReleaseOutcome::Succeeded)
            .unwrap();
    }
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(
        snapshot.counts(ResourceKind::Buffer),
        Counts {
            acquired: 1,
            released: 1,
            failed_releases: 0,
        }
    );
    assert!(snapshot.releases_balanced(&[ResourceKind::Buffer]));
}

#[test]
fn outstanding_resource_survives_owner_drop_and_snapshot_is_detached() {
    let observer = Observer::default();
    {
        let owner_observer = observer.clone();
        owner_observer.acquire(BUFFER).unwrap();
    }
    let before = observer.snapshot().unwrap();
    assert_eq!(before.counts(ResourceKind::Buffer).acquired, 1);
    assert_eq!(before.counts(ResourceKind::Buffer).released, 0);
    assert!(!before.releases_balanced(&[ResourceKind::Buffer]));
    observer.release(BUFFER, ReleaseOutcome::Succeeded).unwrap();
    assert_eq!(before.counts(ResourceKind::Buffer).released, 0);
    assert!(
        observer
            .snapshot()
            .unwrap()
            .releases_balanced(&[ResourceKind::Buffer])
    );
}

#[test]
fn failed_release_preserves_ownership_and_failure_after_later_success() {
    let observer = Observer::default();
    observer.acquire(BUFFER).unwrap();
    observer.release(BUFFER, ReleaseOutcome::Failed).unwrap();
    let failed = observer.snapshot().unwrap();
    assert_eq!(
        failed.counts(ResourceKind::Buffer),
        Counts {
            acquired: 1,
            released: 0,
            failed_releases: 1,
        }
    );
    assert!(!failed.releases_balanced(&[ResourceKind::Buffer]));
    observer.release(BUFFER, ReleaseOutcome::Succeeded).unwrap();
    let after = observer.snapshot().unwrap();
    assert_eq!(after.counts(ResourceKind::Buffer).released, 1);
    assert_eq!(after.counts(ResourceKind::Buffer).failed_releases, 1);
    assert!(!after.releases_balanced(&[ResourceKind::Buffer]));
}

#[test]
fn duplicate_and_unknown_releases_remain_visible_without_reducing_ownership() {
    let observer = Observer::default();
    observer.acquire(BUFFER).unwrap();
    assert_eq!(
        observer.acquire(BUFFER),
        Err(AccountingError::DuplicateAcquisition)
    );
    observer.release(BUFFER, ReleaseOutcome::Succeeded).unwrap();
    for outcome in [ReleaseOutcome::Succeeded, ReleaseOutcome::Failed] {
        assert_eq!(
            observer.release(BUFFER, outcome),
            Err(AccountingError::DuplicateRelease)
        );
        assert_eq!(
            observer.release(
                Resource {
                    kind: ResourceKind::Context,
                    ..BUFFER
                },
                outcome,
            ),
            Err(AccountingError::UnknownRelease)
        );
    }
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(snapshot.counts(ResourceKind::Buffer).acquired, 1);
    assert_eq!(snapshot.counts(ResourceKind::Buffer).released, 1);
    assert_eq!(snapshot.duplicate_acquisitions(), 1);
    assert_eq!(snapshot.duplicate_releases(), 2);
    assert_eq!(snapshot.unknown_releases(), 2);
    assert!(!snapshot.releases_balanced(&[ResourceKind::Buffer]));
}

#[test]
fn balance_requires_nonzero_acquisition_for_every_claimed_class() {
    let observer = Observer::default();
    assert!(!observer.snapshot().unwrap().releases_balanced(&[]));
    assert!(
        !observer
            .snapshot()
            .unwrap()
            .releases_balanced(&[ResourceKind::Buffer])
    );
    observer.acquire(BUFFER).unwrap();
    observer.release(BUFFER, ReleaseOutcome::Succeeded).unwrap();
    assert!(
        !observer
            .snapshot()
            .unwrap()
            .releases_balanced(&[ResourceKind::Buffer, ResourceKind::Graph])
    );
}

#[test]
fn overflow_is_sticky_and_does_not_wrap_or_record_acquisition() {
    let observer = Observer::default();
    observer.state.lock().unwrap().snapshot.counts.insert(
        ResourceKind::Buffer,
        Counts {
            acquired: u64::MAX,
            released: u64::MAX,
            failed_releases: 0,
        },
    );
    assert_eq!(observer.acquire(BUFFER), Err(AccountingError::Overflow));
    let snapshot = observer.snapshot().unwrap();
    assert!(snapshot.overflowed());
    assert_eq!(snapshot.counts(ResourceKind::Buffer).acquired, u64::MAX);
    assert!(!snapshot.releases_balanced(&[ResourceKind::Buffer]));
    assert_eq!(
        observer.release(BUFFER, ReleaseOutcome::Succeeded),
        Err(AccountingError::UnknownRelease)
    );
}

#[test]
fn concurrent_observers_preserve_distinct_lifetimes() {
    let observer = Observer::default();
    std::thread::scope(|scope| {
        for identity in 0..4 {
            let observer = &observer;
            scope.spawn(move || {
                let resource = Resource { identity, ..BUFFER };
                observer.acquire(resource).unwrap();
                observer
                    .release(resource, ReleaseOutcome::Succeeded)
                    .unwrap();
            });
        }
    });
    let snapshot = observer.snapshot().unwrap();
    assert_eq!(snapshot.counts(ResourceKind::Buffer).acquired, 4);
    assert_eq!(snapshot.counts(ResourceKind::Buffer).released, 4);
    assert!(snapshot.releases_balanced(&[ResourceKind::Buffer]));
}
