//! SQLite-space-maintenance tests independent of higher-layer table ownership.

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use crate::{Clock, LogStore};

#[derive(Default)]
struct TestClock(AtomicU64);

impl Clock for TestClock {
    fn now(&self) -> String {
        let instant = self.0.fetch_add(1, Ordering::Relaxed);
        format!("2025-01-01T00:00:{instant:02}Z")
    }
}

fn open_store() -> (LogStore, tempfile::TempDir) {
    let directory = tempfile::tempdir().expect("temporary log store");
    let clock: Arc<dyn Clock> = Arc::new(TestClock::default());
    let store = LogStore::open(directory.path(), clock).expect("open log store");
    (store, directory)
}

fn insert_expired_audit_entry(store: &LogStore) {
    store
        .conn()
        .execute(
            "INSERT INTO audit_entries (entry_id, occurred_at, actor, action) VALUES (?, ?, ?, ?)",
            rusqlite::params!["expired-audit", "2024-01-01T00:00:00Z", "system", "cleanup"],
        )
        .expect("insert expired audit entry");
}

fn page_count(store: &LogStore) -> i64 {
    store
        .conn()
        .query_row("PRAGMA page_count", [], |row| row.get(0))
        .expect("SQLite page count")
}

#[test]
fn new_store_reports_zero_reclaimed_pages_when_nothing_can_be_reclaimed() {
    let (store, _directory) = open_store();
    let auto_vacuum: i64 = store
        .conn()
        .query_row("PRAGMA auto_vacuum", [], |row| row.get(0))
        .expect("new store auto-vacuum mode");
    assert_eq!(auto_vacuum, 2);

    store
        .conn()
        .execute_batch("PRAGMA analysis_limit = 400; PRAGMA optimize;")
        .expect("prepare optimizer metadata");
    let before = page_count(&store);
    let maintenance = store
        .maintain_space_after_cleanup()
        .expect("bounded maintenance");
    let after = page_count(&store);

    assert_eq!(maintenance.incremental_vacuum_pages, 0);
    assert_eq!(maintenance.incremental_vacuum_pages as i64, before - after);
}

#[test]
fn new_store_reports_actual_nonzero_page_count_reduction() {
    let (store, _directory) = open_store();
    let detail = "x".repeat(32 * 1024);
    {
        let mut connection = store.conn();
        let transaction = connection.transaction().expect("bulk insert transaction");
        for index in 0..128 {
            transaction
                .execute(
                    "INSERT INTO audit_entries \
                     (entry_id, occurred_at, actor, action, detail_json) \
                     VALUES (?, ?, ?, ?, ?)",
                    rusqlite::params![
                        format!("reclaim-{index}"),
                        "2024-01-01T00:00:00Z",
                        "system",
                        "cleanup",
                        detail,
                    ],
                )
                .expect("insert reclaimable audit entry");
        }
        transaction.commit().expect("commit reclaimable pages");
        connection
            .execute("DELETE FROM audit_entries", [])
            .expect("delete reclaimable audit entries");
    }

    let before = page_count(&store);
    let maintenance = store
        .maintain_space_after_cleanup()
        .expect("bounded maintenance");
    let after = page_count(&store);

    assert!(maintenance.incremental_vacuum_pages > 0);
    assert_eq!(
        maintenance.incremental_vacuum_pages as i64,
        before - after,
        "outcome must report measured physical page reclamation"
    );
}

#[test]
fn legacy_auto_vacuum_none_cleanup_remains_correct_without_full_vacuum() {
    let directory = tempfile::tempdir().expect("temporary legacy database root");
    let database = directory.path().join("log_store.db");
    let connection = rusqlite::Connection::open(&database).expect("create legacy database");
    connection
        .execute_batch("PRAGMA auto_vacuum = NONE;")
        .expect("set legacy auto-vacuum mode");
    drop(connection);

    let clock: Arc<dyn Clock> = Arc::new(TestClock::default());
    let store = LogStore::open(directory.path(), clock).expect("open legacy store");
    let auto_vacuum: i64 = store
        .conn()
        .query_row("PRAGMA auto_vacuum", [], |row| row.get(0))
        .expect("legacy auto-vacuum mode");
    assert_eq!(auto_vacuum, 0);

    insert_expired_audit_entry(&store);
    store
        .cascade_cleanup_before("2025-01-01T00:00:00Z")
        .expect("legacy cleanup");
    assert_eq!(
        store
            .maintain_space_after_cleanup()
            .expect("safe legacy maintenance")
            .incremental_vacuum_pages,
        0
    );
    assert_eq!(
        store
            .conn()
            .query_row("SELECT COUNT(*) FROM audit_entries", [], |row| row
                .get::<_, i64>(0))
            .expect("expired legacy audit entry removed"),
        0
    );
}

fn fill_and_delete(store: &LogStore) {
    let detail = "x".repeat(32 * 1024);
    let mut connection = store.conn();
    let transaction = connection.transaction().expect("bulk insert transaction");
    for index in 0..128 {
        transaction
            .execute(
                "INSERT INTO audit_entries (entry_id, occurred_at, actor, action, detail_json) \
                 VALUES (?, '2024-01-01T00:00:00Z', 'system', 'cleanup', ?)",
                rusqlite::params![format!("bulk-{index}"), detail],
            )
            .expect("insert bulk audit entry");
    }
    transaction.commit().expect("commit bulk rows");
    connection
        .execute("DELETE FROM audit_entries", [])
        .expect("delete bulk rows");
}

fn file_len(store: &LogStore) -> u64 {
    std::fs::metadata(store.db_path())
        .expect("database file")
        .len()
}

#[test]
fn reclaim_shrinks_new_and_legacy_stores_after_a_catch_up() {
    for legacy in [false, true] {
        let directory = tempfile::tempdir().expect("temporary log store root");
        if legacy {
            let connection = rusqlite::Connection::open(directory.path().join("log_store.db"))
                .expect("create legacy database");
            connection
                .execute_batch("PRAGMA auto_vacuum = NONE;")
                .expect("set legacy auto-vacuum mode");
        }
        let clock: Arc<dyn Clock> = Arc::new(TestClock::default());
        let store = LogStore::open(directory.path(), clock).expect("open store");
        fill_and_delete(&store);
        assert!(store.truncate_write_ahead_log().expect("checkpoint"));
        let before = file_len(&store);

        assert!(
            !store
                .reclaim_free_space(1024 * 1024, 0)
                .expect("too much live data to rewrite online")
        );
        assert!(
            store
                .reclaim_free_space(1024 * 1024, u64::MAX)
                .expect("reclaim")
        );
        assert!(store.truncate_write_ahead_log().expect("checkpoint"));

        assert!(
            file_len(&store) < before / 4,
            "legacy={legacy}: {} -> {}",
            before,
            file_len(&store)
        );
    }
}

#[test]
fn reclaim_leaves_a_mostly_live_or_small_free_list_alone() {
    let (store, _directory) = open_store();
    insert_expired_audit_entry(&store);
    assert!(
        !store
            .reclaim_free_space(1024 * 1024, u64::MAX)
            .expect("no-op")
    );
}

#[test]
fn truncating_checkpoint_reports_a_reader_as_incomplete_then_completes() {
    let (store, _directory) = open_store();
    insert_expired_audit_entry(&store);
    store
        .conn()
        .busy_timeout(std::time::Duration::from_millis(10))
        .expect("short busy timeout");
    let reader = rusqlite::Connection::open(store.db_path()).expect("reader connection");
    reader
        .execute_batch("BEGIN; SELECT COUNT(*) FROM audit_entries;")
        .expect("hold a read transaction");
    store
        .conn()
        .execute("DELETE FROM audit_entries", [])
        .expect("write past the reader snapshot");

    assert!(!store.truncate_write_ahead_log().expect("busy checkpoint"));
    reader.execute_batch("COMMIT;").expect("release reader");
    assert!(store.truncate_write_ahead_log().expect("checkpoint"));
}
