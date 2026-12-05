use redb::ReadableTable;
use redb::{Database, ReadableDatabase, TableDefinition};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("t");
const KEYS: u64 = 20_000;
// Mirrors MAX_FREED_PAGES_RECLAIMED_PER_COMMIT in src/transactions.rs.
const BUDGET_PAGES: u64 = 4096;

fn free_pages(db: &Database) -> u64 {
    let txn = db.begin_write().unwrap();
    let stats = txn.stats().unwrap();
    let pages = stats.fragmented_bytes() / stats.page_size() as u64;
    txn.abort().unwrap();
    pages
}

fn update(db: &Database, rng: &mut u64, writes: usize) {
    let value = [7u8; 1024];
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        for _ in 0..writes {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            table.insert(*rng % KEYS, value.as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
}

/// Builds a backlog: holds a reader across `commits` updating commits, then drops it.
fn backlog(db: &Database, rng: &mut u64, commits: usize) {
    let value = [7u8; 1024];
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(TABLE).unwrap();
        for key in 0..KEYS {
            table.insert(key, value.as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    let reader = db.begin_read().unwrap();
    for _ in 0..commits {
        update(db, rng, 64);
    }
    drop(reader);
}

#[test]
fn first_commit_after_reader_release_frees_a_bounded_slice() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let db = Database::create(file.path()).unwrap();
    let mut rng = 88172645463325252u64;
    backlog(&db, &mut rng, 1500);

    let before = free_pages(&db);
    update(&db, &mut rng, 1);
    let first = free_pages(&db).saturating_sub(before);
    // A durable commit has two reclamation passes (the commit and its post-commit
    // epilogue), each bounded by the budget plus at most one transaction's pages.
    assert!(
        first <= 3 * BUDGET_PAGES,
        "one commit freed {first} pages of the backlog; bound is about {BUDGET_PAGES}"
    );

    // The rest must follow: the backlog is far larger than one budget.
    let mut drained = first;
    for _ in 0..2000 {
        let at = free_pages(&db);
        update(&db, &mut rng, 1);
        drained += free_pages(&db).saturating_sub(at);
    }
    assert!(
        drained > 10 * BUDGET_PAGES,
        "backlog did not drain: {drained} pages freed after release"
    );
    let mut db = db;
    assert!(db.check_integrity().unwrap());
}

#[test]
fn partially_drained_backlog_survives_reopen() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut rng = 88172645463325252u64;
    {
        let db = Database::create(file.path()).unwrap();
        backlog(&db, &mut rng, 1500);
        // Only part of the backlog is processed before the database is closed.
        update(&db, &mut rng, 1);
    }
    let mut db = Database::create(file.path()).unwrap();
    assert!(db.check_integrity().unwrap());
    for _ in 0..2000 {
        update(&db, &mut rng, 1);
    }
    assert!(db.check_integrity().unwrap());
    let value = db
        .begin_read()
        .unwrap()
        .open_table(TABLE)
        .unwrap()
        .get(KEYS - 1)
        .unwrap()
        .map(|v| v.value().len());
    assert_eq!(value, Some(1024));
    // A full compaction still drains whatever is left.
    db.compact(redb::CompactionMode::Balanced).unwrap();
    assert!(db.check_integrity().unwrap());
}
