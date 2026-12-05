use redb::ReadableTable;
use redb::{Database, ReadableDatabase, TableDefinition};

const TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("t");
const COMMITS: u64 = 200;

fn allocated_pages(db: &Database) -> u64 {
    let txn = db.begin_write().unwrap();
    let pages = txn.stats().unwrap().allocated_pages();
    txn.abort().unwrap();
    pages
}

// An empty durable commit that records the allocator state.
fn barrier(db: &Database) {
    let mut txn = db.begin_write().unwrap();
    txn.set_quick_repair(true);
    txn.commit().unwrap();
}

fn write(db: &Database, key: u64, byte: u8, quick_repair: bool) {
    let mut txn = db.begin_write().unwrap();
    txn.set_quick_repair(quick_repair);
    {
        let mut table = txn.open_table(TABLE).unwrap();
        table.insert(key, [byte; 2048].as_slice()).unwrap();
    }
    txn.commit().unwrap();
}

fn seeded() -> (tempfile::NamedTempFile, Database) {
    let file = tempfile::NamedTempFile::new().unwrap();
    let db = Database::create(file.path()).unwrap();
    for key in 0..512 {
        write(&db, key, 1, true);
    }
    // Settle: the superseded states of the seeding commits are freed by these.
    for _ in 0..4 {
        barrier(&db);
    }
    (file, db)
}

#[test]
fn pinned_reader_does_not_retain_superseded_allocator_states() {
    let (_file, db) = seeded();
    let before = allocated_pages(&db);
    let reader = db.begin_read().unwrap();
    for _ in 0..COMMITS {
        barrier(&db);
    }
    let pinned = allocated_pages(&db).saturating_sub(before);
    drop(reader);
    // A commit's own state plus the one it supersedes, and the system-tree pages around them
    // (freed tables, master tree), independent of how many commits ran.
    assert!(
        pinned <= 16,
        "{COMMITS} quick-repair commits under one pinned reader retained {pinned} pages"
    );
    let mut db = db;
    assert!(db.check_integrity().unwrap());
}

#[test]
fn pinned_reader_still_protects_its_data_pages() {
    let (_file, db) = seeded();
    let before = allocated_pages(&db);
    let reader = db.begin_read().unwrap();
    for round in 0..COMMITS {
        write(&db, round % 512, 2, true);
    }
    // Every overwritten leaf stays allocated for the reader ...
    let pinned = allocated_pages(&db).saturating_sub(before);
    assert!(
        pinned >= COMMITS,
        "data pages superseded under a pinned reader were freed: {pinned} retained"
    );
    // ... which still sees its snapshot.
    let table = reader.open_table(TABLE).unwrap();
    for key in 0..512 {
        assert_eq!(
            table.get(key).unwrap().unwrap().value(),
            [1u8; 2048].as_slice()
        );
    }
    drop(table);
    drop(reader);
    let mut db = db;
    assert!(db.check_integrity().unwrap());
    let table = db.begin_read().unwrap().open_table(TABLE).unwrap();
    for key in 0..COMMITS {
        assert_eq!(
            table.get(key).unwrap().unwrap().value(),
            [2u8; 2048].as_slice()
        );
    }
}

#[test]
fn ephemeral_savepoint_restore_after_quick_repair_commits() {
    let (_file, db) = seeded();
    let savepoint = db.begin_write().unwrap().ephemeral_savepoint().unwrap();
    for round in 0..COMMITS {
        write(&db, round % 512, 3, true);
        barrier(&db);
    }
    let mut txn = db.begin_write().unwrap();
    txn.set_quick_repair(true);
    txn.restore_savepoint(&savepoint).unwrap();
    txn.commit().unwrap();
    drop(savepoint);
    let mut db = db;
    assert!(db.check_integrity().unwrap());
    let table = db.begin_read().unwrap().open_table(TABLE).unwrap();
    for key in 0..512 {
        assert_eq!(
            table.get(key).unwrap().unwrap().value(),
            [1u8; 2048].as_slice()
        );
    }
}

#[test]
fn persistent_savepoint_restore_after_quick_repair_commits() {
    let (_file, db) = seeded();
    let id = db.begin_write().unwrap();
    let savepoint_id = id.persistent_savepoint().unwrap();
    id.commit().unwrap();
    let reader = db.begin_read().unwrap();
    for round in 0..COMMITS {
        write(&db, round % 512, 4, true);
        barrier(&db);
    }
    drop(reader);
    let mut txn = db.begin_write().unwrap();
    txn.set_quick_repair(true);
    let savepoint = txn.get_persistent_savepoint(savepoint_id).unwrap();
    txn.restore_savepoint(&savepoint).unwrap();
    drop(savepoint);
    assert!(txn.delete_persistent_savepoint(savepoint_id).unwrap());
    txn.commit().unwrap();
    let mut db = db;
    assert!(db.check_integrity().unwrap());
    let table = db.begin_read().unwrap().open_table(TABLE).unwrap();
    for key in 0..512 {
        assert_eq!(
            table.get(key).unwrap().unwrap().value(),
            [1u8; 2048].as_slice()
        );
    }
}

// Crash consistency of the earlier reclamation. A backend records the file image a crash could
// leave at every sync and immediately before every header write: everything written up to that
// point reached the disk, nothing after it did. The first workload pins a reader for its whole run
// and mixes quick-repair durable commits with non-durable ones, so superseded allocator states are
// reclaimed (and their pages reused) while a crash may still fall back to the previous durable
// commit, including one that is the durable ancestor of pending non-durable commits. Each image
// must reopen through the stored allocator state (quick repair) and, with that state disregarded,
// through a full repair; both must yield a committed state no older than the last durable commit
// before the crash, an allocator that matches a rebuild, and a database that keeps working.
mod crash {
    use super::TABLE;
    use redb::{
        Database, Durability, ReadableDatabase, ReadableTable, ReadableTableMetadata,
        StorageBackend,
    };
    use std::collections::BTreeMap;
    use std::io::ErrorKind;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    // Offset of the header's flag byte (after the 9-byte magic number) and its flags.
    const GOD_BYTE: usize = 9;
    const RECOVERY_REQUIRED: u8 = 2;
    const TWO_PHASE_COMMIT: u8 = 4;
    const KEYS: u64 = 48;
    const ROUNDS: u64 = 40;

    type State = BTreeMap<u64, u64>;

    #[derive(Debug, Default)]
    struct Recorder {
        live: Vec<u8>,
        recording: bool,
        // (image, index of the newest durable state committed before the image was taken)
        images: Vec<(Vec<u8>, usize)>,
    }

    #[derive(Clone, Debug)]
    struct RecordingBackend {
        state: Arc<Mutex<Recorder>>,
        durable_floor: Arc<AtomicUsize>,
    }

    impl StorageBackend for RecordingBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            Ok(self.state.lock().unwrap().live.len() as u64)
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            let state = self.state.lock().unwrap();
            let offset = usize::try_from(offset).unwrap();
            if offset + out.len() > state.live.len() {
                return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into());
            }
            out.copy_from_slice(&state.live[offset..offset + out.len()]);
            Ok(())
        }

        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            let mut state = self.state.lock().unwrap();
            state.live.resize(usize::try_from(len).unwrap(), 0);
            Ok(())
        }

        fn sync_data(&self) -> Result<(), redb::BackendError> {
            let mut state = self.state.lock().unwrap();
            if state.recording {
                let image = state.live.clone();
                let floor = self.durable_floor.load(Ordering::SeqCst);
                state.images.push((image, floor));
            }
            Ok(())
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            let mut state = self.state.lock().unwrap();
            let offset = usize::try_from(offset).unwrap();
            if offset == 0 && state.recording {
                let image = state.live.clone();
                let floor = self.durable_floor.load(Ordering::SeqCst);
                state.images.push((image, floor));
            }
            if offset + data.len() > state.live.len() {
                state.live.resize(offset + data.len(), 0);
            }
            state.live[offset..offset + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct ImageBackend(Mutex<Vec<u8>>);

    impl StorageBackend for ImageBackend {
        fn len(&self) -> Result<u64, redb::BackendError> {
            Ok(self.0.lock().unwrap().len() as u64)
        }

        fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), redb::BackendError> {
            let data = self.0.lock().unwrap();
            let offset = usize::try_from(offset).unwrap();
            if offset + out.len() > data.len() {
                return Err(std::io::Error::from(ErrorKind::UnexpectedEof).into());
            }
            out.copy_from_slice(&data[offset..offset + out.len()]);
            Ok(())
        }

        fn set_len(&self, len: u64) -> Result<(), redb::BackendError> {
            self.0
                .lock()
                .unwrap()
                .resize(usize::try_from(len).unwrap(), 0);
            Ok(())
        }

        fn sync_data(&self) -> Result<(), redb::BackendError> {
            Ok(())
        }

        fn write(&self, offset: u64, data: &[u8]) -> Result<(), redb::BackendError> {
            let mut image = self.0.lock().unwrap();
            let offset = usize::try_from(offset).unwrap();
            if offset + data.len() > image.len() {
                image.resize(offset + data.len(), 0);
            }
            image[offset..offset + data.len()].copy_from_slice(data);
            Ok(())
        }
    }

    fn value(round: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![u8::try_from(round % 251).unwrap(); len];
        bytes[..8].copy_from_slice(&round.to_le_bytes());
        bytes
    }

    fn commit(
        db: &Database,
        state: &mut State,
        key: u64,
        round: u64,
        durable: bool,
        quick_repair: bool,
    ) {
        let mut txn = db.begin_write().unwrap();
        if durable {
            txn.set_quick_repair(quick_repair);
        } else {
            txn.set_durability(Durability::None).unwrap();
        }
        {
            let mut table = txn.open_table(TABLE).unwrap();
            // Varying sizes make the leaves split and merge, so freed pages get reused.
            let len = 512 + usize::try_from((round * 977) % 3000).unwrap();
            table.insert(key, value(round, len).as_slice()).unwrap();
        }
        txn.commit().unwrap();
        state.insert(key, round);
    }

    fn contents(db: &Database) -> State {
        let txn = db.begin_read().unwrap();
        let Ok(table) = txn.open_table(TABLE) else {
            return State::new();
        };
        let mut result = State::new();
        for entry in table.iter().unwrap() {
            let (key, value) = entry.unwrap();
            let bytes = value.value();
            let round = u64::from_le_bytes(bytes[..8].try_into().unwrap());
            assert_eq!(bytes[8..].iter().filter(|b| **b != bytes[8]).count(), 0);
            result.insert(key.value(), round);
        }
        assert_eq!(table.len().unwrap(), result.len() as u64);
        result
    }

    // Reopens an image, checks the recovered state and the allocator, and keeps writing.
    fn verify(image: Vec<u8>, states: &[State], floor: usize, label: &str) {
        // Names the image if the open itself panics.
        eprintln!("verifying {label}");
        let mut db = Database::builder()
            .create_with_backend(ImageBackend(Mutex::new(image)))
            .unwrap_or_else(|e| panic!("{label}: reopen failed: {e}"));
        let recovered = contents(&db);
        assert!(
            states[floor..].contains(&recovered),
            "{label}: recovered a state that is not a committed one at or after the durable floor"
        );
        assert!(
            db.check_integrity()
                .unwrap_or_else(|e| panic!("{label}: integrity check failed: {e}")),
            "{label}: the recovered allocator state differs from a full rebuild"
        );
        let mut state = recovered;
        for round in 0..8 {
            commit(&db, &mut state, round % KEYS, 10_000 + round, true, true);
        }
        assert_eq!(contents(&db), state, "{label}: writes after recovery");
        assert!(
            db.check_integrity().unwrap(),
            "{label}: after further writes"
        );
    }

    // The committed states of one recorded run, in commit order, and the durable floor the
    // recorder stamps on every image.
    struct Run {
        state: State,
        states: Vec<State>,
        durable_floor: Arc<AtomicUsize>,
    }

    impl Run {
        fn write(
            &mut self,
            db: &Database,
            key: u64,
            round: u64,
            durable: bool,
            quick_repair: bool,
        ) {
            commit(db, &mut self.state, key, round, durable, quick_repair);
            self.states.push(self.state.clone());
            if durable {
                self.mark_durable();
            }
        }

        // A durable commit that removes `keys`, without quick repair (a 1-phase commit).
        fn remove(&mut self, db: &Database, keys: impl IntoIterator<Item = u64>) {
            let mut txn = db.begin_write().unwrap();
            txn.set_quick_repair(false);
            {
                let mut table = txn.open_table(TABLE).unwrap();
                for key in keys {
                    table.remove(key).unwrap();
                    self.state.remove(&key);
                }
            }
            txn.commit().unwrap();
            self.states.push(self.state.clone());
            self.mark_durable();
        }

        // An empty durable commit, like a group-commit barrier.
        fn barrier(&self, db: &Database, quick_repair: bool) {
            let mut txn = db.begin_write().unwrap();
            txn.set_quick_repair(quick_repair);
            txn.commit().unwrap();
            self.mark_durable();
        }

        // A crash after this point must not recover a state older than the newest one.
        fn mark_durable(&self) {
            self.durable_floor
                .store(self.states.len() - 1, Ordering::SeqCst);
        }
    }

    // Loads KEYS records, records every image `workload` leaves, and verifies each image as
    // written (quick repair) and with its allocator state disregarded (full repair).
    fn record_and_verify(min_images: usize, workload: impl FnOnce(&Database, &mut Run)) {
        let recorder = Arc::new(Mutex::new(Recorder::default()));
        let mut run = Run {
            state: State::new(),
            states: vec![State::new()],
            durable_floor: Arc::new(AtomicUsize::new(0)),
        };
        let backend = RecordingBackend {
            state: recorder.clone(),
            durable_floor: run.durable_floor.clone(),
        };
        {
            let db = Database::builder().create_with_backend(backend).unwrap();
            for key in 0..KEYS {
                run.write(&db, key, key, true, true);
            }
            recorder.lock().unwrap().recording = true;
            workload(&db, &mut run);
            // The crash happens before the clean close, which is not recorded.
            recorder.lock().unwrap().recording = false;
        }
        let images = std::mem::take(&mut recorder.lock().unwrap().images);
        assert!(images.len() > min_images, "only {} images", images.len());
        for (index, (image, floor)) in images.into_iter().enumerate() {
            let mut full_repair = image.clone();
            full_repair[GOD_BYTE] &= !TWO_PHASE_COMMIT;
            full_repair[GOD_BYTE] |= RECOVERY_REQUIRED;
            let states = &run.states;
            verify(image, states, floor, &format!("image {index} (as written)"));
            verify(
                full_repair,
                states,
                floor,
                &format!("image {index} (full repair)"),
            );
        }
    }

    #[test]
    fn crash_images_recover_with_quick_and_full_repair() {
        let rounds = usize::try_from(ROUNDS).unwrap();
        record_and_verify(4 * rounds, |db, run| {
            let reader = db.begin_read().unwrap();
            for round in KEYS..KEYS + ROUNDS {
                run.write(db, round % KEYS, round, true, true);
                for step in 1..3 {
                    run.write(db, (round * 7 + step) % KEYS, round, false, true);
                }
                run.barrier(db, true);
            }
            drop(reader);
        });
    }

    // The same checks under a harder mix: durable commits with and without quick repair (the
    // latter are 1-phase commits), zero to three non-durable commits per round, durable 1-phase
    // delete bursts, and a reader that is dropped halfway (so epilogues run with no reader) and
    // pinned again later.
    #[test]
    fn crash_images_recover_under_mixed_durability_and_repinning() {
        let rounds = usize::try_from(ROUNDS).unwrap();
        record_and_verify(8 * rounds, |db, run| {
            let mut reader = Some(db.begin_read().unwrap());
            for round in KEYS..KEYS + 2 * ROUNDS {
                if round == KEYS + ROUNDS / 2 {
                    reader = None;
                }
                if round == KEYS + ROUNDS {
                    reader = Some(db.begin_read().unwrap());
                }
                run.write(db, round % KEYS, round, true, round % 3 != 0);
                for step in 1..=round % 4 {
                    run.write(db, (round * 7 + step) % KEYS, round, false, true);
                }
                if round % 5 == 0 {
                    run.remove(db, (0..4).map(|k| (round + k) % KEYS));
                }
                run.barrier(db, round % 2 == 0);
            }
            drop(reader);
        });
    }
}
