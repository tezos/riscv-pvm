// SPDX-FileCopyrightText: 2025 Trilitech <contact@trili.tech>
//
// SPDX-License-Identifier: MIT

//! Repository management for the Durable Storage

use std::collections::HashSet;
use std::io::Read;
use std::io::Seek;
use std::io::SeekFrom;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;

use octez_riscv_data::hash::Hash;
use tempfile::TempDir;

use crate::commit::CommitId;
use crate::errors::OperationalError;
use crate::journal;
use crate::journal::JournalEntry;
use crate::journal::Seq;
#[cfg(rocksdb)]
use crate::merkle_store::MerkleStore;
use crate::storage::StoreId;

/// The default of [`RepositoryConfig::node_cache_capacity`].
///
/// The smallest capacity that keeps most of the throughput gained over RocksDB's own 32 MiB in the
/// Etherlink lifecycle benchmark, at 1,000 transfers per block drawn with a Zipf exponent of 0.7.
/// The figures are in the message of the commit that set it.
const DEFAULT_NODE_CACHE_CAPACITY: usize = 1 << 30;

/// How a repository is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepositoryConfig {
    /// Capacity in bytes of the block cache for Merkle node bodies.
    pub node_cache_capacity: usize,
}

impl Default for RepositoryConfig {
    fn default() -> Self {
        Self {
            node_cache_capacity: DEFAULT_NODE_CACHE_CAPACITY,
        }
    }
}

/// The [`DirectoryManager`] represents the root directory where commitments & internal data should
/// be stored.
///
/// # Clone implementation
///
/// This structure stores paths internally. Cloning those is safe as this structure imposes no
/// ownership over the paths. The [`tempfile`] crate provides safe APIs to create temporary
/// directories without naming conflicts, so we don't need to worry about that here.
#[derive(Clone)]
pub struct DirectoryManager {
    /// Directory prefix for [`crate::database::Database`] instances (temporary)
    temp_databases_dir: PathBuf,

    /// Directory prefix for [`crate::database::Database`] commitments
    database_commits_dir: PathBuf,

    /// Directory prefix for [`crate::registry::Registry`] commitments
    registry_commits_dir: PathBuf,

    /// Directory holding registry-wide data, including the commit journal
    registries_dir: PathBuf,

    /// Directory holding the repository-wide Merkle node store
    merkle_dir: PathBuf,

    /// The repository's Merkle node store, held open for as long as this handle lives.
    ///
    /// Held rather than opened per use so that the databases of a repository share one instance
    /// that stays open, instead of one that closes when the last database drops and is reopened by
    /// the next. Cloning a handle shares the store, as it shares everything else here.
    #[cfg(rocksdb)]
    merkle: std::sync::Arc<MerkleStore>,

    /// Registry commits started through this handle or its clones but not yet complete.
    pending_commits: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl DirectoryManager {
    /// Instantiate a new [`DirectoryManager`] at the given `path`.
    ///
    /// - If the folder does not exist, it will be created and the [`DirectoryManager`] will be
    ///   empty.
    /// - If the folder exists, it will assume a valid repository for the paths managed.
    pub fn new(path: &Path) -> Result<Self, OperationalError> {
        Self::with_config(path, RepositoryConfig::default())
    }

    /// Like [`DirectoryManager::new`], with the Merkle node store opened as `config` describes.
    ///
    /// The store is shared by every handle onto the repository in this process, so if one is
    /// already open, the configuration it was opened with stands.
    pub fn with_config(
        path: &Path,
        #[cfg_attr(
            not(rocksdb),
            expect(
                unused_variables,
                reason = "Only the RocksDB Merkle store is configured"
            )
        )]
        config: RepositoryConfig,
    ) -> Result<Self, OperationalError> {
        let ensure_dir_exists = |dir: &PathBuf| -> Result<(), OperationalError> {
            if !dir.exists() {
                std::fs::create_dir_all(dir).map_err(|error| {
                    OperationalError::DirCreationFailed {
                        path: dir.clone(),
                        error,
                    }
                })?;
            }

            Ok(())
        };

        let databases_dir = path.join("databases");

        // Holds temporary databases. Each database is stored as a separate directory.
        let temp_databases_dir = databases_dir.join("temporary");
        ensure_dir_exists(&temp_databases_dir)?;

        // Has the same layout as temporary databases, but for permanent databases (i.e. commits).
        let database_commits_dir = databases_dir.join("commits");
        ensure_dir_exists(&database_commits_dir)?;

        let registries_dir = path.join("registries");

        // The directory for registry commits holds files. Each file is named after the commit ID.
        let registry_commits_dir = registries_dir.join("commits");
        ensure_dir_exists(&registry_commits_dir)?;

        let merkle_dir = Self::merkle_dir_in(path);

        Ok(Self {
            temp_databases_dir,
            database_commits_dir,
            registry_commits_dir,
            registries_dir,
            #[cfg(rocksdb)]
            merkle: crate::merkle_store::open_shared(&merkle_dir, config)?,
            merkle_dir,
            pending_commits: Default::default(),
        })
    }

    /// Open an existing repository for reading, without taking its writer lock.
    ///
    /// The live Merkle store admits a single writer, so a process that is not the one writing cannot
    /// construct an ordinary handle onto a repository at all. This one reads the store instead,
    /// which any number of processes may do at once, and is how external tooling reaches a running
    /// node's storage.
    ///
    /// Reading a commit through this works as it does anywhere. What it cannot do is write nodes,
    /// which the store itself refuses; the paths this hands out are the same ones either way.
    /// The view is of the store as it stood when this was opened.
    #[cfg(rocksdb)]
    pub fn open_read_only(path: &Path) -> Result<Self, OperationalError> {
        let databases_dir = path.join("databases");
        let registries_dir = path.join("registries");

        // Nothing is created: a reader opens a repository that exists, and creating directories in
        // one it does not own is not its business.
        Ok(Self {
            temp_databases_dir: databases_dir.join("temporary"),
            database_commits_dir: databases_dir.join("commits"),
            registry_commits_dir: registries_dir.join("commits"),
            registries_dir,
            merkle: crate::merkle_store::open_read_only(&Self::merkle_dir_in(path))?,
            merkle_dir: Self::merkle_dir_in(path),
            pending_commits: Default::default(),
        })
    }

    /// Whether this handle's Merkle store may only be read.
    ///
    /// Named for the store because that is whose property it is: the store admits a single writer,
    /// and a handle that did not get it opens the store for reading instead. A [`DirectoryManager`]
    /// is a set of paths and has no mode of its own - it neither grants nor refuses writes, and
    /// this says nothing about a database already checked out, which writes to its own instance.
    #[cfg(rocksdb)]
    pub fn merkle_read_only(&self) -> bool {
        self.merkle.is_read_only()
    }

    /// Create a temporary directory suitable for a [`crate::database::Database`].
    ///
    /// Note: The folder corresponding to the returned [`TempDir`] will be deleted once the
    /// [`TempDir`] is dropped.
    pub fn temp_database_dir(&self) -> Result<TempDir, OperationalError> {
        // Use the tempfile crate to create a random directory name.
        let mut tempdir = tempfile::Builder::new();

        let tempdir = tempdir
            .prefix("db_")
            .tempdir_in(&self.temp_databases_dir)
            .map_err(|error| OperationalError::TempCreationFailed {
                path: self.temp_databases_dir.clone(),
                error,
            })?;

        Ok(tempdir)
    }

    /// Obtain the path to the commit directory for the given commit ID.
    pub fn database_commit_dir(&self, id: &CommitId) -> PathBuf {
        self.database_commits_dir.join(id.hex_encode())
    }

    /// Generate the path for a registry commit file provided its commit ID.
    pub fn registry_commit_file(&self, id: &CommitId) -> PathBuf {
        self.registry_commits_dir.join(id.hex_encode())
    }

    /// The file recording the order in which registry commits were made.
    pub fn journal_file(&self) -> PathBuf {
        self.registries_dir.join("journal")
    }

    /// The directory holding the repository's Merkle node store.
    pub fn merkle_store_dir(&self) -> PathBuf {
        self.merkle_dir.clone()
    }

    /// Where a repository rooted at `path` keeps its Merkle node store.
    ///
    /// Available without a handle, because the store is opened when one is constructed: anything
    /// that needs to put node bodies in place has to do it before that.
    pub fn merkle_dir_in(path: &Path) -> PathBuf {
        path.join("merkle")
    }

    /// The repository's Merkle node store.
    ///
    /// Every database of the repository reads and writes nodes here, so a node reached from several
    /// of them is stored once.
    #[cfg(rocksdb)]
    pub fn merkle_store(&self) -> &std::sync::Arc<MerkleStore> {
        &self.merkle
    }

    /// Where recoverable images of the Merkle store are kept.
    pub fn merkle_slots_dir(&self) -> PathBuf {
        Self::merkle_slots_dir_in(&self.merkle_dir)
    }

    /// Where a repository whose store is at `merkle_dir` keeps its slots.
    ///
    /// Beside the store rather than inside it, so that a slot is never mistaken for part of the
    /// RocksDB directory it was taken from.
    pub fn merkle_slots_dir_in(merkle_dir: &Path) -> PathBuf {
        let mut path = merkle_dir.as_os_str().to_owned();
        path.push("-checkpoints");
        PathBuf::from(path)
    }

    /// Take a Merkle checkpoint: a recoverable image of the Merkle store, in a new slot.
    ///
    /// Ordinary committing puts a database's values in a commit directory and syncs the nodes they
    /// refer to, which is enough that a commit never outlives its nodes, but it leaves the store as
    /// the only copy of them. This is the operation that takes another, and it is deliberately the
    /// caller's to schedule: taking one bounds how much a crash costs, and reaping the one before
    /// it is what returns the disk that compaction has since made redundant.
    ///
    /// The live store carries on unchanged, and so does whatever else is using the repository: a
    /// Merkle checkpoint is a flush and a rename, and does not wait on the compaction that returns
    /// the disk a collection freed. That is [`DirectoryManager::start_reclaim`], separately.
    #[cfg(rocksdb)]
    pub fn checkpoint_merkle_store(
        &self,
    ) -> Result<crate::merkle_store::slots::SlotId, OperationalError> {
        self.merkle.take_slot(&self.merkle_slots_dir())
    }

    /// Start reclaiming the disk that collection freed, in the background.
    ///
    /// Deleting a node writes a tombstone; the bytes come back when compaction rewrites the files
    /// without it. That rewrite costs the whole store rather than the garbage, so it is
    /// deliberately neither part of collecting nor part of taking a Merkle checkpoint - both would
    /// then be as slow as the most expensive thing they could trigger.
    ///
    /// Returns immediately, and returns whether this call started one. Reads, writes and commits
    /// carry on throughout.
    #[cfg(rocksdb)]
    pub fn start_reclaim(&self) -> bool {
        self.merkle.start_compaction()
    }

    /// Whether a reclaim started by [`DirectoryManager::start_reclaim`] is still running.
    #[cfg(rocksdb)]
    pub fn is_reclaiming(&self) -> bool {
        self.merkle.is_compacting()
    }

    /// Wait for a reclaim started by [`DirectoryManager::start_reclaim`] to finish.
    ///
    /// Call before the process exits: a reclaim still running then has RocksDB torn down beneath it.
    /// Dropping the repository does not wait, so this is the only place that does.
    #[cfg(rocksdb)]
    pub fn finish_reclaim(&self) {
        self.merkle.wait_for_compaction()
    }

    /// The most recent Merkle checkpoint, which is the image recovery would open.
    #[cfg(rocksdb)]
    pub fn latest_merkle_checkpoint(
        &self,
    ) -> Result<Option<crate::merkle_store::slots::SlotId>, OperationalError> {
        crate::merkle_store::slots::latest_slot(&self.merkle_slots_dir())
    }

    /// Drop all but the `keep` most recent Merkle checkpoints, returning how many were removed.
    ///
    /// A Merkle checkpoint someone holds a lease on is left where it is, for a later round to take.
    #[cfg(rocksdb)]
    pub fn reap_merkle_checkpoints(&self, keep: usize) -> Result<usize, OperationalError> {
        crate::merkle_store::slots::reap_slots(&self.merkle_slots_dir(), keep)
    }

    /// Claim a Merkle checkpoint for reading, so that reaping leaves it alone while the lease is
    /// held.
    ///
    /// A Merkle checkpoint is an immutable image that any number of readers may open, unlike the live
    /// Merkle store, which other processes can only read through [`DirectoryManager::open_read_only`].
    #[cfg(rocksdb)]
    pub fn lease_merkle_checkpoint(
        &self,
        slot: crate::merkle_store::slots::SlotId,
    ) -> Result<crate::merkle_store::slots::SlotLease, OperationalError> {
        crate::merkle_store::slots::lease_slot(&self.merkle_slots_dir(), slot)
    }

    /// The journal open for appending, with its last whole entry and the offset just past it.
    ///
    /// Reads only the tail, since assigning the next sequence number is on the commit path and the
    /// journal grows with every commit until collection prunes it.
    fn open_journal(&self) -> Result<(std::fs::File, Option<JournalEntry>, u64), OperationalError> {
        let mut journal = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            // Explicit because entries are written in place: a torn tail is discarded by the
            // `set_len` that follows the entry written over it, not by opening.
            .truncate(false)
            .open(self.journal_file())
            .map_err(|error| OperationalError::FileWriteFailed { error })?;

        let (last, end) = journal_tail(&mut journal)?;

        Ok((journal, last, end))
    }

    /// The most recently recorded journal entry, if the repository has committed anything.
    ///
    /// Opens for reading and creates nothing, so asking what position comes next never writes to
    /// the repository - which is why this is separate from [`DirectoryManager::open_journal`]
    /// rather than a use of it.
    fn last_journal_entry(&self) -> Result<Option<JournalEntry>, OperationalError> {
        let mut journal = match std::fs::File::open(self.journal_file()) {
            Ok(journal) => journal,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(OperationalError::FileReadFailed { error }),
        };

        Ok(journal_tail(&mut journal)?.0)
    }
}

/// Persistence interface for a [`crate::registry::Registry`] repo.
pub trait RegistryRepo: Clone + Send + 'static {
    /// Read the registry manifest bytes associated with `id`.
    ///
    /// Fails with [`OperationalError::CommitNotFound`] if no manifest exists for `id`.
    fn read_registry_commit(&self, id: &CommitId) -> Result<Vec<u8>, OperationalError>;

    /// Write `bytes` as the registry manifest for `id`.
    fn write_registry_commit(&self, id: &CommitId, bytes: &[u8]) -> Result<(), OperationalError>;

    /// Record `root` as the most recently committed registry root.
    ///
    /// Called after the manifest is written, so a crash in between leaves an unrecorded manifest
    /// rather than a recorded root with nothing behind it. The commit id was never returned to the
    /// caller in that case, so nothing can reference it and collection is free to reclaim it.
    fn record_commit(&self, root: &CommitId) -> Result<Seq, OperationalError>;

    /// Every commit recorded by [`RegistryRepo::record_commit`], in the order they were recorded.
    fn read_commit_journal(&self) -> Result<Vec<JournalEntry>, OperationalError>;

    /// The position the next [`RegistryRepo::record_commit`] will use.
    ///
    /// Read before a commit writes its nodes, so they can be recorded as belonging to it. A commit
    /// that then fails leaves that position unused, which costs nothing: positions order commits
    /// and need not be contiguous.
    fn next_commit_seq(&self) -> Result<Seq, OperationalError>;

    /// Keep only the journal entries whose root is in `retained`, dropping the rest.
    ///
    /// Replaces the journal in one step, so an interrupted prune leaves either the old journal or
    /// the new one.
    fn prune_journal(&self, retained: &HashSet<CommitId>) -> Result<(), OperationalError>;

    /// Every registry commit the repository currently holds a manifest for.
    ///
    /// Unordered. Collection enumerates what is present rather than what the journal mentions, so
    /// that a manifest left behind by an interrupted commit or an interrupted collection is still
    /// found.
    fn registry_commits(&self) -> Result<Vec<CommitId>, OperationalError>;

    /// Every database commit the repository currently holds.
    ///
    /// Unordered, and enumerated from what is present for the same reason as
    /// [`RegistryRepo::registry_commits`].
    fn database_commits(&self) -> Result<Vec<CommitId>, OperationalError>;

    /// The identity of the store the repository's Merkle nodes live in.
    ///
    /// Replaced by every collection that removes a node, so an unchanged identity means nothing has
    /// been removed since it was read.
    fn merkle_store_id(&self) -> StoreId;

    /// The number of registry commits started but not yet complete, shared by clones.
    fn pending_commits(&self) -> &std::sync::atomic::AtomicU64;

    /// Remove the manifest for the registry commit `id`.
    ///
    /// Removing one that is already gone succeeds, so collection can be repeated after an
    /// interruption.
    fn remove_registry_commit(&self, id: &CommitId) -> Result<(), OperationalError>;

    /// Remove the database commit `id`.
    ///
    /// Idempotent, for the same reason as [`RegistryRepo::remove_registry_commit`].
    fn remove_database_commit(&self, id: &CommitId) -> Result<(), OperationalError>;
}

impl RegistryRepo for DirectoryManager {
    fn read_registry_commit(&self, id: &CommitId) -> Result<Vec<u8>, OperationalError> {
        let commit_path = self.registry_commit_file(id);
        std::fs::read(&commit_path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                OperationalError::CommitNotFound
            } else {
                OperationalError::FileReadFailed { error }
            }
        })
    }

    fn write_registry_commit(&self, id: &CommitId, bytes: &[u8]) -> Result<(), OperationalError> {
        let commit_path = self.registry_commit_file(id);
        std::fs::write(&commit_path, bytes)
            .map_err(|error| OperationalError::FileWriteFailed { error })
    }

    fn next_commit_seq(&self) -> Result<Seq, OperationalError> {
        Ok(match self.last_journal_entry()? {
            Some(last) => last.seq.next(),
            None => Seq::FIRST,
        })
    }

    fn record_commit(&self, root: &CommitId) -> Result<Seq, OperationalError> {
        // Opened once: the same handle reads the tail the next number comes from and writes the
        // entry that follows it.
        let (mut journal, last, end) = self.open_journal()?;

        let seq = match last {
            Some(last) => last.seq.next(),
            None => Seq::FIRST,
        };

        let entry = JournalEntry { seq, root: *root };

        journal
            .seek(SeekFrom::Start(end))
            .map_err(|error| OperationalError::FileWriteFailed { error })?;

        journal
            .write_all(&entry.encode())
            .map_err(|error| OperationalError::FileWriteFailed { error })?;

        // Truncating to the new end discards any torn bytes the entry was written over, so the
        // file stays a whole number of entries.
        journal
            .set_len(end + journal::ENTRY_BYTES as u64)
            .map_err(|error| OperationalError::FileWriteFailed { error })?;

        Ok(seq)
    }

    fn read_commit_journal(&self) -> Result<Vec<JournalEntry>, OperationalError> {
        match std::fs::read(self.journal_file()) {
            Ok(bytes) => Ok(journal::decode_entries(&bytes)),
            // A repository that has never committed has no journal, which reads as no entries
            // rather than as a failure.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(error) => Err(OperationalError::FileReadFailed { error }),
        }
    }

    fn prune_journal(&self, retained: &HashSet<CommitId>) -> Result<(), OperationalError> {
        let kept: Vec<u8> = self
            .read_commit_journal()?
            .into_iter()
            .filter(|entry| retained.contains(&entry.root))
            .flat_map(|entry| entry.encode())
            .collect();

        // Written beside the journal and renamed over it, so the replacement is atomic: a crash
        // leaves either the journal as it was or the pruned one, never a half-written mixture.
        let pending = self.journal_file().with_extension("pending");
        std::fs::write(&pending, &kept)
            .map_err(|error| OperationalError::FileWriteFailed { error })?;
        std::fs::rename(&pending, self.journal_file())
            .map_err(|error| OperationalError::FileWriteFailed { error })
    }

    fn registry_commits(&self) -> Result<Vec<CommitId>, OperationalError> {
        commit_ids_in(&self.registry_commits_dir)
    }

    fn pending_commits(&self) -> &std::sync::atomic::AtomicU64 {
        &self.pending_commits
    }

    fn merkle_store_id(&self) -> StoreId {
        cfg_if::cfg_if! {
            if #[cfg(rocksdb)] {
                self.merkle.store_id()
            } else {
                // Without RocksDB there is no shared store, and nothing collects nodes.
                StoreId::NONE
            }
        }
    }

    fn database_commits(&self) -> Result<Vec<CommitId>, OperationalError> {
        commit_ids_in(&self.database_commits_dir)
    }

    fn remove_registry_commit(&self, id: &CommitId) -> Result<(), OperationalError> {
        match std::fs::remove_file(self.registry_commit_file(id)) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(OperationalError::FileWriteFailed { error }),
        }
    }

    fn remove_database_commit(&self, id: &CommitId) -> Result<(), OperationalError> {
        let dir = self.database_commit_dir(id);
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(OperationalError::DirRemovalFailed { path: dir, error }),
        }
    }
}

/// The last whole entry in `journal`, and the offset just past it.
///
/// A trailing partial entry is a torn write, so the last whole entry is the one before it and the
/// offset is where the next entry belongs: appending past torn bytes would leave every later entry
/// misaligned.
fn journal_tail(
    journal: &mut std::fs::File,
) -> Result<(Option<JournalEntry>, u64), OperationalError> {
    let len = journal
        .metadata()
        .map_err(|error| OperationalError::FileReadFailed { error })?
        .len();
    let end = len - len % journal::ENTRY_BYTES as u64;

    let Some(last) = end.checked_sub(journal::ENTRY_BYTES as u64) else {
        return Ok((None, end));
    };

    journal
        .seek(SeekFrom::Start(last))
        .map_err(|error| OperationalError::FileReadFailed { error })?;

    let mut bytes = [0u8; journal::ENTRY_BYTES];
    journal
        .read_exact(&mut bytes)
        .map_err(|error| OperationalError::FileReadFailed { error })?;

    Ok((Some(JournalEntry::decode(&bytes)), end))
}

/// The commit ids named by the entries of `dir`.
///
/// Entries whose name is not a commit id are left alone: the durable storage does not put anything
/// else in these directories, so one that appears belongs to something else and is not ours to
/// interpret or remove.
fn commit_ids_in(dir: &Path) -> Result<Vec<CommitId>, OperationalError> {
    let entries =
        std::fs::read_dir(dir).map_err(|error| OperationalError::FileReadFailed { error })?;

    let mut ids = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| OperationalError::FileReadFailed { error })?;

        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };

        let Ok(bytes) = hex::decode(&name) else {
            continue;
        };

        let Ok(digest) = <[u8; Hash::DIGEST_SIZE]>::try_from(bytes.as_slice()) else {
            continue;
        };

        ids.push(CommitId::from(Hash::from(digest)));
    }

    Ok(ids)
}

#[cfg(test)]
mod tests {
    use octez_riscv_data::hash::Hash;
    use octez_riscv_test_utils::TestableTmpdir;

    use super::*;

    fn root(byte: u8) -> CommitId {
        CommitId::from(Hash::from([byte; Hash::DIGEST_SIZE]))
    }

    fn manager(tmp: &TestableTmpdir) -> DirectoryManager {
        DirectoryManager::new(tmp.path()).expect("creating the directory manager should succeed")
    }

    // A repository being written to can be opened for reading at the same time. The live Merkle
    // store admits a single writer, so without this a second process could not open a repository at
    // all - which is how external tooling reaches a running node.
    #[cfg(rocksdb)]
    #[test]
    fn a_reader_opens_alongside_the_writer() {
        let tmp = TestableTmpdir::new();
        let writer = manager(&tmp);

        let reader = DirectoryManager::open_read_only(tmp.path())
            .expect("a reader should open alongside the writer");

        assert!(reader.merkle_read_only());
        assert!(!writer.merkle_read_only());

        // The store is what refuses a write, and it does so where the write is asked for.
        assert!(matches!(
            reader.merkle_store().set(b"key", b"value"),
            Err(OperationalError::RepositoryIsReadOnly)
        ));

        // The writer carries on, through its own store and the journal alike.
        writer
            .merkle_store()
            .set(b"key", b"value")
            .expect("the writer should still store a node");
        writer
            .record_commit(&root(1))
            .expect("the writer should still record");
    }

    // A repository that has never committed reads as an empty journal rather than failing on the
    // missing file.
    #[test]
    fn a_fresh_repository_has_an_empty_journal() {
        let tmp = TestableTmpdir::new();

        assert!(
            manager(&tmp)
                .read_commit_journal()
                .expect("reading an absent journal should succeed")
                .is_empty()
        );
    }

    // Recorded commits are numbered from zero, in order, and read back in the order they were
    // recorded.
    #[test]
    fn commits_are_recorded_in_order() {
        let tmp = TestableTmpdir::new();
        let repo = manager(&tmp);

        let seqs: Vec<Seq> = (1..=3)
            .map(|byte| {
                repo.record_commit(&root(byte))
                    .expect("recording should succeed")
            })
            .collect();

        assert_eq!(
            seqs,
            vec![Seq::FIRST, Seq::FIRST.next(), Seq::FIRST.next().next()]
        );
        assert_eq!(
            repo.read_commit_journal().expect("reading should succeed"),
            seqs.into_iter()
                .zip(1..=3)
                .map(|(seq, byte)| JournalEntry {
                    seq,
                    root: root(byte),
                })
                .collect::<Vec<_>>()
        );
    }

    // The journal is on disk, so a repository reopened at the same path continues numbering where
    // it left off instead of restarting and colliding with recorded positions.
    #[test]
    fn numbering_continues_across_reopening() {
        let tmp = TestableTmpdir::new();

        manager(&tmp)
            .record_commit(&root(1))
            .expect("recording should succeed");
        let seq = manager(&tmp)
            .record_commit(&root(2))
            .expect("recording should succeed");

        assert_eq!(seq, Seq::FIRST.next());
        assert_eq!(
            manager(&tmp)
                .read_commit_journal()
                .expect("reading should succeed")
                .len(),
            2
        );
    }

    // A crash part-way through appending an entry leaves a partial record. Reading skips it, and
    // the next commit is numbered from the last whole entry, overwriting nothing.
    #[test]
    fn a_torn_final_entry_is_ignored_and_renumbered_over() {
        let tmp = TestableTmpdir::new();
        let repo = manager(&tmp);

        repo.record_commit(&root(1))
            .expect("recording should succeed");

        // Simulate the interrupted append of a second entry.
        let mut torn = std::fs::read(repo.journal_file()).expect("the journal should exist");
        torn.extend_from_slice(&[0xff; journal::ENTRY_BYTES - 1]);
        std::fs::write(repo.journal_file(), &torn)
            .expect("writing the torn journal should succeed");

        assert_eq!(
            repo.read_commit_journal().expect("reading should succeed"),
            vec![JournalEntry {
                seq: Seq::FIRST,
                root: root(1)
            }],
            "the partial entry should not be reported"
        );

        let seq = repo
            .record_commit(&root(2))
            .expect("recording after a torn write should succeed");
        assert_eq!(seq, Seq::FIRST.next());

        // The point of the renumbering: the torn bytes are gone, so the journal still reads as
        // whole entries. Appending past them instead would leave every later entry misaligned,
        // which reads back as a fabricated entry and a dropped tail rather than as an error.
        assert_eq!(
            repo.read_commit_journal().expect("reading should succeed"),
            vec![
                JournalEntry {
                    seq: Seq::FIRST,
                    root: root(1)
                },
                JournalEntry {
                    seq: Seq::FIRST.next(),
                    root: root(2)
                }
            ],
            "the torn entry should have been overwritten, not appended past"
        );
    }
}
