// SPDX-FileCopyrightText: 2026 Trilitech <contact@trili.tech>
//
// SPDX-License-Identifier: MIT

//! Error types for Durable Storage

use std::path::PathBuf;

use octez_riscv_data::hash::Hash;

use crate::key::Key;

/// Errors that are the result of an operational failure
///
/// These kinds of errors are fatal. When encountering such an error, there is no guarantee that the
/// used system is in a consistent state.
#[derive(Debug, thiserror::Error)]
pub enum OperationalError {
    #[error("Unable to locate commitment on disk")]
    CommitNotFound,

    #[error("Commit data is missing for a node or tree with hash {root:?}")]
    CommitDataMissing { root: Hash, source: Box<Error> },

    #[error("Commit is missing data for the value of key {key:?}")]
    CommitValueMissing { key: Key, source: Box<Error> },

    #[error(
        "Value loaded for key {key:?} hashes to {found:?}, but the node commits to {expected:?}"
    )]
    CommitValueMismatch {
        key: Key,
        expected: Hash,
        found: Hash,
    },

    #[cfg(rocksdb)]
    #[error("Unable to create checkpoint: {error}")]
    CheckpointCreationFailed { error: rocksdb::Error },

    #[error("Could not create directory {path}: {error}")]
    DirCreationFailed {
        path: PathBuf,
        error: std::io::Error,
    },

    #[error("Failed to remove directory {path}: {error}")]
    DirRemovalFailed {
        path: PathBuf,
        error: std::io::Error,
    },

    #[error("Failed to publish the commit staged at {staged} as {commit}: {error}")]
    CommitPublishFailed {
        staged: PathBuf,
        commit: PathBuf,
        error: std::io::Error,
    },

    #[error("Failed to move the incomplete commit at {commit} aside to {displaced}: {error}")]
    IncompleteCommitDisplacementFailed {
        commit: PathBuf,
        displaced: PathBuf,
        error: std::io::Error,
    },

    #[error("Failed to create directory or file in {path}: {error}")]
    TempCreationFailed {
        path: PathBuf,
        error: std::io::Error,
    },

    #[cfg(rocksdb)]
    #[error("Unable to open RocksDB: {error}")]
    OpenRocksDbFailed { error: rocksdb::Error },

    #[cfg(rocksdb)]
    #[error("Failed to create column family {name}: {error}")]
    ColumnFamilyCreationFailed { name: String, error: rocksdb::Error },

    #[cfg(rocksdb)]
    #[error("RocksDB lookup failed {key:?} in {column}: {error}")]
    GetFailed {
        column: String,
        key: Vec<u8>,
        error: rocksdb::Error,
    },

    #[cfg(rocksdb)]
    #[error("RocksDB update failed {key:?} in {column}: {error}")]
    PutFailed {
        column: String,
        key: Vec<u8>,
        error: rocksdb::Error,
    },

    #[cfg(rocksdb)]
    #[error("RocksDB delete failed {key:?} in {column}: {error}")]
    DeleteFailed {
        column: String,
        key: Vec<u8>,
        error: rocksdb::Error,
    },

    #[cfg(rocksdb)]
    #[error("RocksDB merge failed {key:?} at {offset}: {error}")]
    MergeFailed {
        key: Vec<u8>,
        offset: usize,
        error: rocksdb::Error,
    },

    #[error("Unable to create worker runtime: {error}")]
    WorkerRuntimeCreationFailed { error: std::io::Error },

    #[error("Background worker thread died")]
    WorkerThreadDied,

    #[error("Error while reading from file: {error}")]
    FileReadFailed { error: std::io::Error },

    #[error("Error while writing to file: {error}")]
    FileWriteFailed { error: std::io::Error },

    #[error("The root hash of restored registry does not match the commit id.")]
    RegistryCommitMismatch,

    #[error(
        "The commit is partial: it has no root hash, so it cannot be checked out writeable, hashed, proved or upgraded"
    )]
    PartialCommit,

    #[error("This repository was opened for reading only")]
    RepositoryIsReadOnly,

    /// A node is absent from a store that has collected, so collection is the likely reason.
    ///
    /// Distinct from [`OperationalError::CommitDataMissing`] on purpose. That one means the storage
    /// is inconsistent and there is nothing to be done about it. This one means a state was being
    /// read while the nodes behind it were reclaimed, which is a hazard of holding a checkout across
    /// a collection rather than a corrupt store: checking the state out again resolves it.
    ///
    /// It cannot be told apart from a genuinely missing node with certainty - a store cannot know
    /// which of its absent keys it deleted - so this is reported wherever a collection has ever run.
    #[error(
        "Node {root:?} is absent from a store that has collected; a state was likely read while its nodes were being reclaimed"
    )]
    NodeCollected { root: Hash },

    /// The Merkle store changed identity while a commit was storing its nodes.
    ///
    /// Either a write of pending nodes failed, possibly one made by another commit, or a collection
    /// removed nodes. Either way the commit may refer to nodes that are not in the store. Committing
    /// again writes every node the commit holds.
    #[error("The Merkle store changed while this commit was storing its nodes")]
    NodesLost,

    /// A working state was committed on top of a root a collection has since dropped.
    ///
    /// A commit skips what it holds as already stored, which is only sound while the root it came
    /// from is retained: a round may have deleted part of a dropped root's subtree. Check out a
    /// retained root and apply the changes again.
    #[error("The working state's base {root:?} has been collected")]
    BaseCollected { root: Hash },

    /// The lazy resolver encountered an internally inconsistent identifier state.
    ///
    /// `LazyId` values must always hold either (though can hold both):
    /// - a hash (`id: Some(hash)`) when the value is not loaded yet, or
    /// - an in-memory value (`inner` set) when the hash has been consumed.
    ///
    /// This error indicates that the state does not satisfy that invariant and is treated as
    /// fatal because resolver logic can no longer proceed safely.
    #[error("Resolver invariant violated. Either the hash or the value of an ID must exist.")]
    ResolverInvariantViolated,

    #[error("Encountered a poisoned lock")]
    LockPoisoned,

    #[error("Error during decoding.")]
    Decoding(#[from] bincode::error::DecodeError),

    #[error("Error during encoding.")]
    Encoding(#[from] bincode::error::EncodeError),
}

/// Errors that occur because of incorrect usage
///
/// When a user provides arguments which are invalid with respect to the state that is being
/// operated on. These errors are not fatal. The state must be left in a coherent state.
#[derive(Debug, thiserror::Error)]
pub enum InvalidArgumentError {
    #[error("Key does not exist")]
    KeyNotFound,

    #[error("Key is too long")]
    KeyTooLong,

    #[error("IO requests cannot be larger than MAX_FILE_CHUNK_SIZE")]
    IoRequestTooLarge,

    #[error("Value offset too large")]
    OffsetTooLarge,

    #[error("Maximum value size exceeded")]
    ValueSizeTooLarge,

    #[error("Registry resize can only change size by one")]
    RegistryResizeTooLarge,

    #[error("Database index out of bounds")]
    DatabaseIndexOutOfBounds,
}

/// Errors that occur while collecting what a repository no longer needs
///
/// Collection is asked for a target, so it has a class of failure the rest of the storage does
/// not: the target itself can be one that cannot be collected at. That is the caller's to handle
/// rather than a sign the repository is broken, so it is kept apart from [`OperationalError`] -
/// the boundary to the node reports an operational error as a failure, and an argument error as a
/// value the caller can act on.
#[derive(Debug, thiserror::Error)]
pub enum GcError {
    #[error("Operational error: {0}")]
    Operational(#[from] OperationalError),

    #[error("Invalid argument error: {0}")]
    InvalidArgument(#[from] GcArgumentError),
}

/// Errors that occur because collection was asked for something it cannot do
///
/// Not fatal, and the repository is left as it was found. As for [`InvalidArgumentError`], these
/// describe the request rather than the state of the storage.
#[derive(Debug, thiserror::Error)]
pub enum GcArgumentError {
    /// No commit was recorded for the target, so there is no floor to retain from.
    ///
    /// Also how a target an earlier round already collected past is refused: its journal entry
    /// went with the round that passed it.
    #[error("No commit was recorded for the collection target {target}")]
    CollectionTargetNotRecorded { target: String },

    /// A registry commit is still being flushed, so the commits and nodes it will reference are not
    /// yet recorded.
    #[error("Cannot collect while registry commits are pending")]
    CommitsPending,
}

/// Errors that occur during Durable Storage operations
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Operational error: {0}")]
    Operational(#[from] OperationalError),

    #[error("Invalid argument error: {0}")]
    InvalidArgument(#[from] InvalidArgumentError),
}
