// SPDX-FileCopyrightText: 2025 Trilitech <contact@trili.tech>
// SPDX-FileCopyrightText: 2026 Nomadic Labs <contact@nomadic-labs.com>
//
// SPDX-License-Identifier: MIT

//! Asynchronous Merkle layer worker
//!
//! This module provides a Merkle worker that processes Merkle layer commands asynchronously in a
//! background thread. It allows non-blocking `set`, `write` and `delete` operations while still
//! providing synchronous access to `hash` and `commit` operations.

use std::collections::BTreeSet;
use std::sync::Arc;

use bytes::Bytes;
use octez_riscv_data::hash::Hash;
use octez_riscv_data::mode::Normal;
use octez_riscv_data::mode::Prove;
use tokio::runtime::Handle;
use tokio::sync::mpsc;
use tokio::sync::oneshot;
use trait_set::trait_set;

use crate::commit::CommitId;
use crate::errors::Error;
use crate::errors::InvalidArgumentError;
use crate::errors::OperationalError;
use crate::key::Key;
use crate::merkle_layer::MerkleLayer;
use crate::storage::PersistentKeyValueStore;
use crate::storage::ReadableKeyValueStore;
use crate::storage::WriteableKeyValueStore;

trait_set! {
    /// [`ReadableKeyValueStore`] that can be used in a background thread
    pub trait BackgroundReadableKeyValueStore = ReadableKeyValueStore + Send + Sync + 'static;

    /// [`WriteableKeyValueStore`] that can be used in a background thread
    pub trait BackgroundWriteableKeyValueStore = WriteableKeyValueStore + BackgroundReadableKeyValueStore;

    /// [`PersistentKeyValueStore`] that can be used in a background thread
    pub trait BackgroundPersistentKeyValueStore = PersistentKeyValueStore + BackgroundWriteableKeyValueStore;
}

/// The Merkle representation held by a Normal-mode database, selected by its key-value store
/// through [`ReadableKeyValueStore::Merkle`].
///
/// A store that can be written to needs a live tree to track the root hash of the writes made
/// against it, and hence a [`MerkleWorker`] to own that tree. A store that reads a commit in place
/// cannot change its root hash, so it needs nothing beyond the hash itself - see [`CommittedRoot`].
pub trait MerkleHandle<KV> {
    /// Obtain, and possibly calculate, the root hash of the Merkle tree.
    fn hash(&self) -> Result<Hash, OperationalError>;

    /// Snapshot the tree and enter Prove mode - see [`MerkleLayer::start_proof`].
    fn start_proof(
        &self,
        store: Arc<KV>,
    ) -> Result<MerkleLayer<KV, Prove<'static>>, OperationalError>;
}

/// A store whose Merkle representation is a live tree, owned by a [`MerkleWorker`].
///
/// That is the shape of every store a database can be written through, and it is what
/// distinguishes them from the read-only stores, which hold a [`CommittedRoot`] instead.
pub trait TreeBackedKeyValueStore: ReadableKeyValueStore<Merkle = MerkleWorker<Self>> {}

impl<KV: ReadableKeyValueStore<Merkle = MerkleWorker<KV>>> TreeBackedKeyValueStore for KV {}

/// The Merkle representation of a database that reads a commit in place.
///
/// A [`CommitId`] *is* the Merkle root hash of the database committed under it - see
/// [`MerkleLayer::commit`] - so a database that can only ever read that one commit already knows
/// its root hash, and needs neither a tree nor a worker thread to answer for it. Proving requires a
/// tree, so [`MerkleHandle::start_proof`] loads one on demand.
///
/// A database read from a partial commit has no root hash: hashing and proving it fail with
/// [`OperationalError::PartialCommit`].
#[derive(Debug, Clone, Copy)]
pub struct CommittedRoot(Option<CommitId>);

impl CommittedRoot {
    /// The root of a database read from a partial commit, which has none.
    pub(crate) fn partial() -> Self {
        Self(None)
    }

    /// The commit this database reads.
    pub(crate) fn commit_id(&self) -> Result<CommitId, OperationalError> {
        self.0.ok_or(OperationalError::PartialCommit)
    }
}

impl From<CommitId> for CommittedRoot {
    fn from(commit: CommitId) -> Self {
        Self(Some(commit))
    }
}

impl<KV: ReadableKeyValueStore> MerkleHandle<KV> for CommittedRoot {
    fn hash(&self) -> Result<Hash, OperationalError> {
        Ok(*self.commit_id()?.as_hash())
    }

    fn start_proof(
        &self,
        store: Arc<KV>,
    ) -> Result<MerkleLayer<KV, Prove<'static>>, OperationalError> {
        Ok(MerkleLayer::checkout(store, self.commit_id()?)?.start_proof())
    }
}

/// Counters for measuring what the Merkle workers do.
#[cfg(test_utils)]
pub mod stats {
    use std::cell::Cell;
    use std::sync::atomic::AtomicU64;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    /// Buckets of the node load histogram: bucket `i` counts loads of `[2^i, 2^(i+1))` ns.
    const BUCKETS: usize = 40;

    static HISTOGRAM: [AtomicU64; BUCKETS] = [const { AtomicU64::new(0) }; BUCKETS];

    thread_local! {
        /// Node loads made by this thread: count and nanoseconds.
        static LOADS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }

    /// Record one node load.
    pub(crate) fn record_node_load(elapsed: Duration) {
        let nanos = elapsed.as_nanos() as u64;
        LOADS.with(|loads| {
            let (count, total) = loads.get();
            loads.set((count + 1, total + nanos));
        });
        let bucket = (63 - nanos.max(1).leading_zeros() as usize).min(BUCKETS - 1);
        HISTOGRAM[bucket].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn thread_loads() -> (u64, u64) {
        LOADS.with(Cell::get)
    }

    /// Take the node load histogram, as `(lower bound in ns, count)` pairs.
    pub fn take_histogram() -> Vec<(u64, u64)> {
        HISTOGRAM
            .iter()
            .enumerate()
            .map(|(bucket, count)| (1u64 << bucket, count.swap(0, Ordering::Relaxed)))
            .filter(|(_, count)| *count > 0)
            .collect()
    }

    /// What one worker did since its counters were last taken.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct WorkerStats {
        pub commands: u64,
        pub node_loads: u64,
        pub node_load_nanos: u64,
        pub apply_nanos: u64,
        pub warm_nanos: u64,
        pub warm_keys: u64,
        /// Sum of the queue depths seen after each receive.
        pub depth_sum: u64,
        pub depth_max: u64,
    }

    #[derive(Debug, Default)]
    pub(crate) struct WorkerCounters {
        pub(crate) commands: AtomicU64,
        pub(crate) node_loads: AtomicU64,
        pub(crate) node_load_nanos: AtomicU64,
        pub(crate) apply_nanos: AtomicU64,
        pub(crate) warm_nanos: AtomicU64,
        pub(crate) warm_keys: AtomicU64,
        pub(crate) depth_sum: AtomicU64,
        pub(crate) depth_max: AtomicU64,
    }

    impl WorkerCounters {
        pub(crate) fn take(&self) -> WorkerStats {
            WorkerStats {
                commands: self.commands.swap(0, Ordering::Relaxed),
                node_loads: self.node_loads.swap(0, Ordering::Relaxed),
                node_load_nanos: self.node_load_nanos.swap(0, Ordering::Relaxed),
                apply_nanos: self.apply_nanos.swap(0, Ordering::Relaxed),
                warm_nanos: self.warm_nanos.swap(0, Ordering::Relaxed),
                warm_keys: self.warm_keys.swap(0, Ordering::Relaxed),
                depth_sum: self.depth_sum.swap(0, Ordering::Relaxed),
                depth_max: self.depth_max.swap(0, Ordering::Relaxed),
            }
        }
    }
}

/// Alias for the inner workings of the [`Command`] struct to make Clippy happy
type DynCommand<KV> = dyn FnOnce(&mut MerkleLayer<KV, Normal>, &mut BTreeSet<Key>) + Send;

/// Commands that will be sent to the background worker thread to manipulate the Merkle layer
///
/// # Race Conditions
///
/// As these are handled in a background thread, there are potential race conditions between the
/// background worker, and the persistence layer. The `MerkleLayer` resolves values lazily from the
/// `WriteableKeyValueStore` - and as a result can attempt to perform operations over unexpected, or
/// incorrectly shaped, values.
///
/// ## Out-of-order delete
///
/// One such race condition is that a delete operation may already have been performed in the
/// `WriteableKeyValueStore`, prior to a _previous_ write/set on that value being handled in the Merkle
/// layer. This can happen when, on the first `set/write`, the value needs to be resolved (loaded).
/// This takes time to happen - and is fully possible (if many intermediate nodes need to be resolved
/// first), that a subsequent delete operation has already been handled by the persistence layer.
///
/// This results in the write/set failing with [`OperationalError::CommitValueMissing`]. This is
/// less concerning than it first appears, however, as we know the Merkle layer will subsequently
/// handle the delete that caused the issue! Therefore, the delete does in fact restore the
/// consistency of the Merkle layer - and there is no need to crash the worker when such errors
/// occur.
///
/// ## Out-of-order set
///
/// Writes can also fail in a similar way when a subsequent `set` operation reduces the length
/// of the value stored - and the offset of the write is larger than the new value's length.
///
/// Once again, this is not as concerning as it might appear. The write may indeed fail, but the
/// subsequent set will be handled by the Merkle layer, fully overwriting any value that would have
/// been written anyway.
///
/// ## Eventual consistency
///
/// We do not wish to enforce 'full-synchronisation' on every operation - as this would lose the
/// performance gained by allowing the Merkle layer to 'catch-up' in the background thread.
///
/// The Merkle layer _will_, however, be fully-consistent at every point that matters: ie on
/// `Hash` and `Commit`. This is because synchronisation is forced on these operations - and so
/// if we encountered the above race conditions, the operation that caused (and resolves) them
/// _must_ occur before the synchronisation points. If it occurs after, then the race condition
/// cannot have happened to begin with: as all the prior operations will be fully handled first,
/// before any problematic operations can occur.
///
/// To ensure this condition is upheld, the Merkle worker tracks potentially inconsistent keys,
/// removing them once operations restoring consistency are handled. We ensure that no inconsistent
/// keys exist, when at synchronisation points.
struct Command<KV> {
    apply: Box<DynCommand<KV>>,

    /// The key whose path the command descends, if it has one.
    key: Option<Key>,
}

impl<KV> Command<KV> {
    fn with_key(key: Option<Key>, apply: Box<DynCommand<KV>>) -> Self {
        Self { apply, key }
    }

    /// Apply this command to the Merkle layer.
    fn apply(self, layer: &mut MerkleLayer<KV, Normal>, consistency: &mut BTreeSet<Key>) {
        (self.apply)(layer, consistency);
    }

    /// Construct a command that performs a [`MerkleLayer::write`].
    fn new_write(key: Key, offset: usize, value: Bytes) -> Self
    where
        KV: ReadableKeyValueStore,
    {
        Self::with_key(
            Some(key.clone()),
            Box::new(
                move |layer: &mut MerkleLayer<KV, Normal>, consistency: &mut BTreeSet<Key>| {
                    match layer.write(&key, offset, &value) {
                        Err(Error::Operational(OperationalError::CommitValueMissing {
                            key: missing_key,
                            source: _,
                        })) if key == missing_key => {
                            // mark key as inconsistent
                            consistency.insert(key);
                        }
                        Err(Error::InvalidArgument(InvalidArgumentError::OffsetTooLarge)) => {
                            // mark key as inconsistent
                            consistency.insert(key);
                        }
                        Ok(()) => {
                            consistency.remove(&key);
                        }
                        Err(error) => {
                            panic!("Writing to the Merkle layer should succeed, got {error}")
                        }
                    }
                },
            ),
        )
    }

    /// Construct a command that performs a [`MerkleLayer::set`].
    fn new_set(key: Key, value: Bytes) -> Self
    where
        KV: ReadableKeyValueStore,
    {
        Self::with_key(
            Some(key.clone()),
            Box::new(
                move |layer: &mut MerkleLayer<KV, Normal>, consistency: &mut BTreeSet<Key>| {
                    match layer.set(&key, &value) {
                        Err(OperationalError::CommitValueMissing {
                            key: missing_key,
                            source: _,
                        }) if key == missing_key => {
                            // mark key as inconsistent
                            consistency.insert(key);
                        }
                        Ok(()) => {
                            consistency.remove(&key);
                        }
                        Err(error) => {
                            panic!("Setting in the Merkle layer should succeed, got {error}")
                        }
                    }
                },
            ),
        )
    }

    /// Construct a command that performs a [`MerkleLayer::delete`].
    fn new_delete(key: Key) -> Self
    where
        KV: ReadableKeyValueStore,
    {
        Self::with_key(
            Some(key.clone()),
            Box::new(
                move |layer: &mut MerkleLayer<KV, Normal>, consistency: &mut BTreeSet<Key>| {
                    layer
                        .delete(&key)
                        .expect("Deleting from the Merkle layer should succeed.");

                    // delete always restores consistency
                    consistency.remove(&key);
                },
            ),
        )
    }

    /// Construct a command that performs a [`MerkleLayer::clone_with`].
    fn new_clone_with(
        store: Arc<KV>,
    ) -> (
        impl FnOnce() -> Result<MerkleLayer<KV, Normal>, OperationalError>,
        Self,
    )
    where
        KV: BackgroundReadableKeyValueStore,
    {
        let (sender, receiver) = oneshot::channel();

        let this = Self::with_key(
            None,
            Box::new(
                move |layer: &mut MerkleLayer<KV, Normal>, consistency: &mut BTreeSet<Key>| {
                    assert!(
                        consistency.is_empty(),
                        "Inconsistent layer on clone: {consistency:?}"
                    );

                    let result = layer.clone_with(store);
                    let _ = sender.send(result);
                },
            ),
        );

        let receive = || {
            receiver
                .blocking_recv()
                .map_err(|_error| OperationalError::WorkerThreadDied)
        };

        (receive, this)
    }

    /// Construct a command that does nothing, other than signal it has been reached.
    ///
    /// Used in benchmarks in order to split the cost of waiting for the Merkle worker
    /// to catch up from the cost of the blocking operation that is waiting for it.
    #[cfg(test_utils)]
    fn new_sync() -> (impl FnOnce() -> Result<(), OperationalError>, Self) {
        let (sender, receiver) = oneshot::channel();

        let this = Self::with_key(
            None,
            Box::new(
                move |_layer: &mut MerkleLayer<KV, Normal>, _consistency: &mut BTreeSet<Key>| {
                    let _ = sender.send(());
                },
            ),
        );

        let receive = || {
            receiver
                .blocking_recv()
                .map_err(|_error| OperationalError::WorkerThreadDied)
        };

        (receive, this)
    }

    /// Construct a command that performs a [`MerkleLayer::hash`].
    fn new_hash() -> (impl FnOnce() -> Result<Hash, OperationalError>, Self)
    where
        KV: ReadableKeyValueStore,
    {
        let (sender, receiver) = oneshot::channel();

        let this = Self::with_key(
            None,
            Box::new(
                move |layer: &mut MerkleLayer<KV, Normal>, consistency: &mut BTreeSet<Key>| {
                    assert!(
                        consistency.is_empty(),
                        "Inconsistent layer on hash: {consistency:?}"
                    );

                    let result = layer.hash();
                    let _ = sender.send(result);
                },
            ),
        );

        let receive = || {
            receiver
                .blocking_recv()
                .map_err(|_error| OperationalError::WorkerThreadDied)
        };

        (receive, this)
    }
}

/// How a worker loads the paths of queued commands ahead of applying them.
///
/// Experimental: read from `OCTEZ_NDS_WARM_BATCH` and `OCTEZ_NDS_WARM_THREADS`, and off unless
/// both are above one.
#[derive(Clone, Copy)]
struct Warming {
    /// Commands taken from the queue at a time.
    batch: usize,
    /// Threads descending the paths of a batch.
    threads: usize,
    /// Fewer keys than this are not worth the threads.
    min_keys: usize,
}

impl Warming {
    fn configured() -> Self {
        static CONFIGURED: std::sync::OnceLock<Warming> = std::sync::OnceLock::new();

        *CONFIGURED.get_or_init(|| {
            let read = |name: &str, default: usize| {
                std::env::var(name)
                    .ok()
                    .and_then(|value| value.parse().ok())
                    .unwrap_or(default)
            };
            let threads = read("OCTEZ_NDS_WARM_THREADS", 1);
            let batch = if threads > 1 {
                read("OCTEZ_NDS_WARM_BATCH", 1)
            } else {
                1
            };
            Warming {
                batch,
                threads,
                min_keys: read("OCTEZ_NDS_WARM_MIN_KEYS", 16),
            }
        })
    }

    /// Load the nodes on the paths of the keys `batch` will touch, returning how many keys were
    /// descended.
    ///
    /// Changes nothing but which nodes are loaded. Failures are dropped: the command that needs the
    /// path reports them.
    fn warm<KV: BackgroundReadableKeyValueStore>(
        self,
        layer: &MerkleLayer<KV, Normal>,
        batch: &[Command<KV>],
    ) -> usize {
        let mut keys: Vec<&Key> = batch
            .iter()
            .filter_map(|command| command.key.as_ref())
            .collect();
        // Neighbouring keys share most of their path, so each thread takes a run of them rather
        // than racing another thread to the same nodes.
        keys.sort_unstable();
        keys.dedup();

        if keys.len() < self.min_keys {
            return 0;
        }

        let per_thread = keys.len().div_ceil(self.threads);
        std::thread::scope(|scope| {
            let mut runs = keys.chunks(per_thread);
            let first = runs.next();
            for run in runs {
                scope.spawn(move || {
                    for key in run {
                        layer.warm(key);
                    }
                });
            }
            for key in first.into_iter().flatten() {
                layer.warm(key);
            }
        });

        keys.len()
    }
}

/// Merkle worker that processes commands asynchronously in a background thread
///
/// It works like the [`MerkleLayer`] but does not block on `set`, `write` and `delete` operations.
pub struct MerkleWorker<KV> {
    /// Send end of the command channel that is connected to the background worker thread
    sender: mpsc::UnboundedSender<Command<KV>>,

    #[cfg(test_utils)]
    counters: Arc<stats::WorkerCounters>,
}

impl<KV> MerkleWorker<KV> {
    /// Create a new Merkle worker with an empty Merkle tree.
    ///
    /// The provided handle is used to spawn the background worker thread.
    pub fn new(async_handle: &Handle, store: Arc<KV>) -> Self
    where
        KV: BackgroundReadableKeyValueStore,
    {
        let layer = MerkleLayer::new(store);
        MerkleWorker::from_layer(async_handle, layer)
    }

    /// Create a Merkle worker from an existing Merkle layer.
    ///
    /// The provided handle is used to spawn the background worker thread.
    pub(crate) fn from_layer(async_handle: &Handle, layer: MerkleLayer<KV, Normal>) -> Self
    where
        KV: BackgroundReadableKeyValueStore,
    {
        let (sender, receiver) = mpsc::unbounded_channel();

        #[cfg(test_utils)]
        let counters = Arc::new(stats::WorkerCounters::default());
        #[cfg(test_utils)]
        let worker_counters = counters.clone();

        async_handle.spawn(async move {
            let mut layer = layer;
            let mut consistency = BTreeSet::new();

            let mut receiver: mpsc::UnboundedReceiver<Command<KV>> = receiver;

            let warming = Warming::configured();
            let mut batch = Vec::new();

            while let Some(cmd) = receiver.recv().await {
                #[cfg(test_utils)]
                {
                    use std::sync::atomic::Ordering;

                    let depth = receiver.len() as u64;
                    worker_counters
                        .depth_sum
                        .fetch_add(depth, Ordering::Relaxed);
                    worker_counters
                        .depth_max
                        .fetch_max(depth, Ordering::Relaxed);
                }

                batch.push(cmd);
                while batch.len() < warming.batch {
                    match receiver.try_recv() {
                        Ok(cmd) => batch.push(cmd),
                        Err(_) => break,
                    }
                }

                if batch.len() > 1 {
                    #[cfg(test_utils)]
                    let start = std::time::Instant::now();

                    #[cfg_attr(
                        not(test_utils),
                        expect(unused_variables, reason = "Only the counters use it")
                    )]
                    let keys = warming.warm(&layer, &batch);

                    #[cfg(test_utils)]
                    {
                        use std::sync::atomic::Ordering;

                        worker_counters
                            .warm_nanos
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        worker_counters
                            .warm_keys
                            .fetch_add(keys as u64, Ordering::Relaxed);
                    }
                }

                for cmd in batch.drain(..) {
                    #[cfg(test_utils)]
                    let before = (stats::thread_loads(), std::time::Instant::now());

                    cmd.apply(&mut layer, &mut consistency);

                    #[cfg(test_utils)]
                    {
                        use std::sync::atomic::Ordering;

                        let ((count, nanos), start) = before;
                        let (count_after, nanos_after) = stats::thread_loads();
                        worker_counters.commands.fetch_add(1, Ordering::Relaxed);
                        worker_counters
                            .node_loads
                            .fetch_add(count_after - count, Ordering::Relaxed);
                        worker_counters
                            .node_load_nanos
                            .fetch_add(nanos_after - nanos, Ordering::Relaxed);
                        worker_counters
                            .apply_nanos
                            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
            }
        });

        MerkleWorker {
            sender,
            #[cfg(test_utils)]
            counters,
        }
    }

    /// See [`MerkleLayer::clone_with`].
    pub(crate) fn clone_with(
        &self,
        handle: &Handle,
        store: Arc<KV>,
    ) -> Result<Self, OperationalError>
    where
        KV: BackgroundReadableKeyValueStore,
    {
        let layer = self.snapshot(store)?()?;
        let worker = Self::from_layer(handle, layer);

        Ok(worker)
    }

    /// Request a clone of the Merkle layer, as it stands once every queued command is applied,
    /// sharing `store`.
    ///
    /// Returns without waiting for the worker. The returned function blocks until the clone is
    /// ready.
    pub(crate) fn snapshot(
        &self,
        store: Arc<KV>,
    ) -> Result<
        impl FnOnce() -> Result<MerkleLayer<KV, Normal>, OperationalError> + Send + 'static,
        OperationalError,
    >
    where
        KV: BackgroundReadableKeyValueStore,
    {
        let (receive, command) = Command::new_clone_with(store);
        self.sender
            .send(command)
            .map_err(|_error| OperationalError::WorkerThreadDied)?;

        Ok(receive)
    }

    /// Block until every command queued so far has been applied.
    ///
    /// Used in benchmarks in order to split the cost of waiting for the Merkle worker
    /// to catch up from the cost of the blocking operation that is waiting for it.
    #[cfg(test_utils)]
    pub(crate) fn sync(&self) -> Result<(), OperationalError> {
        let (receive, command) = Command::new_sync();
        self.sender
            .send(command)
            .map_err(|_error| OperationalError::WorkerThreadDied)?;

        receive()
    }

    /// Take this worker's counters.
    #[cfg(test_utils)]
    pub(crate) fn take_stats(&self) -> stats::WorkerStats {
        self.counters.take()
    }

    /// Non-blocking version of [`MerkleLayer::write`].
    pub(crate) fn write(
        &self,
        key: Key,
        offset: usize,
        value: Bytes,
    ) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        let command = Command::new_write(key, offset, value);
        self.sender
            .send(command)
            .map_err(|_| OperationalError::WorkerThreadDied)
    }

    /// Non-blocking version of [`MerkleLayer::set`].
    pub(crate) fn set(&self, key: Key, value: Bytes) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        let command = Command::new_set(key, value);
        self.sender
            .send(command)
            .map_err(|_| OperationalError::WorkerThreadDied)
    }

    /// Non-blocking version of [`MerkleLayer::delete`].
    pub(crate) fn delete(&self, key: Key) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        let command = Command::new_delete(key);
        self.sender
            .send(command)
            .map_err(|_| OperationalError::WorkerThreadDied)
    }

    /// Checkout a Merkle worker from an existing commit.
    ///
    /// The provided handle is used to spawn the background worker thread.
    pub(crate) fn checkout(
        async_handle: &Handle,
        store: Arc<KV>,
        commit: CommitId,
    ) -> Result<Self, OperationalError>
    where
        KV: BackgroundReadableKeyValueStore,
    {
        let layer = MerkleLayer::checkout(store, commit)?;
        let worker = MerkleWorker::from_layer(async_handle, layer);
        Ok(worker)
    }
}

impl<KV: BackgroundReadableKeyValueStore> MerkleHandle<KV> for MerkleWorker<KV> {
    fn hash(&self) -> Result<Hash, OperationalError> {
        let (receive, command) = Command::new_hash();
        self.sender
            .send(command)
            .map_err(|_| OperationalError::WorkerThreadDied)?;

        receive()
    }

    fn start_proof(
        &self,
        store: Arc<KV>,
    ) -> Result<MerkleLayer<KV, Prove<'static>>, OperationalError> {
        let layer = self.snapshot(store)?()?;

        Ok(layer.start_proof())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bytes::Bytes;
    use octez_riscv_data::mode::Normal;
    use proptest::prelude::Just;
    use proptest::prelude::Strategy;
    use proptest::prop_assert_eq;
    use tokio::runtime::Handle;

    use crate::key::KEY_MAX_SIZE;
    use crate::key::Key;
    use crate::merkle_layer::MerkleLayer;
    use crate::merkle_worker::MerkleHandle;
    use crate::merkle_worker::MerkleWorker;
    use crate::storage::WriteableKeyValueStore;
    use crate::storage::kv_test;

    fn key_strategy() -> impl Strategy<Value = Key> {
        proptest::collection::vec(proptest::arbitrary::any::<u8>(), 1..KEY_MAX_SIZE).prop_map(
            |bytes| {
                Key::new(bytes.as_slice()).expect("Creating a key from valid bytes should succeed")
            },
        )
    }

    fn value_strategy() -> impl Strategy<Value = Bytes> {
        proptest::collection::vec(proptest::arbitrary::any::<u8>(), 0..8192).prop_map(Bytes::from)
    }

    #[derive(Debug, Clone)]
    enum TestCommand {
        Write {
            key: Key,
            offset: usize,
            value: Bytes,
        },
        Set {
            key: Key,
            value: Bytes,
        },
        Delete {
            key: Key,
        },
        Hash,
        #[cfg(rocksdb)]
        Commit,
        Clone,
    }

    impl TestCommand {
        fn run<KV: super::BackgroundPersistentKeyValueStore>(
            self,
            handle: &Handle,
            repo: &KV::Repo,
            worker: &mut MerkleWorker<KV>,
            worker_store: &mut Arc<KV>,
            layer: &mut MerkleLayer<KV, Normal>,
        ) {
            match self {
                Self::Write { key, offset, value } => {
                    layer
                        .write(&key, offset, &value)
                        .expect("Write should succeed.");
                    worker.write(key, offset, value).unwrap();
                }

                Self::Set { key, value } => {
                    layer.set(&key, &value).expect("Set should succeed.");
                    worker.set(key, value).unwrap();
                }

                Self::Delete { key } => {
                    layer.delete(&key).expect("Delete should succeed.");
                    worker.delete(key).unwrap();
                }

                Self::Hash => {
                    let hash1 = worker.hash().unwrap();
                    let hash2 = layer.hash();
                    assert_eq!(hash1, hash2);
                }

                #[cfg(rocksdb)]
                Self::Commit => {
                    let options = crate::storage::StoreOptions::default().with_node_data();
                    let commit2 = layer.commit(&options).expect("Commit should succeed");
                    let commit1 = worker
                        .snapshot(worker_store.clone())
                        .and_then(|snapshot| snapshot())
                        .and_then(|mut snapshot| snapshot.commit(&options))
                        .expect("Commit should succeed");
                    assert_eq!(commit1, commit2);
                }

                Self::Clone => {
                    let persistence_layer =
                        KV::new(repo).expect("Creating a persistence layer should succeed");
                    let persistence_layer = Arc::new(persistence_layer);
                    *layer = layer.clone_with(persistence_layer);

                    let persistence_worker =
                        KV::new(repo).expect("Creating a persistence layer should succeed");
                    *worker_store = Arc::new(persistence_worker);
                    *worker = worker
                        .clone_with(handle, worker_store.clone())
                        .expect("Cloning a Merkle worker should succeed");
                }
            }
        }

        fn strategy() -> impl Strategy<Value = Self> {
            let write = (key_strategy(), value_strategy())
                // Writing to a non-zero offset requires an existing value. Rather than bookkeeping
                // keys, we just stick to a zero offset and leave testing non-zero offsets to the
                // Merkle layer tests.
                .prop_map(|(key, value)| TestCommand::Write {
                    key,
                    offset: 0,
                    value,
                });

            let set = (key_strategy(), value_strategy())
                .prop_map(|(key, value)| TestCommand::Set { key, value });

            let delete = key_strategy().prop_map(|key| TestCommand::Delete { key });

            let hash = Just(TestCommand::Hash);

            #[cfg(rocksdb)]
            let commit = Just(TestCommand::Commit);

            let clone = Just(TestCommand::Clone);

            // The frequencies are chosen to reflect a typical workload.
            cfg_if::cfg_if! {
                if #[cfg(rocksdb)] {
                    proptest::prop_oneof![
                        250 => write,
                        250 => set,
                        50 => delete,
                        10 => clone,
                        10 => hash,
                        1 => commit,
                    ]
                } else {
                    proptest::prop_oneof![
                        25 => write,
                        25 => set,
                        5 => delete,
                        1 => clone,
                        1 => hash,
                    ]
                }
            }
        }
    }

    kv_test!(commands, KV: super::BackgroundPersistentKeyValueStore,
        setup_runtime |handle, repo| = {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .build()
                .expect("Creating a Tokio runtime should succeed");
            let handle = runtime.handle().clone();
            let (_keepalive, repo) = KV::setup_repo();
            (runtime, handle, _keepalive, repo)
        },
    [
        commands in proptest::collection::vec(TestCommand::strategy(), 1..100),
    ], {
        let persistence_layer = KV::new(repo).expect("Creating a persistence layer should succeed");
        let persistence_layer = Arc::new(persistence_layer);
        let mut merkle_layer = MerkleLayer::new(persistence_layer);

        let persistence_worker = KV::new(repo).expect("Creating a persistence layer should succeed");
        let mut persistence_worker = Arc::new(persistence_worker);
        let mut merkle_worker = MerkleWorker::new(handle, persistence_worker.clone());

        for command in commands {
            command.run::<KV>(handle, repo, &mut merkle_worker, &mut persistence_worker, &mut merkle_layer);
        }

        let layer_hash = merkle_layer.hash();
        let worker_hash = merkle_worker.hash().unwrap();
        prop_assert_eq!(layer_hash, worker_hash);
    });
    // Warming the paths of a batch must leave the outcome of applying it as it would have been:
    // for keys that exist, keys that do not, deletions, writes that are rejected, and keys whose
    // path an earlier command of the batch reshapes.
    kv_test!(warming_changes_no_outcome, KV: super::BackgroundPersistentKeyValueStore, {
        use std::collections::BTreeSet;

        use super::Command;
        use super::Warming;
        use crate::storage::PersistentKeyValueStore;
        use crate::storage::TestKeyValueStoreSetup;

        let key = |i: u16| Key::new(&i.to_be_bytes()).expect("Sizes less than KEY_MAX_SIZE");
        let (_keepalive, repo) = KV::setup_repo();

        let persistence = Arc::new(KV::new(&repo).unwrap());
        let mut merkle = MerkleLayer::new(persistence.clone());
        for i in 0..500 {
            persistence.set(key(2 * i), b"value").unwrap();
            merkle.set(&key(2 * i), b"value").unwrap();
        }

        let options = crate::storage::StoreOptions::default().without_node_data();
        let commit = merkle.commit(&options).unwrap();
        persistence.commit(&repo, &commit).unwrap();

        let commands = || -> Vec<Command<KV>> {
            let mut commands = Vec::new();
            for i in 0..200 {
                // Existing and new keys alternate, so insertions rebalance the paths of later ones.
                commands.push(Command::new_set(key(3 * i), Bytes::from_static(b"new")));
                commands.push(Command::new_delete(key(5 * i)));
                commands.push(Command::new_write(key(7 * i), 2, Bytes::from_static(b"written")));
                commands.push(Command::new_write(key(11 * i), 1000, Bytes::from_static(b"far")));
            }
            commands
        };

        let checkout = || {
            let persistence = Arc::new(KV::checkout(&repo, &commit).unwrap());
            MerkleLayer::checkout(persistence, commit).unwrap()
        };
        let mut warmed = checkout();
        let mut plain = checkout();

        let warming = Warming {
            batch: usize::MAX,
            threads: 4,
            min_keys: 1,
        };
        let batch = commands();
        assert!(warming.warm(&warmed, &batch) > 0);
        assert_eq!(warmed.hash(), *commit.as_hash());

        let mut warmed_consistency = BTreeSet::new();
        for command in batch {
            command.apply(&mut warmed, &mut warmed_consistency);
        }
        let mut plain_consistency = BTreeSet::new();
        for command in commands() {
            command.apply(&mut plain, &mut plain_consistency);
        }

        assert_eq!(warmed_consistency, plain_consistency);
        assert_eq!(warmed.hash(), plain.hash());
        assert_eq!(
            warmed.commit(&options).unwrap(),
            plain.commit(&options).unwrap()
        );
    });
}
