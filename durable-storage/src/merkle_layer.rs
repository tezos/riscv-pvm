// SPDX-FileCopyrightText: 2025-2026 Trilitech <contact@trili.tech>
// SPDX-FileCopyrightText: 2026 Nomadic Labs <contact@nomadic-labs.com>
//
// SPDX-License-Identifier: MIT

//! A Merkleised key-value store layer.
//!
//! [`MerkleLayer`] wraps a [`ReadableKeyValueStore`] (KV) and duplicates all stored data in an AVL
//! [`Tree`]. When [`MerkleLayer::commit`] is called, the tree is serialised and stored in the KV
//! and the root hash of the tree is used to identify that commitment of the layer as a
//! [`CommitId`]. The inverse operation, [`MerkleLayer::checkout`], takes a [`CommitId`] and
//! restores the tree root as a blinded node that is loaded from the KV on demand.
//!
//! `M` is an implementation of the PVM's operational [`Mode`].
//!
//! [`MerkleLayer::clone_with`] enables forking snapshots. Clones share the underlying tree
//! cheaply via an `Arc` and diverge upon mutation, using copy-on-write (CoW) semantics.
//!
//! *NB* perhaps counterintuitively, all operations (other than `commit`) only require the underlying
//! KV store be _readable_, even for operations that mutate the AVL tree. This occurs because all these
//! operations, including mutable ones, only ever load data from the store. The reason `commit` requires
//! the store to be _writeable_, is precisely because this is the only place where the (possibly updated)
//! in-memory store is persisted back to the underlying store.

use std::convert::Infallible;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use octez_riscv_data::codec;
use octez_riscv_data::components::bytes::Bytes;
use octez_riscv_data::foldable::Fold;
use octez_riscv_data::foldable::Foldable;
use octez_riscv_data::foldable::NodeFold;
use octez_riscv_data::hash::Hash;
use octez_riscv_data::hash::HashFold;
use octez_riscv_data::hash::PartialHash;
use octez_riscv_data::hash::PartialHashFold;
use octez_riscv_data::merkle_proof::Deserialiser;
use octez_riscv_data::merkle_proof::FromProof;
use octez_riscv_data::merkle_proof::Suspended;
use octez_riscv_data::merkle_proof::SuspendedResult;
use octez_riscv_data::merkle_proof::proof_tree::MerkleProof;
use octez_riscv_data::merkle_proof::proof_tree::MerkleProofFold;
use octez_riscv_data::merkle_proof::proof_tree::MinimumPresence;
use octez_riscv_data::mode::Modal;
use octez_riscv_data::mode::Mode;
use octez_riscv_data::mode::Normal;
use octez_riscv_data::mode::Prove;
use octez_riscv_data::mode::Verify;
use octez_riscv_data::mode::utils::not_found;
use octez_riscv_data::serialisation::serialise;
use perfect_derive::perfect_derive;

use crate::avl::node;
use crate::avl::node::HashThreads;
use crate::avl::resolver::CachedOnlyResolver;
use crate::avl::resolver::LazyNodeId;
use crate::avl::resolver::LazyResolver;
use crate::avl::resolver::LazyTreeId;
use crate::avl::resolver::ProveNodeId;
use crate::avl::resolver::ProveResolver;
use crate::avl::resolver::Resolver;
use crate::avl::resolver::VerifyResolver;
use crate::avl::resolver::VerifyTreeId;
use crate::avl::tree::Tree;
use crate::commit::CommitId;
use crate::errors::Error;
use crate::errors::OperationalError;
use crate::key::Key;
use crate::storage::Loadable;
use crate::storage::PersistentKeyValueStore;
use crate::storage::ReadableKeyValueStore;
use crate::storage::Storable;
use crate::storage::StoreOptions;

/// A layer for transforming data into a Merkle-ised representation before commitment to a
/// [`PersistentKeyValueStore`].
#[perfect_derive(Clone, Debug)]
pub struct MerkleLayer<KV, M: Mode> {
    inner: M::Select<MerkleLayerTemplate<KV>>,
}

impl<KV> MerkleLayer<KV, Normal> {
    /// Create a new, empty Merkle layer that will commit to the provided persistence layer.
    pub fn new(persistence: Arc<KV>) -> Self
    where
        KV: ReadableKeyValueStore,
    {
        MerkleLayer {
            inner: NormalImpl::new(persistence),
        }
    }

    /// For tests only, construct a Merkle layer from its raw parts.
    #[cfg(test)]
    pub fn new_raw(
        tree: Tree<LazyNodeId>,
        persistence: Arc<KV>,
        resolver: LazyResolver<KV>,
    ) -> Self {
        MerkleLayer {
            inner: NormalImpl {
                tree,
                persistence,
                resolver,
                commands: AtomicUsize::new(0),
            },
        }
    }

    /// Load the nodes on the path to `key`, without loading its value.
    ///
    /// The tree is logically unchanged. Failures are dropped, as the operation that needs the path
    /// reports them.
    pub(crate) fn warm(&self, key: &Key)
    where
        KV: ReadableKeyValueStore,
    {
        let _ = self.inner.tree.get(key, &self.inner.resolver);
    }

    /// Load the Merkle layer from the given key-value store.
    pub fn checkout(persistence: Arc<KV>, root: CommitId) -> Result<Self, OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        Ok(MerkleLayer {
            inner: NormalImpl::checkout(persistence, root)?,
        })
    }

    /// Generates a commitment for the [MerkleLayer].
    ///
    /// This is the only operation of the merkle layer that requires the underlying storage
    /// be _writeable_ - as nowhere else does the merkle layer write-back to the underlying
    /// storage.
    pub fn commit(&mut self, options: &StoreOptions) -> Result<CommitId, OperationalError>
    where
        KV: PersistentKeyValueStore,
    {
        self.inner.commit(options)
    }

    /// Snapshot the current tree and enter prove mode.
    ///
    /// The returned layer holds two trees: an immutable `initial_tree` (a cheap `Clone` of the
    /// Normal-mode tree) and a `working_tree` derived from it via [`Tree::into_proof`]. Mutations
    /// during the proof step run against the working tree; the initial tree drives the
    /// [`MerkleProofFold`] that generates the proof.
    ///
    /// [`MerkleProofFold`]: octez_riscv_data::merkle_proof::proof_tree::MerkleProofFold
    pub fn start_proof(&self) -> MerkleLayer<KV, Prove<'static>> {
        let initial_tree = self.inner.tree.clone();
        let resolver = ProveResolver::start(LazyResolver::new(self.inner.persistence.clone()));
        let working_tree = initial_tree.clone().into_proof();
        let initial_tree_id = LazyTreeId::from(initial_tree);

        MerkleLayer {
            inner: ProveImpl {
                initial_tree: initial_tree_id,
                working_tree,
                resolver,
            },
        }
    }
}

impl<KV> MerkleLayer<KV, Prove<'static>> {
    /// An empty prove-mode Merkle layer backed by the given persistence layer.
    pub(crate) fn empty(persistence: Arc<KV>) -> Self
    where
        KV: ReadableKeyValueStore,
    {
        MerkleLayer {
            inner: ProveImpl {
                initial_tree: LazyTreeId::default(),
                working_tree: Tree::default(),
                resolver: ProveResolver::start(LazyResolver::new(persistence)),
            },
        }
    }

    /// Clone of the current working tree.
    pub(crate) fn clone_working_tree(&self) -> Tree<ProveNodeId> {
        self.inner.working_tree.clone()
    }

    /// Replace the working tree with `new`, returning the outgoing tree.
    ///
    /// The layer's initial tree and access tracking are deliberately kept: the proof must still
    /// encode this layer's state at the start of the step, with everything read before the
    /// replacement included. The outgoing tree's resolved nodes are stashed as unlinked so the
    /// proof fold can still find their read flags.
    ///
    /// TODO RV-985: For multi-step proofs, the working tree will no longer be in-sync with the
    /// the associated initial tree after this operation, which will break the fold method.
    pub(crate) fn replace_working_tree(&mut self, new: Tree<ProveNodeId>) -> Tree<ProveNodeId> {
        self.inner
            .resolver
            .track_unlinked_tree(&self.inner.working_tree);
        std::mem::replace(&mut self.inner.working_tree, new)
    }
}

impl<KV> MerkleLayer<KV, Verify> {
    /// An empty verify-mode Merkle layer.
    ///
    /// `original_proof` is a stub blind leaf — an empty tree folds to a single `Present` hash
    /// with no `previous` substitutions, so [`MerkleLayer::hash`] never reads it while the tree
    /// stays empty or is fully populated by mutations performed within this layer.
    pub(crate) fn empty() -> Self {
        MerkleLayer {
            inner: VerifyImpl {
                tree: VerifyTreeId::default(),
                resolver: VerifyResolver,
                original_proof: Some(Arc::new(MerkleProof::leaf_blind(Hash::hash_bytes(&[])))),
            },
        }
    }
}

impl<KV> FromProof for MerkleLayer<KV, Verify> {
    fn from_proof<Proof: Deserialiser<Codec = codec::Bincode>>(
        proof: Proof,
    ) -> SuspendedResult<Proof, Self> {
        // Capture before consuming `proof`.
        //
        // This is `None` for deserialisers that cannot capture an owned proof (e.g. the stream
        // deserialiser): the layer still deserialises structurally — which is required to
        // reconstruct the proof tree from the raw bytes in the first place — but it cannot be
        // hashed. To obtain a verifiable layer, deserialise a second time from the proof tree
        // recovered by the first pass.
        //
        // TODO TZX-161: StreamDeserialiser should allow capturing owned proof
        let original_proof = proof.capture_owned_proof().map(Arc::new);

        let suspended = VerifyTreeId::from_proof(proof)?;
        Ok(suspended.map(move |tree| MerkleLayer {
            inner: VerifyImpl {
                tree,
                resolver: VerifyResolver,
                original_proof,
            },
        }))
    }
}

impl<KV, M: MerkleLayerMode> MerkleLayer<KV, M> {
    /// Clone the Merkle layer. The new layer will commit to the provided persistence layer.
    ///
    /// In order to ensure the resulting clone of the merkle layer behaves as expected - it's
    /// required that the given `persistence` store is itself a clone of the `src`'s backing
    /// persistence layer.
    pub fn clone_with(&self, persistence: Arc<KV>) -> Self
    where
        KV: ReadableKeyValueStore,
    {
        M::clone_with(self, persistence)
    }

    /// Returns the root hash, potentially re-hashing uncached nodes.
    pub fn hash(&self) -> Hash {
        M::hash(self)
    }

    /// Delete the data associated with a given [Key].
    pub fn delete(&mut self, key: &Key) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        M::delete(self, key)
    }

    /// Sets the data associated with a given [Key].
    pub fn set(&mut self, key: &Key, data: &[u8]) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        M::set(self, key, data)
    }

    /// Writes the data to the node associated with a given [Key] with the given offset.
    pub fn write(&mut self, key: &Key, offset: usize, data: &[u8]) -> Result<(), Error>
    where
        KV: ReadableKeyValueStore,
    {
        M::write(self, key, offset, data)
    }

    /// Returns an immutable reference to the data stored for a given [Key].
    pub(crate) fn get(&self, key: &Key) -> Result<Option<&Bytes<M>>, OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        M::get(self, key)
    }
}

/// Modes that implements this trait support Merkle layer operations
pub trait MerkleLayerMode: Mode {
    /// See [`MerkleLayer::clone_with`]
    fn clone_with<KV: ReadableKeyValueStore>(
        this: &MerkleLayer<KV, Self>,
        persistence: Arc<KV>,
    ) -> MerkleLayer<KV, Self>;

    /// See [`MerkleLayer::hash`]
    fn hash<KV>(this: &MerkleLayer<KV, Self>) -> Hash;

    /// See [`MerkleLayer::delete`]
    fn delete<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<(), OperationalError>;

    /// See [`MerkleLayer::set`]
    fn set<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        data: &[u8],
    ) -> Result<(), OperationalError>;

    /// See [`MerkleLayer::write`]
    fn write<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        offset: usize,
        data: &[u8],
    ) -> Result<(), Error>;

    /// See [`MerkleLayer::get`]
    fn get<'a, KV: ReadableKeyValueStore>(
        this: &'a MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<Option<&'a Bytes<Self>>, OperationalError>;
}

impl MerkleLayerMode for Normal {
    fn clone_with<KV: ReadableKeyValueStore>(
        this: &MerkleLayer<KV, Self>,
        persistence: Arc<KV>,
    ) -> MerkleLayer<KV, Self> {
        MerkleLayer {
            inner: this.inner.clone_with(persistence),
        }
    }

    fn hash<KV>(this: &MerkleLayer<KV, Self>) -> Hash {
        this.inner.hash()
    }

    fn delete<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<(), OperationalError> {
        this.inner.delete(key)
    }

    fn set<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        data: &[u8],
    ) -> Result<(), OperationalError> {
        this.inner.set(key, data)
    }

    fn write<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        offset: usize,
        data: &[u8],
    ) -> Result<(), Error> {
        this.inner.write(key, offset, data)
    }

    fn get<'a, KV: ReadableKeyValueStore>(
        this: &'a MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<Option<&'a Bytes<Self>>, OperationalError> {
        let Some(node_id) = this.inner.tree.get(key, &this.inner.resolver)? else {
            return Ok(None);
        };
        let resolved_node = this.inner.resolver.resolve(node_id)?;
        let data = resolved_node.resolve_data(&this.inner.resolver)?;
        Ok(Some(data))
    }
}

impl MerkleLayerMode for Prove<'static> {
    fn clone_with<KV: ReadableKeyValueStore>(
        this: &MerkleLayer<KV, Self>,
        persistence: Arc<KV>,
    ) -> MerkleLayer<KV, Self> {
        // TODO RV-985: This requires work for supporting under multi-step proofs.
        let resolver = ProveResolver::start(LazyResolver::new(persistence));
        MerkleLayer {
            inner: ProveImpl {
                initial_tree: this.inner.initial_tree.clone(),
                working_tree: this.inner.working_tree.clone(),
                resolver,
            },
        }
    }

    fn hash<KV>(this: &MerkleLayer<KV, Self>) -> Hash {
        this.inner.working_tree.hash()
    }

    fn delete<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<(), OperationalError> {
        this.inner
            .working_tree
            .delete(key, &mut this.inner.resolver)?;
        Ok(())
    }

    fn set<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        data: &[u8],
    ) -> Result<(), OperationalError> {
        this.inner
            .working_tree
            .set(key, data, &mut this.inner.resolver)?;
        Ok(())
    }

    fn write<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        offset: usize,
        data: &[u8],
    ) -> Result<(), Error> {
        this.inner
            .working_tree
            .write(key, offset, data, &mut this.inner.resolver)?;
        Ok(())
    }

    fn get<'a, KV: ReadableKeyValueStore>(
        this: &'a MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<Option<&'a Bytes<Self>>, OperationalError> {
        let Some(node_id) = this.inner.working_tree.get(key, &this.inner.resolver)? else {
            return Ok(None);
        };
        let resolved_node = this.inner.resolver.resolve(node_id)?;
        Ok(Some(resolved_node.data()))
    }
}

impl MerkleLayerMode for Verify {
    fn clone_with<KV: ReadableKeyValueStore>(
        this: &MerkleLayer<KV, Self>,
        _persistence: Arc<KV>,
    ) -> MerkleLayer<KV, Self> {
        MerkleLayer {
            inner: VerifyImpl {
                tree: this.inner.tree.clone(),
                resolver: VerifyResolver,
                original_proof: this.inner.original_proof.clone(),
            },
        }
    }

    fn hash<KV>(this: &MerkleLayer<KV, Self>) -> Hash {
        let original_proof = this
            .inner
            .original_proof
            .as_ref()
            .map(|proof| proof.as_ref().clone());
        PartialHash::from_foldable(original_proof, &this.inner.tree)
            .to_hash()
            // SAFETY: `not_found` is safe to call because we're in `Verify` mode.
            .unwrap_or_else(|| unsafe { not_found() })
    }

    fn delete<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<(), OperationalError> {
        let tree = this.inner.resolver.resolve_mut(&mut this.inner.tree)?;
        tree.delete(key, &mut this.inner.resolver)?;
        Ok(())
    }

    fn set<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        data: &[u8],
    ) -> Result<(), OperationalError> {
        let tree = this.inner.resolver.resolve_mut(&mut this.inner.tree)?;
        tree.set(key, data, &mut this.inner.resolver)?;
        Ok(())
    }

    fn write<KV: ReadableKeyValueStore>(
        this: &mut MerkleLayer<KV, Self>,
        key: &Key,
        offset: usize,
        data: &[u8],
    ) -> Result<(), Error> {
        let tree = this.inner.resolver.resolve_mut(&mut this.inner.tree)?;
        tree.write(key, offset, data, &mut this.inner.resolver)?;
        Ok(())
    }

    fn get<'a, KV: ReadableKeyValueStore>(
        this: &'a MerkleLayer<KV, Self>,
        key: &Key,
    ) -> Result<Option<&'a Bytes<Self>>, OperationalError> {
        let tree = this.inner.resolver.resolve(&this.inner.tree)?;
        let Some(node_id) = tree.get(key, &this.inner.resolver)? else {
            return Ok(None);
        };
        let resolved_node = this.inner.resolver.resolve(node_id)?;
        Ok(Some(resolved_node.data()))
    }
}

struct MerkleLayerTemplate<KV>(PhantomData<KV>, Infallible);

impl<KV> Modal for MerkleLayerTemplate<KV> {
    type Normal = NormalImpl<KV>;

    type Prove<'normal> = ProveImpl<KV>;

    type Verify = VerifyImpl;
}

/// How a [`NormalImpl`] hashes the nodes of its tree on several threads.
struct ParallelHashing {
    /// Times the hashing of a subtree may be split between two threads on any path of the tree.
    fan_out: usize,

    /// The threads every layer of the process shares.
    threads: HashThreads,
}

impl ParallelHashing {
    /// Fewer commands than this since the last hash are not worth the threads.
    const MIN_COMMANDS: usize = 64;

    /// The largest fan-out, which is 64 threads.
    const MAX_FAN_OUT: usize = 6;

    /// Read from `OCTEZ_NDS_HASH_FAN_OUT`. The default of 3 is at most 8 threads. Zero hashes on the
    /// calling thread only.
    fn configured() -> &'static Self {
        static CONFIGURED: OnceLock<ParallelHashing> = OnceLock::new();

        CONFIGURED.get_or_init(|| {
            let fan_out = std::env::var("OCTEZ_NDS_HASH_FAN_OUT")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(3)
                .min(Self::MAX_FAN_OUT);

            ParallelHashing {
                fan_out,
                threads: HashThreads::new((1 << fan_out) - 1),
            }
        })
    }
}

#[derive(Debug)]
struct NormalImpl<KV> {
    tree: Tree<LazyNodeId>,
    persistence: Arc<KV>,
    resolver: LazyResolver<KV>,

    /// Commands applied since the tree was last hashed.
    commands: AtomicUsize,
}

impl<KV> NormalImpl<KV> {
    /// Create a new, empty Merkle layer that will commit to the provided persistence layer.
    fn new(persistence: Arc<KV>) -> Self {
        NormalImpl {
            tree: Tree::default(),
            persistence: persistence.clone(),
            resolver: LazyResolver::new(persistence),
            commands: AtomicUsize::new(0),
        }
    }

    /// Clone the Merkle layer. The new layer will commit to the provided persistence layer.
    fn clone_with(&self, persistence: Arc<KV>) -> Self {
        Self {
            tree: self.tree.clone(),
            persistence: persistence.clone(),
            resolver: LazyResolver::new(persistence),
            commands: AtomicUsize::new(self.commands.load(Ordering::Relaxed)),
        }
    }

    /// Returns the root hash, potentially re-hashing uncached nodes.
    fn hash(&self) -> Hash {
        self.hash_in_parallel();
        Hash::from_foldable(&self.tree)
    }

    /// Hash the uncached nodes on several threads, if enough commands were applied since the last
    /// hash to be worth it.
    fn hash_in_parallel(&self) {
        let hashing = ParallelHashing::configured();
        let commands = self.commands.swap(0, Ordering::Relaxed);

        if hashing.fan_out > 0 && commands >= ParallelHashing::MIN_COMMANDS {
            node::hash_in_parallel(&self.tree, hashing.fan_out, &hashing.threads);
        }
    }

    /// Delete the data associated with a given [Key].
    fn delete(&mut self, key: &Key) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        *self.commands.get_mut() += 1;
        self.tree.delete(key, &mut self.resolver)?;
        Ok(())
    }

    /// Sets the data associated with a given [Key].
    fn set(&mut self, key: &Key, data: &[u8]) -> Result<(), OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        *self.commands.get_mut() += 1;
        self.tree.set(key, data, &mut self.resolver)?;
        Ok(())
    }

    /// Writes the data to the node associated with a given [Key] with the given offset.
    fn write(&mut self, key: &Key, offset: usize, data: &[u8]) -> Result<(), Error>
    where
        KV: ReadableKeyValueStore,
    {
        *self.commands.get_mut() += 1;
        self.tree.write(key, offset, data, &mut self.resolver)?;
        Ok(())
    }

    /// Load the Merkle layer from the given key-value store with lazy node loading.
    fn checkout(persistence: Arc<KV>, root: CommitId) -> Result<Self, OperationalError>
    where
        KV: ReadableKeyValueStore,
    {
        let resolver = LazyResolver::new(persistence.clone());
        let tree = Tree::load(*root.as_hash(), persistence.as_ref())?;

        Ok(Self {
            tree,
            persistence,
            resolver,
            commands: AtomicUsize::new(0),
        })
    }

    /// Generates a commitment for the [MerkleLayer].
    fn commit(&mut self, options: &StoreOptions) -> Result<CommitId, OperationalError>
    where
        KV: PersistentKeyValueStore,
    {
        let store_id = self.persistence.store_id();

        // Storing a node needs its hash.
        self.hash_in_parallel();

        // The nodes are written whether or not storing them succeeded, so that none is pending once
        // a commit returns.
        let stored = self.tree.store(self.persistence.as_ref(), options);
        let written = self.persistence.node_flush();
        stored?;
        written?;

        // A store that changed identity meanwhile may have lost nodes this commit wrote or skipped.
        if self.persistence.store_id() != store_id {
            return Err(OperationalError::NodesLost);
        }

        Ok(CommitId::from(self.hash()))
    }
}

#[derive(Clone, Debug)]
struct VerifyImpl {
    tree: VerifyTreeId,
    resolver: VerifyResolver,
    /// Original proof the verify-mode tree was deserialised from. Required by [`MerkleLayer::hash`]
    /// to resolve `prev_hash` substitutions in [`PartialHashFold::previous`] for blinded subtrees.
    ///
    /// `None` when the layer was deserialised by a deserialiser that cannot capture an owned
    /// proof (the stream deserialiser, see TZX-161). Such a layer deserialises structurally but
    /// cannot be hashed; it must be re-deserialised from the proof tree recovered by the first
    /// deserialisation pass.
    original_proof: Option<Arc<MerkleProof>>,
}

impl<KV> Foldable<PartialHashFold> for MerkleLayer<KV, Verify> {
    fn fold(&self, builder: PartialHashFold) -> PartialHash {
        // Override whatever proof the parent fold passed down with the proof this layer was
        // deserialised from: it is the source of truth for the `prev_hash` substitutions performed
        // by [`PartialHashFold::previous`] for blinded subtrees of this tree. This mirrors what
        // [`MerkleLayer::hash`] does, but threads the parent fold's builder so the layer can be
        // folded as a child of a larger state (e.g. a `Database` or `Registry`).
        let builder = builder.with_proof(self.inner.original_proof.clone());
        self.inner.tree.fold(builder)
    }
}

/// Prove-mode backing state for a [`MerkleLayer`].
///
/// - `initial_tree`: an immutable snapshot of the Normal-mode tree, captured at `start_proof`
///   time. This is what the [`MerkleProofFold`] implementation on [`MerkleLayer`] walks.
/// - `working_tree`: a Prove-mode projection that the step mutates. Its root hash is the
///   final-state hash and its per-node read flags are the source of truth for
///   deciding which fields of an initial node were actually read.
/// - `resolver`: a [`ProveResolver`] wrapping a [`LazyResolver`]. Its access set tells the fold
///   which initial-tree nodes can be blinded.
///
/// [`MerkleProofFold`]: octez_riscv_data::merkle_proof::proof_tree::MerkleProofFold
#[derive(Debug)]
struct ProveImpl<KV> {
    initial_tree: LazyTreeId,
    working_tree: Tree<ProveNodeId>,
    resolver: ProveResolver<LazyResolver<KV>>,
}

impl<KV: ReadableKeyValueStore> Foldable<HashFold> for MerkleLayer<KV, Prove<'_>> {
    fn fold(&self, _builder: HashFold) -> <HashFold as Fold>::Folded {
        self.inner.working_tree.hash()
    }
}

impl<KV: ReadableKeyValueStore> Foldable<MerkleProofFold> for MerkleLayer<KV, Prove<'_>> {
    fn fold(&self, builder: MerkleProofFold) -> <MerkleProofFold as Fold>::Folded {
        // If the database was not touched at all, then it is safely
        // blindable.
        //
        // *NB* inserting into an empty tree works, as the deserialiser
        // correctly recognises the special `EMPTY_TREE_HASH`.
        if !self.inner.resolver.was_any_accessed() {
            let root_hash = Hash::from_foldable(&self.inner.initial_tree);
            return builder.into_blind(root_hash);
        }

        // The database was touched.
        // Unlike a child subtree, the root tree's access is never tracked -
        // using `InitialTreeFold` would incorrectly blind the root tree.
        fold_resolved_tree(&self.inner.initial_tree, &self.inner, builder)
    }
}

/// Wrapper that folds a *child* initial subtree [`Tree<LazyNodeId>`] into a [`MerkleProofFold`],
/// blinding it when the step never resolved it.
struct InitialTreeFold<'a, KV> {
    tree_id: &'a LazyTreeId,
    prove_impl: &'a ProveImpl<KV>,
}

impl<KV: ReadableKeyValueStore> Foldable<MerkleProofFold> for InitialTreeFold<'_, KV> {
    fn fold(&self, builder: MerkleProofFold) -> <MerkleProofFold as Fold>::Folded {
        let root_hash = Hash::from_foldable(self.tree_id);

        if !self.prove_impl.resolver.was_tree_accessed(&root_hash) {
            // TODO: RV-968 - replace `into_blind` with a non-`CompressibleMerkleProof`-constructing
            // API once it is available.
            return builder.into_blind(root_hash);
        }

        fold_resolved_tree(self.tree_id, self.prove_impl, builder)
    }
}

/// Wrapper that folds an initial-node [`LazyNodeId`] into a [`MerkleProofFold`].
///
/// If the node was not accessed during the step, it is blinded.  Otherwise, per-field presence
/// (meta, data) is taken from the prove-mode `Node`'s read flags, and the children are folded
/// recursively off the `initial_tree`'s structure (not the working tree's).
struct InitialNodeFold<'a, KV> {
    node_id: &'a LazyNodeId,
    prove_impl: &'a ProveImpl<KV>,
}

impl<KV: ReadableKeyValueStore> Foldable<MerkleProofFold> for InitialNodeFold<'_, KV> {
    fn fold(&self, builder: MerkleProofFold) -> <MerkleProofFold as Fold>::Folded {
        let hash = Hash::from_foldable(self.node_id);

        if !self.prove_impl.resolver.was_node_accessed(&hash) {
            // TODO: RV-968 - replace `into_blind` with a non-`CompressibleMerkleProof`-constructing
            // API once it is available.
            return builder.into_blind(hash);
        }

        // Resolve the initial node to get its key and children.
        let initial_node = self
            .prove_impl
            .resolver
            .inner()
            .resolve(self.node_id)
            .expect("Accessed node should be cached in LazyResolver");

        // Find the prove-mode projection carrying the read flags.
        //
        // 1. Check `deleted_nodes` first (covers delete and delete-reinsert-same-key).
        //    For delete-then-reinsert-same-key: the deleted node's flags are correct because
        //    this fold walks the *initial* tree — the initial node was read/deleted during the
        //    step, so its flags reflect that access. The newly inserted node at the same key
        //    is a different node in the working tree and is irrelevant to the initial fold.
        // 2. Otherwise search the working tree by key.
        let deleted_map = self.prove_impl.resolver.deleted_nodes();
        let (balance_factor, key, data) = if let Some(deleted_node) = deleted_map.get(&hash) {
            (
                &deleted_node.balance_factor,
                &deleted_node.key,
                &deleted_node.data,
            )
        } else {
            let key = initial_node.key().as_ref();
            let cached_only_resolver = CachedOnlyResolver;
            let cached_id = self
                .prove_impl
                .working_tree
                .get(key, &cached_only_resolver)
                .expect("Working-tree lookup should not fail for an accessed node")
                .expect("Accessed node should still be present in the working tree");
            let cached = cached_only_resolver
                .resolve(cached_id)
                .expect("Working-tree lookup should not fail for an accessed node.");
            (cached.balance_factor_atom(), cached.key(), cached.data())
        };

        // Fold balance_factor + key + data from the prove-mode node (they carry per-field read
        // flags).
        let mut node_fold = builder.into_node_fold();
        node_fold.add(balance_factor);
        node_fold.add(key);
        node_fold.add(data);

        // Fold left + right from the initial tree's children.
        let left = InitialTreeFold {
            tree_id: initial_node.left_id(),
            prove_impl: self.prove_impl,
        };
        node_fold.add(&left);

        let right = InitialTreeFold {
            tree_id: initial_node.right_id(),
            prove_impl: self.prove_impl,
        };
        node_fold.add(&right);

        node_fold.done()
    }
}

/// [MerkleProofFold] for a subtree that is known to have been resolved.
///
/// # Panics
///
/// Panics if the subtree was not, in fact, resolved during the prove operations.
fn fold_resolved_tree<KV: ReadableKeyValueStore>(
    tree_id: &LazyTreeId,
    prove_impl: &ProveImpl<KV>,
    builder: MerkleProofFold,
) -> <MerkleProofFold as Fold>::Folded {
    // The tree was accessed, so it should exist in the resolver's cache.
    let tree = prove_impl
        .resolver
        .inner()
        .resolve(tree_id)
        .expect("Accessed tree should be cached in LazyResolver");

    let mut node_fold = builder.into_node_fold();

    // Bool leaf: true if the initial tree is occupied.
    let present = tree.root().is_some();
    let bool_data = serialise(present).expect("Serialising a bool should not fail");
    let bool_leaf = MerkleProofFold::new_leaf(MinimumPresence::Present, bool_data);
    node_fold.add(&bool_leaf);

    if let Some(lazy_node_id) = tree.root() {
        let child = InitialNodeFold {
            node_id: lazy_node_id,
            prove_impl,
        };
        node_fold.add(&child);
    }

    node_fold.done()
}

#[cfg(test)]
use crate::storage::WriteableKeyValueStore;

/// Construct a verify-mode [`MerkleLayer`] for an empty initial state. Used in tests that exercise
/// verify-mode mutation primitives in isolation.
#[cfg(test)]
pub(crate) fn new_verify_layer<KV: WriteableKeyValueStore>(
    repo: &KV::Repo,
) -> MerkleLayer<KV, Verify> {
    let normal_ml = new_merkle_layer::<KV>(repo);
    let prove_ml = normal_ml.start_proof();
    let proof = MerkleProof::from_foldable(&prove_ml);
    MerkleLayer::from_proof(proof).expect("empty-tree proof should deserialise")
}

#[cfg(test)]
fn new_merkle_layer<KV: WriteableKeyValueStore>(repo: &KV::Repo) -> MerkleLayer<KV, Normal> {
    let persistence_layer = KV::new(repo)
        .expect("Creating a persistence layer should succeed")
        .into();
    MerkleLayer::new(persistence_layer)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use octez_riscv_data::components::bytes::Bytes;
    use octez_riscv_data::components::bytes::BytesMode;
    use octez_riscv_data::merkle_proof::FromProof;
    use octez_riscv_data::merkle_proof::ProofError;
    use octez_riscv_data::merkle_proof::proof_tree::MerkleProof;
    use octez_riscv_data::merkle_proof::proof_tree::ProofTree;
    use octez_riscv_data::mode::Normal;
    use octez_riscv_data::mode::Prove;
    use octez_riscv_data::mode::Verify;
    use octez_riscv_data::mode::utils::catch_not_found;
    use proptest::prelude::*;
    use proptest::prop_assert_eq;

    use super::MerkleLayer;
    use super::MerkleLayerMode;
    use super::ProveImpl;
    use super::new_merkle_layer;
    use super::new_verify_layer;
    use crate::avl::node::Node;
    use crate::avl::resolver::ArcTreeId;
    use crate::avl::resolver::LazyDataId;
    use crate::avl::resolver::LazyNodeId;
    use crate::avl::resolver::LazyResolver;
    use crate::avl::resolver::LazyTreeId;
    use crate::avl::resolver::ProveNodeId;
    use crate::avl::resolver::ProveResolver;
    use crate::avl::tree::Tree;
    use crate::key::Key;
    use crate::storage::PersistentKeyValueStore;
    use crate::storage::ReadableKeyValueStore;
    use crate::storage::TestKeyValueStoreSetup;
    use crate::storage::WriteableKeyValueStore;
    use crate::storage::kv_test;

    impl<KV: ReadableKeyValueStore> MerkleLayer<KV, Normal> {
        fn tree(&self) -> &Tree<LazyNodeId> {
            &self.inner.tree
        }

        /// Clear all data from the [MerkleLayer].
        fn clear(&mut self) {
            self.inner.tree.take();
        }
    }

    impl<KV> MerkleLayer<KV, Verify> {
        /// Construct a Verify-mode [`MerkleLayer`] by deserialising a [`MerkleProof`]
        pub fn from_proof(proof: MerkleProof) -> Result<Self, ProofError> {
            let suspended = <Self as FromProof>::from_proof(ProofTree::present(&proof))?;
            Ok(suspended.into_result())
        }
    }

    impl<KV: ReadableKeyValueStore> MerkleLayer<KV, Prove<'static>> {
        /// Construct a Prove-mode MerkleLayer from a tree, lazily resolving from `persistence`.
        pub(crate) fn from_prove_tree(persistence: Arc<KV>, tree: Tree<ProveNodeId>) -> Self {
            MerkleLayer {
                inner: ProveImpl {
                    initial_tree: LazyTreeId::default(),
                    working_tree: tree,
                    resolver: ProveResolver::start(LazyResolver::new(persistence)),
                },
            }
        }

        /// Generate a Merkle proof from the current Prove-mode layer and produce a Verify-mode
        /// layer that replays the same data via that proof.
        pub(crate) fn to_verify(&self) -> MerkleLayer<KV, Verify> {
            let proof = MerkleProof::from_foldable(self);
            MerkleLayer::from_proof(proof).expect("proof deserialization should succeed")
        }
    }

    /// Operations executed during a prove step and replayed during verification.
    #[derive(Debug, Clone)]
    enum Operation {
        /// Set (insert or overwrite) a key.
        Set(Key, Vec<u8>),
        /// Delete a key (may be absent — that is a no-op on both sides).
        Delete(Key),
        /// In-place write at the given offset.
        /// Only applied to keys that are known to exist.
        /// The offset must be `<= existing_data_len` for the write to succeed.
        Write(Key, usize, Vec<u8>),
        /// Read up to `count` bytes starting at `offset`. A missing key reads zero bytes; reads
        /// past the end clamp to the data length. Recording the read range is what makes the
        /// data resolvable in Verify mode.
        Read(Key, usize, usize),
    }

    /// Apply `op` against `ml`. Returns `Some(bytes)` for [`Operation::Read`] so callers can
    /// compare read results across modes, and `None` for state-mutating ops.
    fn apply_operation<KV: ReadableKeyValueStore, M: MerkleLayerMode + BytesMode>(
        ml: &mut MerkleLayer<KV, M>,
        op: &Operation,
    ) -> Option<Vec<u8>> {
        match op {
            Operation::Set(key, data) => {
                ml.set(key, data).expect("set should succeed");
                None
            }
            Operation::Delete(key) => {
                ml.delete(key).expect("delete should succeed");
                None
            }
            Operation::Write(key, offset, data) => {
                ml.write(key, *offset, data).expect("write should succeed");
                None
            }
            Operation::Read(key, offset, count) => {
                let mut buf = vec![0u8; *count];
                let n = ml
                    .get(key)
                    .expect("get should succeed")
                    .map_or(0, |data| data.read(*offset, &mut buf));
                buf.truncate(n);
                Some(buf)
            }
        }
    }

    /// Derive a data length in the range [1, 8] from the key bytes. Used to generate
    /// variable-length data for testing.
    fn setup_data_len(key_bytes: &[u8; 2]) -> usize {
        (key_bytes[0] as usize % 8) + 1
    }

    /// Core assertion: prove-mode proof and hash are consistent with Normal mode and the proof
    /// can be replayed under Verify mode to reach the same final hash.
    ///
    /// Checks three properties:
    /// 1. The proof's initial root hash matches the initial Normal-mode hash (proof encodes initial
    ///    state correctly).
    /// 2. The prove-mode final hash matches Normal-mode after an identical operation (prove-mode
    ///    mutations are faithful).
    /// 3. Replaying the same operation against the Verify-mode tree decoded from the proof
    ///    produces the same final hash as prove mode (the proof carries enough information for
    ///    full verification).
    fn assert_prove_mode_correct<KV: ReadableKeyValueStore + TestKeyValueStoreSetup>(
        setup_keys: &[[u8; 2]],
        operations: &[Operation],
    ) {
        // ---- Normal: build initial tree ----
        let (_keepalive, repo) = KV::setup_repo();
        let mut normal_ml = new_merkle_layer::<KV>(&repo);

        for bytes in setup_keys {
            let key = Key::new(bytes).expect("key should be valid");
            let data = vec![bytes[0]; setup_data_len(bytes)];
            normal_ml.set(&key, &data).expect("set should succeed");
        }

        let initial_hash = normal_ml.hash();

        // ---- Prove: start proof and execute operations ----
        let mut prove_ml = normal_ml.start_proof();
        let prove_reads: Vec<Vec<u8>> = operations
            .iter()
            .filter_map(|op| apply_operation(&mut prove_ml, op))
            .collect();
        let prove_final_hash = prove_ml.hash();

        // ---- Generate proof ----
        let merkle_proof = MerkleProof::from_foldable(&prove_ml);

        // Property 1: proof's root hash == initial Normal-mode hash.
        assert_eq!(
            initial_hash,
            merkle_proof.root_hash(),
            "proof root hash must match initial Normal-mode hash"
        );

        // ---- Normal: replay same operations for reference hash and read values ----
        let normal_reads: Vec<Vec<u8>> = operations
            .iter()
            .filter_map(|op| apply_operation(&mut normal_ml, op))
            .collect();
        let normal_final_hash = normal_ml.hash();

        // Property 2a: prove-mode final hash == Normal-mode final hash.
        assert_eq!(
            normal_final_hash, prove_final_hash,
            "prove-mode final hash must match Normal-mode final hash"
        );

        // Property 2b: prove-mode reads return the same bytes as Normal-mode reads.
        assert_eq!(
            normal_reads, prove_reads,
            "prove-mode reads must return the same bytes as Normal-mode reads"
        );

        // ---- Verify: deserialise the proof and replay the same operations ----
        let mut verify_ml: MerkleLayer<KV, Verify> = MerkleLayer::from_proof(merkle_proof.clone())
            .expect("proof deserialisation should succeed");

        // Property 3a: verify-mode initial hash matches.
        let verify_initial_hash = verify_ml.hash();
        assert_eq!(
            initial_hash, verify_initial_hash,
            "verify-mode initial hash must match Normal-mode initial hash"
        );

        let operations_for_verify = operations.to_vec();
        let (verify_final_hash, verify_reads) = catch_not_found(move || {
            let reads: Vec<Vec<u8>> = operations_for_verify
                .iter()
                .filter_map(|op| apply_operation(&mut verify_ml, op))
                .collect();
            (verify_ml.hash(), reads)
        })
        .expect("verify replay should not trigger not_found — proof must cover all accesses");

        // Property 3b: verify-mode final hash matches.
        assert_eq!(
            prove_final_hash, verify_final_hash,
            "verify-mode replay must reach the same final hash as prove mode"
        );

        // Property 3c: verify-mode reads return the same bytes as prove-mode reads.
        assert_eq!(
            prove_reads, verify_reads,
            "verify-mode reads must return the same bytes as prove-mode reads"
        );
    }

    // Reading a copy must not change the root the source commits to.
    //
    // The source and the copy share tree structure while each holds a store of its own, so
    // resolving a shared identifier fills it from whichever store the resolving layer holds.
    // Nothing is mutated, so copy-on-write never engages: a read on the copy is enough.
    kv_test!(test_reading_a_copy_does_not_change_the_source_root, KV: PersistentKeyValueStore, {
        use std::ops::Deref;

        use octez_riscv_data::components::bytes::Bytes;
        use octez_riscv_data::hash::Hash;
        use octez_riscv_data::mode::Normal;

        use crate::errors::OperationalError;

        let hash_of = |bytes: &[u8]| Hash::from_foldable(&Bytes::<Normal>::from(bytes));

        let keys =
            [0u16, 1, 2].map(|i| Key::new(&i.to_be_bytes()).expect("Sizes less than KEY_MAX_SIZE"));

        let (_keepalive, repo) = KV::setup_repo();

        // Written to the store as well as the tree, and committed without node data, as
        // `Database` uses the layer - so a node's value comes from the store, by key.
        let persistence = Arc::new(KV::new(&repo).unwrap());
        let mut merkle = MerkleLayer::new(persistence.clone());

        for (i, key) in keys.iter().enumerate() {
            let value = format!("value-{i}");
            persistence.set(key, value.as_bytes()).unwrap();
            merkle.set(key, value.as_bytes()).unwrap();
        }

        let store_options = super::StoreOptions::default().without_node_data();

        let commit = merkle.commit(&store_options).unwrap();
        persistence.commit(&repo, &commit).unwrap();

        let [_, _, rhs] = keys;

        // Two independent checkouts of that one commit: the source, and a twin to compare it to.
        let persistence_0 = Arc::new(KV::checkout(&repo, &commit).unwrap());
        let persistence_2 = Arc::new(KV::checkout(&repo, &commit).unwrap());

        let merkle_0 = MerkleLayer::checkout(persistence_0.clone(), commit).unwrap();
        let merkle_2 = MerkleLayer::checkout(persistence_2.clone(), commit).unwrap();

        // The twin alone: hashing the source here would memoise its root hash in the node the
        // copy shares, hiding the fault until something invalidated it.
        assert_eq!(merkle_2.hash(), *commit.as_hash());

        let persistence_1 = Arc::new(
            WriteableKeyValueStore::try_clone(persistence_0.deref(), &repo).unwrap(),
        );
        let merkle_1 = merkle_0.clone_with(persistence_1.clone());

        // The two stores now disagree at `rhs`.
        persistence_1.set(&rhs, b"only-in-the-copy").unwrap();

        // The copy is never mutated: this is a read. From this commit it is also refused, naming
        // the key and the two hashes that disagree - serving those bytes is what would leave the
        // tree inconsistent with itself, since the first write to `rhs` would fold them in.
        match merkle_1.get(&rhs) {
            Err(OperationalError::CommitValueMismatch { key, expected, found }) => {
                assert_eq!(key, rhs);
                assert_eq!(expected, hash_of(b"value-2"));
                assert_eq!(found, hash_of(b"only-in-the-copy"));
            }
            other => panic!("Reading a diverged value should be refused, got {other:?}"),
        }

        // Checking the root alone is not enough: an identifier that still carries its committed
        // hash folds by that hash, so the root can be right while the tree holds foreign bytes.
        let value = merkle_0
            .get(&rhs)
            .expect("Reading the source should succeed")
            .expect("The source holds a value at `rhs`");

        let mut read = vec![0u8; value.len()];
        value.read(0, &mut read);
        assert_eq!(read.as_slice(), b"value-2");

        assert_eq!(merkle_0.hash(), merkle_2.hash());
    });

    // Committing a checked-out layer must not need the values it never loaded: those are already
    // in the store it resolves from, which is the store being written. Deleting a key needs no
    // value either, and must not start needing one - so a deletion is committed here too, leaving
    // a sibling behind that is still only a hash.
    kv_test!(test_commit_with_node_data_after_checkout, KV: PersistentKeyValueStore, {
        let [kept, dropped] =
            [0u16, 1].map(|i| Key::new(&i.to_be_bytes()).expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();

        let options = super::StoreOptions::default().with_node_data();

        let persistence = Arc::new(KV::new(&repo).unwrap());
        let mut merkle = MerkleLayer::new(persistence.clone());
        merkle.set(&kept, b"the value that stays").unwrap();
        merkle.set(&dropped, b"the value that goes").unwrap();

        let commit = merkle.commit(&options).expect("Committing should succeed");
        persistence.commit(&repo, &commit).unwrap();

        let checked_out_persistence = Arc::new(KV::checkout(&repo, &commit).unwrap());
        let mut checked_out =
            MerkleLayer::checkout(checked_out_persistence, commit).expect("Checkout should succeed");

        // Nothing was mutated, so there is no value here to write back.
        assert_eq!(
            checked_out.commit(&options).expect("Committing a checked-out layer should succeed"),
            commit
        );

        // Drops one key without ever loading its value, leaving the survivor still unloaded.
        checked_out.delete(&dropped).expect("Deleting should succeed");
        let after_delete = checked_out
            .commit(&options)
            .expect("Committing a deletion should succeed");
        assert_ne!(after_delete, commit);

        // The survivor is still readable, so the deletion did not disturb the value it kept.
        let value = checked_out
            .get(&kept)
            .expect("Reading the survivor should succeed")
            .expect("The survivor holds a value");
        let mut read = vec![0u8; value.len()];
        value.read(0, &mut read);
        assert_eq!(read.as_slice(), b"the value that stays");
    });

    // The out-of-order deletes the worker tolerates make a failed value load reachable on a write,
    // and a layer that cannot be hashed afterwards would take down the caller that was only
    // handed an error. So the failure has to leave the tree hashable, not merely report itself.
    kv_test!(test_a_failed_load_leaves_the_node_foldable, KV: PersistentKeyValueStore, {
        use crate::storage::ReadableKeyValueStore;

        let key = Key::new(b"probe").expect("Sizes less than KEY_MAX_SIZE");
        let (_keepalive, repo) = KV::setup_repo();

        let persistence = Arc::new(KV::new(&repo).unwrap());
        let mut merkle = MerkleLayer::new(persistence.clone());
        persistence.set(&key, b"the committed value").unwrap();
        merkle.set(&key, b"the committed value").unwrap();

        let commit = merkle
            .commit(&super::StoreOptions::default().without_node_data())
            .expect("Committing should succeed");
        persistence.commit(&repo, &commit).unwrap();

        let persistence = Arc::new(KV::checkout(&repo, &commit).unwrap());
        let mut merkle = MerkleLayer::checkout(persistence.clone(), commit).expect("Checkout should succeed");

        // The value the tree still commits to is no longer in the store to load.
        persistence.delete(&key).unwrap();
        assert!(persistence.get(&key).is_err(), "The store should no longer hold the value");

        assert!(
            merkle.write(&key, 0, b"WITH").is_err(),
            "Writing a value that cannot be loaded should fail"
        );

        // Still folds by the hash the node commits to, rather than panicking on an identifier
        // left holding neither a hash nor a value.
        assert_eq!(merkle.hash(), *commit.as_hash());

        // The same has to hold of a proof over the failure. A read that fails records no access,
        // so the node it could not resolve is blinded rather than left for the fold to look up a
        // projection that was never cached.
        let prove = merkle.start_proof();
        assert!(
            prove.get(&key).is_err(),
            "Reading a value that cannot be loaded should fail in prove mode too"
        );

        let proof = MerkleProof::from_foldable(&prove);
        assert_eq!(proof.root_hash(), *commit.as_hash());
    });

    kv_test!(test_mavl_cow, KV, {
        let keys = [Key::new(&[0]), Key::new(&[1]), Key::new(&[2])]
            .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let data = [vec![0; 0], vec![13; 5], vec![42; 129]];

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);

        for i in 0..keys.len() {
            ml.set(&keys[i], &data[i])
                .expect("setting node should succeed");
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
        }

        let mut ml2 = ml.clone_with(ml.inner.persistence.clone());
        let original_hash = ml.hash();
        assert_eq!(original_hash, ml2.hash());

        let cow_data = "🐮<(moo!)";
        ml2.set(&keys[0], cow_data.as_bytes())
            .expect("setting node should succeed");
        assert_ne!(original_hash, ml2.hash());
        assert_eq!(original_hash, ml.hash());

        let old_node1: Node<LazyTreeId, Bytes<Normal>, Normal> =
            Node::new(keys[0].clone(), bytes::Bytes::copy_from_slice(&data[0]));
        let new_node1: Node<LazyTreeId, Bytes<Normal>, Normal> =
            Node::new(keys[0].clone(), cow_data.as_bytes());

        let node2: Node<LazyTreeId, Bytes<Normal>, Normal> =
            Node::new(keys[1].clone(), bytes::Bytes::copy_from_slice(&data[1]));
        let node3: Node<LazyTreeId, Bytes<Normal>, Normal> =
            Node::new(keys[2].clone(), bytes::Bytes::copy_from_slice(&data[2]));

        assert_eq!(
            &old_node1.data(),
            &ml.get(&keys[0])
                .expect("The node should be retrieved successfully. Merkle layer: {ml:?}")
                .expect("The data should exist.")
        );
        assert_eq!(
            &new_node1.data(),
            &ml2.get(&keys[0])
                .expect("The node should be retrieved successfully. Merkle layer: {ml2:?}")
                .expect("The data should exist.")
        );

        assert_eq!(
            &node2.data(),
            &ml.get(&keys[1])
                .expect("The node should be retrieved successfully. Merkle layer: {ml:?}")
                .expect("The data should exist.")
        );
        assert_eq!(
            &node2.data(),
            &ml2.get(&keys[1])
                .expect("The node should be retrieved successfully. Merkle layer: {ml2:?}")
                .expect("The data should exist.")
        );

        assert_eq!(
            &node3.data(),
            &ml.get(&keys[2])
                .expect("The node should be retrieved successfully. Merkle layer: {ml:?}")
                .expect("The data should exist.")
        );
        assert_eq!(
            &node3.data(),
            &ml2.get(&keys[2])
                .expect("The node should be retrieved successfully. Merkle layer: {ml2:?}")
                .expect("The data should exist.")
        );

        ml.tree()
            .check(&ml.inner.resolver)
            .expect("the tree should be retrieved successfully.");
        ml2.tree()
            .check(&ml.inner.resolver)
            .expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_cow_prop, KV,
        setup |repo| = { KV::setup_repo() },
    [
        keys1 in prop::collection::vec(any::<[u8; 2]>(), 0..500),
        keys2 in prop::collection::vec(any::<[u8; 2]>(), 0..500),
    ], {
        let data1 = bytes::Bytes::from("property");
        let data2 = bytes::Bytes::from("cow");

        let mut ml = new_merkle_layer::<KV>(repo);

        // Set all the keys in the tree
        for bytes in &keys1 {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml.set(&key, &data1).expect("setting node should succeed");
        }

        // Create a cheap copy
        let original_hash = ml.hash();
        let mut ml2 = ml.clone_with(ml.inner.persistence.clone());
        prop_assert_eq!(original_hash, ml2.hash());

        // Delete all the keys in the copy
        for bytes in &keys1 {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml2.delete(&key).expect("deleting node should succeed.");
            prop_assert_eq!(ml2.get(&key).expect(""), None);
        }

        // Set new keys in the copy
        for bytes in &keys2 {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml2.set(&key, &data2).expect("setting node should succeed");
        }

        if keys1.is_empty() && keys2.is_empty() {
            prop_assert_eq!(original_hash, ml2.hash());
        } else {
            prop_assert_ne!(original_hash, ml2.hash());
        }
        prop_assert_eq!(original_hash, ml.hash());

        // Check both trees are still correct
        for bytes in &keys1 {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            prop_assert_eq!(ml.get(&key).expect("The node should be retrieved successfully").expect("The data should exist."), &data1);
        }
        for bytes in &keys2 {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            prop_assert_eq!(ml2.get(&key).expect("The node should be retrieved successfully").expect("The data should exist."), &data2);
        }

        ml.tree().check(&ml.inner.resolver).expect("the tree should be retrieved successfully.");
        ml2.tree().check(&ml2.inner.resolver).expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_create, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");
        let data = bytes::Bytes::from("create");
        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);
        let empty_hash = ml.hash();
        ml.set(&key, &data).expect("setting node should succeed");
        assert_ne!(empty_hash, ml.hash());

        let node: Node<LazyTreeId, Bytes<Normal>, Normal> = Node::new(key.clone(), data);
        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully")
            .expect("The data should exist.");

        assert_eq!(&get_node, &node.data());
        ml.tree()
            .check(&ml.inner.resolver)
            .expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_create_existing, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");
        let data = bytes::Bytes::from("old");
        let data2 = bytes::Bytes::from("new");
        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);
        ml.set(&key, &data).expect("setting node should succeed");
        let old_hash = ml.hash();

        let node: Node<LazyTreeId, Bytes<Normal>, Normal> = Node::new(key.clone(), data);
        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully")
            .expect("The data should exist.");

        assert_eq!(&get_node, &node.data());

        ml.set(&key, &data2).expect("setting node should succeed");
        assert_ne!(old_hash, ml.hash());
        assert!(
            ml.tree()
                .is_inorder(&ml.inner.resolver)
                .expect("The tree should be retrieved successfully."),
            "AVL isn't in order: {ml:?}"
        );
        let node: Node<LazyTreeId, Bytes<Normal>, Normal> = Node::new(key.clone(), data2);
        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully")
            .expect("The data should exist.");

        assert_eq!(&get_node, &node.data());
        ml.tree()
            .check(&ml.inner.resolver)
            .expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_create_heterogenous_key, KV, {
        let keys = [
            Key::new(&[255, 0]),
            Key::new(&[0]),
            Key::new(&[0, 0]),
            Key::new(&[0, 0, 0]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let data = [
            bytes::Bytes::from("255, 0"),
            bytes::Bytes::from("0"),
            bytes::Bytes::from("0, 0"),
            bytes::Bytes::from("0, 0, 0"),
        ];

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);

        for (key, data) in keys.iter().zip(data.iter()) {
            let old_hash = ml.hash();
            ml.set(key, data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            assert_eq!(
                ml.get(key)
                    .expect("The node should be retrieved successfully")
                    .expect("The data should exist."),
                data
            );
        }
    });

    kv_test!(test_mavl_create_imbalanced, KV, {
        let keys = [
            Key::new(&[6]),
            Key::new(&[5]),
            Key::new(&[4]),
            Key::new(&[3]),
            Key::new(&[2]),
            Key::new(&[1]),
            Key::new(&[0]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);
        let empty_hash = ml.hash();

        // Left imbalance
        let data = bytes::Bytes::from("imbalanced left");
        for key in keys.iter() {
            let old_hash = ml.hash();
            ml.set(key, &data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
        }

        ml.clear();
        assert_eq!(empty_hash, ml.hash());

        let keys = {
            let mut keys = keys;
            keys.sort();
            keys
        };

        // Right imbalance
        let data = bytes::Bytes::from("imbalanced right");
        for key in keys.iter() {
            let old_hash = ml.hash();
            ml.set(key, &data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
        }
    });

    kv_test!(test_mavl_create_left_right, KV, {
        let keys = [Key::new(&[2]), Key::new(&[0]), Key::new(&[1])]
            .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let data = bytes::Bytes::from("left_right");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);

        for key in keys.iter() {
            let old_hash = ml.hash();
            ml.set(key, &data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            assert_eq!(
                ml.get(key)
                    .expect("The node should be retrieved successfully")
                    .expect("The data should exist."),
                &data
            );
        }
    });

    kv_test!(test_mavl_create_right_left, KV, {
        let keys = [Key::new(&[0]), Key::new(&[2]), Key::new(&[1])]
            .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let data = bytes::Bytes::from("right_left");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);

        for key in keys.iter() {
            let old_hash = ml.hash();
            ml.set(key, &data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            assert_eq!(
                ml.get(key)
                    .expect("The node should be retrieved successfully")
                    .expect("The data should exist."),
                &data
            );
        }
    });

    kv_test!(test_mavl_create_right_left_nonzero_node_bf, KV, {
        let keys = [
            Key::new(&[0]),
            Key::new(&[9]),
            Key::new(&[6]),
            Key::new(&[8]),
            Key::new(&[7]),
            Key::new(&[1]),
            Key::new(&[5]),
            Key::new(&[4]),
            Key::new(&[2]),
            Key::new(&[3]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let data = bytes::Bytes::from("right_left");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);

        for key in keys.iter() {
            let old_hash = ml.hash();
            ml.set(key, &data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            assert_eq!(
                ml.get(key)
                    .expect("The node should be retrieved successfully")
                    .expect("The data should exist."),
                &data
            );
        }
    });

    kv_test!(test_mavl_create_left_right_nonzero_node_bf, KV, {
        let keys = [
            Key::new(&[10]),
            Key::new(&[7]),
            Key::new(&[9]),
            Key::new(&[8]),
            Key::new(&[0]),
            Key::new(&[6]),
            Key::new(&[5]),
            Key::new(&[4]),
            Key::new(&[1]),
            Key::new(&[2]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));

        let data = bytes::Bytes::from("right_left");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);

        for key in keys.iter() {
            let old_hash = ml.hash();
            ml.set(key, &data).expect("setting node should succeed");
            assert_ne!(old_hash, ml.hash());
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            assert_eq!(
                ml.get(key)
                    .expect("The node should be retrieved successfully")
                    .expect("The data should exist."),
                &data
            );
        }
    });

    kv_test!(test_mavl_create_prop, KV,
        setup |repo| = { KV::setup_repo() },
    [
        keys in prop::collection::vec(any::<[u8; 2]>(), 0..500),
    ], {
        let data = bytes::Bytes::from("property");
        let mut ml = new_merkle_layer::<KV>(repo);
        let old_hash = ml.hash();

        for bytes in &keys {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml.set(&key, &data).expect("setting node should succeed");
        }

        if !keys.is_empty() {
            assert_ne!(old_hash, ml.hash());
        }

        for bytes in &keys {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            prop_assert_eq!(ml.get(&key).expect("The node should be retrieved successfully").expect("The data should exist."), &data);
        }

        ml.tree().check(&ml.inner.resolver).expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_delete, KV, {
        let key = Key::new(&[1]).expect("Sizes less than KEY_MAX_SIZE");
        let data = bytes::Bytes::from("delete");
        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);
        let empty_hash = ml.hash();
        ml.set(&key, &data).expect("setting node should succeed");
        let full_hash = ml.hash();

        ml.delete(&key).expect("deleting node should succeed.");
        assert_ne!(full_hash, ml.hash());
        assert_eq!(empty_hash, ml.hash());

        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully.");

        assert_eq!(get_node, None);
        ml.tree()
            .check(&ml.inner.resolver)
            .expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_delete_prop, KV,
        setup |repo| = { KV::setup_repo() },
    [
        keys in prop::collection::vec(any::<[u8; 2]>(), 0..500),
    ], {
        let data = bytes::Bytes::from("delete_prop");
        let mut ml = new_merkle_layer::<KV>(repo);
        let empty_hash = ml.hash();

        for bytes in &keys {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml.set(&key, &data).expect("setting node should succeed");
        }

        if !keys.is_empty() {
            prop_assert_ne!(empty_hash, ml.hash());
        }

        for bytes in &keys {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml.delete(&key).expect("delete should succeed.");
            prop_assert_eq!(ml.get(&key).expect("The node should be retrieved successfully."), None);
        }

        prop_assert_eq!(empty_hash, ml.hash());

        ml.tree().check(&ml.inner.resolver).expect("the tree should be retrieved successfully.");
    });

    fn test_mavl_delete_keys<KV: WriteableKeyValueStore>(repo: &KV::Repo, keys: &[Key]) {
        let data = bytes::Bytes::from("delete");

        let mut ml = new_merkle_layer::<KV>(repo);
        let empty_hash = ml.hash();

        for key in keys.iter() {
            ml.set(key, &data).expect("setting node should succeed");
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            assert_eq!(
                ml.get(key)
                    .expect("The node should be retrieved successfully")
                    .expect("The data should exist."),
                &data,
            );
        }

        if !keys.is_empty() {
            assert_ne!(empty_hash, ml.hash());
        }

        for key in keys.iter() {
            ml.delete(key).expect("deleting node should succeed.");
            ml.tree()
                .check(&ml.inner.resolver)
                .expect("the tree should be retrieved successfully.");
            ml.delete(key).expect("deleting node should succeed.");
            assert_eq!(ml.get(key).expect("The data should exist."), None);
        }

        assert_eq!(empty_hash, ml.hash());
    }

    // Requires replacing a node with its successor while rebalancing a node on the return path.
    //
    //      BEFORE        AFTER
    //         2x           3
    //       /   \        /   \
    //      0     4      1     5
    //       \   / \         /  \
    //        1 3   5       4    6
    //               \
    //                6
    kv_test!(test_mavl_delete_rebalance_needed, KV, {
        let keys = [
            Key::new(&[2]),
            Key::new(&[0]),
            Key::new(&[3]),
            Key::new(&[4]),
            Key::new(&[5]),
            Key::new(&[1]),
            Key::new(&[6]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();
        test_mavl_delete_keys::<KV>(&repo, &keys);
    });

    // Requires replacing a deleted node with a successor that is its right child.
    //
    //      BEFORE       AFTER
    //        1x           2
    //       / \          / \
    //      0   2        0   3
    //           \
    //            3
    kv_test!(test_mavl_delete_right_successor, KV, {
        let keys = [
            Key::new(&[1]),
            Key::new(&[2]),
            Key::new(&[0]),
            Key::new(&[3]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();
        test_mavl_delete_keys::<KV>(&repo, &keys);
    });

    // Requires replacing a deleted node with a successor that is its right child and has a right
    // child of its own.
    //
    //      BEFORE       AFTER
    //        4x           5
    //       / \          / \
    //      1   5        1   6
    //     /     \      /
    //    0       6    0
    kv_test!(test_mavl_delete_successor_right_child, KV, {
        let keys = [
            Key::new(&[4]),
            Key::new(&[5]),
            Key::new(&[1]),
            Key::new(&[6]),
            Key::new(&[0]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();
        test_mavl_delete_keys::<KV>(&repo, &keys);
    });

    // Requires replacing a deleted node with a successor that isn't its right child.
    //
    //      BEFORE    AFTER
    //        1x        2
    //       / \       / \
    //      0   3     0   3
    //         /
    //        2
    kv_test!(test_mavl_delete_take_min, KV, {
        let keys = [
            Key::new(&[1]),
            Key::new(&[3]),
            Key::new(&[0]),
            Key::new(&[2]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();
        test_mavl_delete_keys::<KV>(&repo, &keys);
    });

    // Requires replacing a deleted node with a successor that isn't its right child and isn't the
    // right child's left child.
    //
    //      BEFORE         AFTER
    //         2x            3
    //       /    \       /    \
    //      0      5     0      5
    //       \    / \     \    / \
    //        1  4   6     1  4   6
    //          /
    //         3
    kv_test!(test_mavl_delete_take_min_recursive, KV, {
        let keys = [
            Key::new(&[2]),
            Key::new(&[4]),
            Key::new(&[0]),
            Key::new(&[6]),
            Key::new(&[5]),
            Key::new(&[1]),
            Key::new(&[3]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();
        test_mavl_delete_keys::<KV>(&repo, &keys);
    });

    // Requires rebalancing a node where the balance factor is -2 and the left child's balance
    // factor is 0:
    //      BEFORE      DELETED     ROTATED
    //        4x           5            1
    //       / \          /           /  \
    //      1   5        1           3    5
    //     / \          / \         /
    //    0   3        0   3       0
    kv_test!(test_mavl_delete_zero_double_rotation_balance_factor, KV, {
        let keys = [
            Key::new(&[4]),
            Key::new(&[0]),
            Key::new(&[5]),
            Key::new(&[1]),
            Key::new(&[3]),
        ]
        .map(|r| r.expect("Sizes less than KEY_MAX_SIZE"));
        let (_keepalive, repo) = KV::setup_repo();
        test_mavl_delete_keys::<KV>(&repo, &keys);
    });

    kv_test!(test_mavl_write_new_value, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");
        let data = bytes::Bytes::from("write_new_value");
        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);
        let old_hash = ml.hash();
        ml.write(&key, 0, &data).expect("write should succeed.");

        let node: Node<ArcTreeId, Bytes<Normal>, Normal> = Node::new(key.clone(), data);
        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully")
            .expect("The data should exist.");

        assert_eq!(&get_node, &node.data());
        assert_ne!(old_hash, ml.hash());
        ml.tree()
            .check(&ml.inner.resolver)
            .expect("The tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_write_no_truncation, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");
        let data = bytes::Bytes::from("a long value");
        let data2 = bytes::Bytes::from("good");
        let (_keepalive, repo) = KV::setup_repo();
        let mut ml = new_merkle_layer::<KV>(&repo);
        ml.set(&key, &data).expect("setting node should succeed");
        let old_hash = ml.hash();

        let data_len = data.len();
        let node: Node<LazyTreeId, Bytes<Normal>, Normal> = Node::new(key.clone(), data);
        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully")
            .expect("The data should exist.");

        assert_eq!(&get_node, &node.data());

        ml.write(&key, 2, &data2).expect("write should succeed.");
        assert_ne!(old_hash, ml.hash());
        assert!(
            ml.inner
                .tree
                .is_inorder(&ml.inner.resolver)
                .expect("The tree should be retrieved successfully."),
            "AVL isn't in order: {ml:?}"
        );
        let node: Node<LazyTreeId, Bytes<Normal>, Normal> =
            Node::new(key.clone(), bytes::Bytes::from("a good value"));
        let get_node = ml
            .get(&key)
            .expect("The node should be retrieved successfully")
            .expect("The data should exist.");

        assert_eq!(get_node.len(), data_len);
        assert_eq!(&get_node, &node.data());
        ml.tree()
            .check(&ml.inner.resolver)
            .expect("the tree should be retrieved successfully.");
    });

    kv_test!(test_mavl_write_prop, KV,
        setup |repo| = { KV::setup_repo() },
    [
        keys in prop::collection::vec(any::<[u8; 2]>(), 0..10),
    ], {
        let data = bytes::Bytes::from(vec![0; 500]);
        let alternating = bytes::Bytes::from([1, 0]
            .iter()
            .cycle()
            .take(500)
            .cloned()
            .collect::<Vec<_>>());

        let mut ml = new_merkle_layer::<KV>(repo);
        let old_hash = ml.hash();

        for bytes in &keys {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            ml.set(&key, &data).expect("setting node should succeed");
            for offset in 0..250 {
                ml.write(&key, offset * 2, &[1]).expect("write should succeed.");
            }
        }

        if !keys.is_empty() {
            assert_ne!(old_hash, ml.hash());
        }

        for bytes in &keys {
            let key = Key::new(bytes).expect("Sizes less than KEY_MAX_SIZE");
            prop_assert_eq!(ml.get(&key)
                            .expect("The node should be retrieved successfully")
                            .expect("The data should exist."),
                            &alternating);
        }

        ml.tree().check(&ml.inner.resolver).expect("the tree should be retrieved successfully.");
    });

    #[derive(Debug, Clone)]
    enum GeneratedOperation {
        // Key, Value
        Set([u8; 2], Vec<u8>),
        // Key, Value, offset hint (used to generate a valid offset for existing values)
        Write([u8; 2], Vec<u8>, u8),
        // Key
        Delete([u8; 2]),
    }

    fn generated_operations_strategy(
        length: usize,
    ) -> impl Strategy<Value = Vec<GeneratedOperation>> {
        let count = length.div_ceil(10);

        (
            prop::collection::vec(any::<[u8; 2]>(), count),
            prop::collection::vec(prop::collection::vec(any::<u8>(), 0..64), count),
        )
            .prop_flat_map(move |(keys, values)| {
                prop::collection::vec(
                    prop_oneof![
                        (
                            proptest::sample::select(keys.clone()),
                            proptest::sample::select(values.clone()),
                        )
                            .prop_map(|(key, value)| GeneratedOperation::Set(key, value)),
                        (
                            proptest::sample::select(keys.clone()),
                            proptest::sample::select(values),
                            any::<u8>(),
                        )
                            .prop_map(|(key, value, offset_hint)| {
                                GeneratedOperation::Write(key, value, offset_hint)
                            }),
                        proptest::sample::select(keys).prop_map(GeneratedOperation::Delete),
                    ],
                    length,
                )
            })
    }

    kv_test!(test_merkle_layer_checkout_lazy_from_commit, KV: PersistentKeyValueStore,
        setup |repo| = { KV::setup_repo() },
    [
        operations in (1usize..100usize).prop_flat_map(generated_operations_strategy),
    ], {
        use std::collections::BTreeMap;
        use std::collections::BTreeSet;

        let persistence: Arc<KV> = KV::new(repo)
            .expect("Creating a persistence layer should succeed")
            .into();

        let mut merkle_layer = MerkleLayer::new(persistence.clone());
        let mut reference: BTreeMap<Key, Vec<u8>> = BTreeMap::new();
        let mut touched: BTreeSet<Key> = BTreeSet::new();

        for operation in operations {
            match operation {
                GeneratedOperation::Set(bytes, value) => {
                    let key = Key::new(&bytes).expect("Size less than KEY_MAX_SIZE");
                    merkle_layer
                        .set(&key, &value)
                        .expect("Set operation should succeed");
                    reference.insert(key.clone(), value);
                    touched.insert(key);
                }
                GeneratedOperation::Write(bytes, value, offset_hint) => {
                    let key = Key::new(&bytes).expect("Size less than KEY_MAX_SIZE");
                    let offset = match reference.get(&key) {
                        Some(existing) if !existing.is_empty() => {
                            1 + (offset_hint as usize % existing.len())
                        }
                        _ => 0,
                    };

                    merkle_layer
                        .write(&key, offset, &value)
                        .expect("Write operation should succeed");

                    let entry = reference.entry(key.clone()).or_default();
                    let new_len = offset
                        .checked_add(value.len())
                        .expect("Generated offset and value length should not overflow");
                    if entry.len() < new_len {
                        entry.resize(new_len, 0);
                    }
                    entry[offset..new_len].copy_from_slice(&value);
                    touched.insert(key);
                }
                GeneratedOperation::Delete(bytes) => {
                    let key = Key::new(&bytes).expect("Sizes less than KEY_MAX_SIZE");
                    merkle_layer
                        .delete(&key)
                        .expect("Delete operation should succeed");
                    reference.remove(&key);
                    touched.insert(key);
                }
            }
        }

        let expected_hash = merkle_layer.hash();
        let commit_opts = crate::storage::StoreOptions::default().with_node_data();
        let commit_id = merkle_layer.commit(&commit_opts).expect("Commit operation should succeed");

        let lazy_loaded = MerkleLayer::checkout(persistence, commit_id)
            .expect("Lazy checkout should succeed");
        let loaded_hash = lazy_loaded.hash();

        prop_assert_eq!(loaded_hash, expected_hash);

        for key in touched {
            let expected = reference.get(&key);
            let loaded = lazy_loaded
                .get(&key)
                .expect("Lookup in lazy-loaded tree should succeed");

            match (expected, loaded) {
                (Some(expected), Some(loaded)) => {
                    let mut loaded_bytes = vec![0; loaded.len()];
                    let bytes_read = loaded.read(0, &mut loaded_bytes);
                    prop_assert_eq!(bytes_read, loaded_bytes.len());
                    prop_assert_eq!(loaded_bytes.as_slice(), expected.as_slice());
                }
                (None, None) => {}
                (Some(_), None) => panic!("Expected an existing key in lazy-loaded tree: {key:?}"),
                (None, Some(_)) => panic!("Expected a missing key in lazy-loaded tree: {key:?}"),
            }
        }
    });

    // Hashing on several threads only fills the caches the fold reads, so the root hash is the
    // same with and without it. Checking out between rounds leaves nodes that are not loaded.
    kv_test!(test_hash_in_parallel_keeps_the_root_hash, KV: PersistentKeyValueStore,
        setup |repo| = { KV::setup_repo() },
    [
        rounds in prop::collection::vec(
            (1usize..200usize).prop_flat_map(generated_operations_strategy),
            1..4,
        ),
        fan_out in 0usize..4,
        budget in 0usize..8,
    ], {
        use std::collections::BTreeMap;

        use octez_riscv_data::hash::Hash;

        use crate::avl::node;
        use crate::avl::node::HashThreads;

        let persistence: Arc<KV> = KV::new(repo)
            .expect("Creating a persistence layer should succeed")
            .into();
        let threads = HashThreads::new(budget);

        let mut parallel = MerkleLayer::new(persistence.clone());
        let mut sequential = new_merkle_layer::<KV>(repo);
        let mut lengths: BTreeMap<Key, usize> = BTreeMap::new();

        for operations in rounds {
            for operation in operations {
                let operation = match operation {
                    GeneratedOperation::Set(bytes, value) => {
                        let key = Key::new(&bytes).expect("Size less than KEY_MAX_SIZE");
                        lengths.insert(key.clone(), value.len());
                        Operation::Set(key, value)
                    }
                    GeneratedOperation::Write(bytes, value, offset_hint) => {
                        let key = Key::new(&bytes).expect("Size less than KEY_MAX_SIZE");
                        let length = lengths.entry(key.clone()).or_default();
                        let offset = offset_hint as usize % (*length + 1);
                        *length = (*length).max(offset + value.len());
                        Operation::Write(key, offset, value)
                    }
                    GeneratedOperation::Delete(bytes) => {
                        let key = Key::new(&bytes).expect("Size less than KEY_MAX_SIZE");
                        lengths.remove(&key);
                        Operation::Delete(key)
                    }
                };

                apply_operation(&mut parallel, &operation);
                apply_operation(&mut sequential, &operation);
            }

            node::hash_in_parallel(parallel.tree(), fan_out, &threads);
            prop_assert_eq!(threads.left(), budget);

            let hash = Hash::from_foldable(sequential.tree());
            prop_assert_eq!(Hash::from_foldable(parallel.tree()), hash);

            let options = crate::storage::StoreOptions::default().with_node_data();
            let commit_id = parallel.commit(&options).expect("Commit should succeed");
            prop_assert_eq!(commit_id.as_hash(), &hash);

            parallel = MerkleLayer::checkout(persistence.clone(), commit_id)
                .expect("Lazy checkout should succeed");
        }
    });

    // - Add some data to the Merkle layer.
    // - Commit the data to relevant column family
    // - Check whether the data is persisted.
    // - Check whether the hash contained in the commit id
    //   is the same as the root hash
    kv_test!(test_merkle_layer_commit_persists_nodes, KV: PersistentKeyValueStore, {
        use crate::storage::Loadable;
        use crate::storage::Storable;
        use crate::storage::StoreOptions;

        let (_keepalive, repo) = KV::setup_repo();
        let mut merkle_layer = new_merkle_layer::<KV>(&repo);

        let keys = [
            Key::new(&[12]).unwrap(),
            Key::new(&[1]).unwrap(),
            Key::new(&[72]).unwrap(),
            Key::new(&[3]).unwrap(),
            Key::new(&[4]).unwrap(),
            Key::new(&[17]).unwrap(),
            Key::new(&[8]).unwrap(),
        ];

        let data = [
            bytes::Bytes::from_static(b"aasd"),
            bytes::Bytes::from_static(b"aksdja"),
            bytes::Bytes::from_static(b"agfgd"),
            bytes::Bytes::from_static(b"45gfgdf"),
            bytes::Bytes::from_static(b"sfdsdfsd"),
            bytes::Bytes::from_static(b"asdfsfd"),
            bytes::Bytes::from_static(b"asdfsdf"),
        ];

        for (key, data_elem) in keys.iter().zip(data.iter()) {
            merkle_layer
                .set(key, data_elem)
                .expect("setting node should succeed");
        }

        let commit_opts = StoreOptions::default().with_node_data();
        let commit_id = merkle_layer
            .commit(&commit_opts)
            .expect("The commit operation should not fail");

        for node in merkle_layer.inner.tree.iter(&merkle_layer.inner.resolver) {
            let node: &Node<LazyTreeId, LazyDataId, Normal> =
                node.expect("The node should be retrieved successfully");

            node.store(
                merkle_layer.inner.persistence.as_ref(),
                &StoreOptions::default().with_node_data(),
            )
            .expect("Storing node should succeed");

            // The node body is persisted under the hash of the tree that holds it, not under
            // the node's own hash.
            let node_tree_hash =
                Tree::<octez_riscv_data::hash::Hash>::present_hash(*node.hash());
            let loaded_node: Node<LazyTreeId, Bytes<Normal>, Normal> =
                Node::load(node_tree_hash, merkle_layer.inner.persistence.as_ref())
                    .expect("Loading node should succeed");

            assert_eq!(node.hash(), loaded_node.hash());
            assert_eq!(node.balance_factor(), loaded_node.balance_factor());
            assert_eq!(node.key().as_ref(), loaded_node.key().as_ref());

            let node_data = node.resolve_data(&merkle_layer.inner.resolver).expect("Loading data should succeed");
            assert_eq!(node_data, loaded_node.data());
        }

        let root_hash = merkle_layer.hash();
        assert_eq!(*commit_id.as_hash(), root_hash);
    });

    // A batch lost while a commit is storing its nodes may have held some of them, so the commit
    // fails, and the next one writes every node again.
    #[cfg(rocksdb)]
    #[test]
    fn test_commit_fails_when_a_batch_is_lost_meanwhile() {
        use crate::errors::OperationalError;
        use crate::persistence_layer::PersistenceLayer;
        use crate::storage::StoreOptions;
        use crate::storage::TestKeyValueStoreSetup;

        let (_keepalive, repo) = PersistenceLayer::setup_repo();
        let mut merkle_layer = new_merkle_layer::<PersistenceLayer>(&repo);
        let keys = (0..16u8).map(|key| Key::new(&[key]).expect("Size less than KEY_MAX_SIZE"));

        for key in keys.clone() {
            merkle_layer
                .set(&key, b"value")
                .expect("Set operation should succeed");
        }

        let options = StoreOptions::default().with_node_data();
        repo.merkle_store().lose_batch_after(3);

        assert!(matches!(
            merkle_layer.commit(&options),
            Err(OperationalError::NodesLost)
        ));

        let commit_id = merkle_layer
            .commit(&options)
            .expect("Committing again should succeed");
        let checked_out = MerkleLayer::checkout(merkle_layer.inner.persistence.clone(), commit_id)
            .expect("Lazy checkout should succeed");

        for key in keys {
            assert!(
                checked_out
                    .get(&key)
                    .expect("Every node should be in the store")
                    .is_some()
            );
        }
    }

    kv_test!(test_prove_delete, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");

        let (_keepalive, repo) = KV::setup_repo();
        let persistence: Arc<KV> = KV::new(&repo)
            .expect("Creating a persistence layer should succeed")
            .into();
        let resolver = ProveResolver::start(LazyResolver::new(persistence));
        let mut ml: MerkleLayer<KV, Prove<'static>> = MerkleLayer {
            inner: ProveImpl {
                initial_tree: LazyTreeId::default(),
                working_tree: Tree::default(),
                resolver,
            },
        };
        ml.delete(&key)
            .expect("deleting a key that doesn't exist should succeed");

        ml.set(&key, b"delete")
            .expect("setting node should succeed");
        ml.delete(&key).expect("delete should succeed");

        let got = ml
            .get(&key)
            .expect("The node should be retrieved successfully.");
        assert!(got.is_none(), "data should not exist after deletion");
    });

    kv_test!(test_prove_multiple_keys, KV, {
        let keys = [Key::new(&[0]), Key::new(&[1]), Key::new(&[2])]
            .map(|r| r.expect("Size less than KEY_MAX_SIZE"));
        let data: [&[u8]; 3] = [b"too cold", b"too hot", b"just right"];

        let (_keepalive, repo) = KV::setup_repo();
        let persistence: Arc<KV> = KV::new(&repo)
            .expect("Creating a persistence layer should succeed")
            .into();
        let resolver = ProveResolver::start(LazyResolver::new(persistence));
        let mut ml: MerkleLayer<KV, Prove<'static>> = MerkleLayer {
            inner: ProveImpl {
                initial_tree: LazyTreeId::default(),
                working_tree: Tree::default(),
                resolver,
            },
        };
        for (key, datum) in keys.iter().zip(data.iter()) {
            ml.set(key, datum).expect("setting node should succeed");
        }

        for (key, datum) in keys.iter().zip(data.iter()) {
            let got = ml
                .get(key)
                .expect("The node should be retrieved successfully.")
                .expect("data should exist");
            assert_eq!(got, datum);
        }
    });

    kv_test!(test_prove_clone_with_cow, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");

        let (_keepalive, repo) = KV::setup_repo();
        let persistence: Arc<KV> = KV::new(&repo)
            .expect("Creating a persistence layer should succeed")
            .into();
        let resolver = ProveResolver::start(LazyResolver::new(persistence));
        let mut ml: MerkleLayer<KV, Prove<'static>> = MerkleLayer {
            inner: ProveImpl {
                initial_tree: LazyTreeId::default(),
                working_tree: Tree::default(),
                resolver,
            },
        };
        let cow_data = "🐮<(prove a moo!)";
        ml.set(&key, cow_data.as_bytes())
            .expect("setting node should succeed");

        let (_keepalive, repo) = KV::setup_repo();
        let kv: Arc<KV> = KV::new(&repo)
            .expect("Creating a persistence layer should succeed")
            .into();

        let mut ml2 = ml.clone_with(kv);
        let cow_data2 = "🐮<(mooify a moo!)";
        ml2.set(&key, cow_data2.as_bytes())
            .expect("setting node should succeed");

        // Original should be unchanged.
        let got_original = ml
            .get(&key)
            .expect("The node should be retrieved successfully.")
            .expect("data should exist");
        assert_eq!(got_original, &cow_data.as_bytes().to_vec());

        // Clone should have the new value.
        let got_clone = ml2
            .get(&key)
            .expect("The node should be retrieved successfully.")
            .expect("data should exist");
        assert_eq!(got_clone, &cow_data2.as_bytes().to_vec());
    });

    kv_test!(test_prove_write_partial, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");

        let (_keepalive, repo) = KV::setup_repo();
        let persistence: Arc<KV> = KV::new(&repo)
            .expect("Creating a persistence layer should succeed")
            .into();
        let resolver = ProveResolver::start(LazyResolver::new(persistence));
        let mut ml: MerkleLayer<KV, Prove<'static>> = MerkleLayer {
            inner: ProveImpl {
                initial_tree: LazyTreeId::default(),
                working_tree: Tree::default(),
                resolver,
            },
        };
        ml.set(&key, b"partial")
            .expect("setting node should succeed");
        ml.write(&key, 4, b"ying").expect("write should succeed");

        let got = ml
            .get(&key)
            .expect("The node should be retrieved successfully.")
            .expect("The data should exist");

        assert_eq!(got, b"partying");
    });

    kv_test!(test_prove_verify_round_trip, KV, {
        let keys = [Key::new(&[0]), Key::new(&[1]), Key::new(&[2])]
            .map(|r| r.expect("Size less than KEY_MAX_SIZE"));

        // `Normal` mode
        let (_keepalive, repo) = KV::setup_repo();
        let mut normal_ml = new_merkle_layer::<KV>(&repo);
        normal_ml
            .set(&keys[0], &[])
            .expect("setting node should succeed");
        normal_ml
            .set(&keys[1], b"prove to verify")
            .expect("setting node should succeed");

        // Causes the tree to rotate
        normal_ml
            .set(&keys[2], &[])
            .expect("setting node should succeed");

        // `Prove` mode
        let prove_ml = normal_ml.start_proof();

        // Read to mark it as present in the proof
        let node = prove_ml
            .get(&keys[1])
            .expect("The node should be retrieved successfully.")
            .expect("The data should exist");
        assert_eq!(node, b"prove to verify");

        // Verify mode
        let proof = MerkleProof::from_foldable(&prove_ml);
        let verify_ml: MerkleLayer<KV, Verify> =
            MerkleLayer::from_proof(proof).expect("The proof should be deserialisable");

        let node = verify_ml
            .get(&keys[1])
            .expect("The node should be retrieved successfully.")
            .expect("The data should exist");
        assert_eq!(node, b"prove to verify");
    });

    kv_test!(test_verify_delete, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml: MerkleLayer<KV, Verify> = new_verify_layer::<KV>(&repo);
        ml.delete(&key)
            .expect("deleting a key that doesn't exist should succeed");

        ml.set(&key, b"delete")
            .expect("setting node should succeed");
        ml.delete(&key).expect("delete should succeed");

        let got = ml
            .get(&key)
            .expect("The node should be retrieved successfully.");
        assert!(got.is_none(), "data should not exist after deletion");
    });

    kv_test!(test_verify_multiple_keys, KV, {
        let keys = [Key::new(&[0]), Key::new(&[1]), Key::new(&[2])]
            .map(|r| r.expect("Size less than KEY_MAX_SIZE"));
        let data: [&[u8]; 3] = [b"too cold", b"too hot", b"just right"];

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml: MerkleLayer<KV, Verify> = new_verify_layer::<KV>(&repo);
        for (key, datum) in keys.iter().zip(data.iter()) {
            ml.set(key, datum).expect("setting node should succeed");
        }

        for (key, datum) in keys.iter().zip(data.iter()) {
            let got = ml
                .get(key)
                .expect("The node should be retrieved successfully.")
                .expect("data should exist");
            assert_eq!(got, datum);
        }
    });

    kv_test!(test_verify_clone_with_cow, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml: MerkleLayer<KV, Verify> = new_verify_layer::<KV>(&repo);
        let cow_data = "🐮<(verify a moo!)";
        ml.set(&key, cow_data.as_bytes())
            .expect("setting node should succeed");

        let kv: Arc<KV> = KV::new(&repo)
            .expect("Creating a persistence layer should succeed")
            .into();

        let mut ml2 = ml.clone_with(kv);
        let cow_data2 = "🐮<(mooify a moo!)";
        ml2.set(&key, cow_data2.as_bytes())
            .expect("setting node should succeed");

        // Original should be unchanged.
        let got_original = ml
            .get(&key)
            .expect("The node should be retrieved successfully.")
            .expect("data should exist");
        assert_eq!(got_original, &cow_data.as_bytes().to_vec());

        // Clone should have the new value.
        let got_clone = ml2
            .get(&key)
            .expect("The node should be retrieved successfully.")
            .expect("data should exist");
        assert_eq!(got_clone, &cow_data2.as_bytes().to_vec());
    });

    kv_test!(test_verify_write_partial, KV, {
        let key = Key::new(&[1]).expect("Size less than KEY_MAX_SIZE");

        let (_keepalive, repo) = KV::setup_repo();
        let mut ml: MerkleLayer<KV, Verify> = new_verify_layer::<KV>(&repo);
        ml.set(&key, b"partial")
            .expect("setting node should succeed");
        ml.write(&key, 4, b"ying").expect("write should succeed");

        let got = ml
            .get(&key)
            .expect("The node should be retrieved successfully.")
            .expect("The data should exist");

        assert_eq!(got, b"partying");
    });

    kv_test!(test_prove_hash, KV, {
        let keys = [Key::new(&[0]), Key::new(&[1]), Key::new(&[2])]
            .map(|r| r.expect("Size less than KEY_MAX_SIZE"));

        let (_keepalive, repo) = KV::setup_repo();
        let mut normal_ml = new_merkle_layer::<KV>(&repo);
        normal_ml
            .set(&keys[0], &[])
            .expect("setting node should succeed");
        normal_ml
            .set(&keys[1], &[])
            .expect("setting node should succeed");
        normal_ml
            .set(&keys[2], &[])
            .expect("setting node should succeed");

        let normal_hash = normal_ml.hash();

        let prove_ml = normal_ml.start_proof();

        assert_eq!(normal_hash, prove_ml.hash());
    });

    kv_test!(test_read_only_proof_hash_matches_hash_fold, KV, {
        let keys = [Key::new(&[0]), Key::new(&[1]), Key::new(&[2])]
            .map(|r| r.expect("Size less than KEY_MAX_SIZE"));

        let (_keepalive, repo) = KV::setup_repo();
        let mut normal_ml = new_merkle_layer::<KV>(&repo);
        normal_ml
            .set(&keys[0], b"alpha")
            .expect("set should succeed");
        normal_ml
            .set(&keys[1], b"beta")
            .expect("set should succeed");
        normal_ml
            .set(&keys[2], b"gamma")
            .expect("set should succeed");

        let normal_hash = normal_ml.hash();

        let prove_ml = normal_ml.start_proof();

        // Read-only: access keys without any mutation.
        let got = prove_ml
            .get(&keys[0])
            .expect("get should succeed")
            .expect("key should exist");
        assert_eq!(got, b"alpha");

        let got = prove_ml
            .get(&keys[2])
            .expect("get should succeed")
            .expect("key should exist");
        assert_eq!(got, b"gamma");

        assert_eq!(
            normal_hash,
            prove_ml.hash(),
            "read-only prove step must not change the hash"
        );

        let proof = MerkleProof::from_foldable(&prove_ml);
        assert_eq!(
            normal_hash,
            proof.root_hash(),
            "read-only proof root hash must match the original HashFold"
        );
    });

    kv_test!(test_prove_verify_round_trip_write, KV, {
        let keys = [Key::new(&[1]), Key::new(&[2]), Key::new(&[3])]
            .map(|r| r.expect("key should be valid"));

        // ---- Normal: build a three-node tree ----
        let (_keepalive, repo) = KV::setup_repo();
        let mut normal_ml = new_merkle_layer::<KV>(&repo);
        normal_ml
            .set(&keys[0], b"alpha")
            .expect("set should succeed");
        normal_ml
            .set(&keys[1], b"beta")
            .expect("set should succeed");
        normal_ml
            .set(&keys[2], b"gamma")
            .expect("set should succeed");

        let initial_hash = normal_ml.hash();

        // ---- Prove: start proof, read key2, write key2 ----
        let mut prove_ml = normal_ml.start_proof();

        let data = prove_ml
            .get(&keys[1])
            .expect("get should succeed")
            .expect("key should exist");
        assert_eq!(data, b"beta");

        prove_ml
            .write(&keys[1], 0, b"BETA")
            .expect("write should succeed");

        let expected_hash = prove_ml.hash();
        assert_ne!(initial_hash, expected_hash, "write should change the hash");

        // ---- Generate proof ----
        let merkle_proof = MerkleProof::from_foldable(&prove_ml);

        // ---- Verify: deserialize proof, replay identical ops ----
        let mut verify_ml: MerkleLayer<KV, Verify> =
            MerkleLayer::from_proof(merkle_proof).expect("proof deserialization should succeed");

        let final_hash = catch_not_found(move || {
            let data = verify_ml
                .get(&keys[1])
                .expect("get should succeed")
                .expect("key should be present in proof");
            assert_eq!(data, b"beta", "verify should see initial data");

            verify_ml
                .write(&keys[1], 0, b"BETA")
                .expect("write should succeed");

            verify_ml.hash()
        })
        .expect("verify operations should not trigger not_found");

        assert_eq!(
            expected_hash, final_hash,
            "prove and verify hashes should match after identical get + write operations"
        );
    });

    kv_test!(prove_verify_round_trips_mixed, KV,
    [
        setup_keys in prop::collection::vec(any::<[u8; 2]>(), 1..30),
        seed in 0..100usize,
    ], {
        let keys: Vec<Key> = setup_keys
            .iter()
            .map(|b| Key::new(b).expect("key should be valid"))
            .collect();

        // Track each key's current data length so generated ops stay valid as state evolves.
        // Initial lengths mirror the per-key length used during setup.
        let mut lengths: std::collections::HashMap<Key, usize> = setup_keys
            .iter()
            .zip(keys.iter())
            .map(|(bytes, k)| (k.clone(), setup_data_len(bytes)))
            .collect();

        let mut operations = Vec::new();
        let ops_count = seed % 20;
        for i in 0..ops_count {
            let key = keys[i % keys.len()].clone();
            let data = vec![seed as u8; 5];
            match (i + seed) % 4 {
                0 => {
                    lengths.insert(key.clone(), data.len());
                    operations.push(Operation::Set(key, data));
                }
                1 => {
                    lengths.remove(&key);
                    operations.push(Operation::Delete(key));
                }
                2 => match lengths.get(&key).copied() {
                    Some(len) => {
                        let offset = (i + seed) % (len + 1);
                        lengths.insert(key.clone(), std::cmp::max(len, offset + data.len()));
                        operations.push(Operation::Write(key, offset, data));
                    }
                    None => {
                        lengths.insert(key.clone(), data.len());
                        operations.push(Operation::Set(key, data));
                    }
                },
                _ => match lengths.get(&key).copied() {
                    Some(len) => {
                        // Vary offset across in-bounds, end-of-data and one past the end so the
                        // read clamps to the data length and zero-byte cases are exercised.
                        let offset = (i + seed) % (len + 2);
                        let count = 1 + ((i + seed) % 7);
                        operations.push(Operation::Read(key, offset, count));
                    }
                     None => {
                        lengths.insert(key.clone(), data.len());
                        operations.push(Operation::Set(key, data));
                    }
                },
            }
        }

        assert_prove_mode_correct::<KV>(&setup_keys, &operations);
    });

    // no structural change as every key already exists.
    kv_test!(prove_verify_round_trips_writes_only, KV,
    [
        setup_keys in prop::collection::vec(any::<[u8; 2]>(), 1..30),
        offsets in prop::collection::vec(any::<usize>(), 1..30),
    ], {
        let step_ops: Vec<Operation> = setup_keys
            .iter()
            .enumerate()
            .map(|(i, bytes)| {
                let key = Key::new(bytes).expect("key should be valid");
                // The offset must be valid for the existing data length.
                let offset = offsets[i % offsets.len()] % (setup_data_len(bytes) + 1);
                Operation::Write(key, offset, vec![0xAA; 1 + (i % 8)])
            })
            .collect();

        assert_prove_mode_correct::<KV>(&setup_keys, &step_ops);
    });

    kv_test!(prove_verify_round_trips_deletes_only, KV,
    [
        setup_keys in prop::collection::vec(any::<[u8; 2]>(), 1..30),
        delete_indices in prop::collection::vec(any::<usize>(), 1..10),
    ], {
        let keys: Vec<Key> = setup_keys
            .iter()
            .map(|b| Key::new(b).expect("key should be valid"))
            .collect();

        let step_ops: Vec<Operation> = delete_indices
            .iter()
            .map(|&i| Operation::Delete(keys[i % keys.len()].clone()))
            .collect();

        assert_prove_mode_correct::<KV>(&setup_keys, &step_ops);
    });

    // prove_verify_insertions: sets on new keys (insertions + rotations)
    kv_test!(prove_verify_round_trips_insertions, KV,
    [
        setup_keys in prop::collection::vec(any::<[u8; 2]>(), 1..20),
        new_keys in prop::collection::vec(any::<[u8; 2]>(), 1..10),
    ], {
        let step_ops: Vec<Operation> = new_keys
            .iter()
            // ensure we don't accidentally mix insertions with overwritting old keys
            // - the proof system doesn't currently support this
            .enumerate()
            .map(|(i, bytes)| {
                let key = Key::new(bytes).expect("key should be valid");
                Operation::Set(key, vec![0xBB; 1 + (i % 8)])
            })
            .collect();

        assert_prove_mode_correct::<KV>(&setup_keys, &step_ops);
    });

    // Reads via [`Operation::Read`] do not change the hash, but they record byte ranges in the
    // proof so Verify mode can satisfy the same reads without triggering `not_found`.
    kv_test!(prove_verify_round_trips_reads, KV,
    [
        setup_keys in prop::collection::vec(any::<[u8; 2]>(), 1..30),
        // Setup lengths vary per key (see `setup_data_len`); the upper bound exceeds the maximum
        // setup length so we also cover the past-the-end clamp case.
        offsets in prop::collection::vec(0usize..=12, 1..30),
        counts in prop::collection::vec(1usize..=15, 1..30),
    ], {
        let keys: Vec<Key> = setup_keys
            .iter()
            .map(|b| Key::new(b).expect("key should be valid"))
            .collect();

        let step_ops: Vec<Operation> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| {
                let offset = offsets[i % offsets.len()];
                let count = counts[i % counts.len()];
                Operation::Read(key.clone(), offset, count)
            })
            .collect();

        assert_prove_mode_correct::<KV>(&setup_keys, &step_ops);
    });
}
