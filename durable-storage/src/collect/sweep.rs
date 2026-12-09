// SPDX-FileCopyrightText: 2026 Trilitech <contact@trili.tech>
//
// SPDX-License-Identifier: MIT

//! Reclaiming the Merkle nodes no retained root holds.
//!
//! Removing commit directories cannot touch these. Node bodies are content-addressed, so every
//! version of every node is a distinct live key that nothing ever deletes, and the store grows with
//! the total number of node writes over a repository's lifetime rather than with the size of the
//! state. This is the part that deletes those keys.
//!
//! # Only the nodes in question
//!
//! Each node is listed in the store's write log under the commit it was last known to be held by.
//! A round at a floor reads only the entries below that floor: a node a retained commit wrote, or
//! one an earlier round proved still held, sorts at or above the floor and is never looked at.
//!
//! That is what keeps a round proportional to the garbage rather than to the store. Considering
//! every node instead costs the whole repository on every round however little there is to reclaim,
//! which at hundreds of millions of entries is hours of work and tens of gigabytes of bookkeeping.
//!
//! A candidate that turns out to be live is relisted under the most recent root that holds it, which
//! lifts it out of the range future rounds scan until the floor passes that root. A node that stays
//! live is therefore examined about once per retention window rather than once per round.
//!
//! Candidates are read in batches and each is settled as it is reached, so a round holds a batch
//! rather than a store.
//!
//! # Deciding liveness upwards
//!
//! A candidate is live when a retained root still reaches it. That is asked from the node's own
//! side, by walking the reverse edges upwards, rather than by traversing every retained root
//! downwards. Each answer is memoised, and each edge that led to one is stamped with the root it led
//! to, so a later walk through the same edge stops there.
//!
//! A stamp is only ever written where the node is provably reachable from the stamped root. Nodes
//! are content-addressed and therefore immutable, so if a parent is reachable from a root and that
//! parent refers to a child, the child is reachable from that root too, permanently. A stale stamp
//! costs a walk and an over-generous one retains garbage; neither can drop something still live.
//!
//! The graph cannot contain a cycle: a node's hash is derived from its children's, so a node can
//! never be its own ancestor.

use std::collections::HashMap;

use octez_riscv_data::hash::Hash;

use super::Suspend;
use crate::avl::node::stored_children;
use crate::errors::Error;
use crate::errors::OperationalError;
use crate::journal::Seq;
use crate::merkle_store::MerkleStore;
use crate::merkle_store::Stamp;

/// How many candidates a round reads before reading more.
///
/// Bounds what a round holds to a batch and the answers worked out for it. Large enough that the
/// scan is sequential rather than a seek per node, small enough that the memory is a constant.
const BATCH: usize = 8192;

/// What a sweep of the Merkle store reclaimed.
#[derive(Debug, Default, PartialEq, Eq, Clone, Copy)]
pub struct SweptNodes {
    /// Node bodies removed.
    pub nodes: usize,

    /// Bytes those bodies occupied, keys included.
    pub bytes: u64,

    /// Reverse edges removed with them.
    pub edges: usize,

    /// Candidates considered, whether or not they turned out to be dead.
    ///
    /// What the round cost, as against [`SweptNodes::nodes`], which is what it achieved.
    pub examined: usize,

    /// Whether the sweep stopped early because it was asked to.
    ///
    /// What it deleted is deleted; the rest is left for the next round, which starts again from what
    /// the log lists.
    pub suspended: bool,
}

/// Delete every node in `store` that no root in `roots` still reaches.
///
/// `roots` maps the tree hash a database was committed at to the sequence number of the most recent
/// retained registry commit that names it. `floor` is the sequence number being collected at, which
/// every retained root is at or above.
pub fn sweep(
    store: &MerkleStore,
    roots: &HashMap<Hash, Seq>,
    floor: Seq,
    suspend: &Suspend,
) -> Result<SweptNodes, OperationalError> {
    // Where a live candidate is relisted. Above every floor this round or an earlier one could use,
    // so settling a node keeps it out of the scan until the floor passes the newest retained root.
    let newest = roots.values().copied().max().unwrap_or(floor);

    // Collection is refused while a commit is pending, so this is normally empty. A node left in it
    // would have no `written` entry for this round to list, nor edges into its children.
    store.flush_nodes()?;

    let mut swept = SweptNodes::default();

    // The last entry settled, so the next batch resumes after it rather than re-reading entries
    // that are still below the floor.
    let mut after = None;

    loop {
        let batch = store.candidates_below(floor, BATCH, after.clone())?;

        if batch.is_empty() {
            return Ok(swept);
        }

        // Answers are kept per batch rather than per round. Within a batch the same ancestors are
        // asked about repeatedly; holding them for the whole round is what would make the memory
        // grow with the store rather than stay a constant.
        let mut liveness = Liveness {
            store,
            roots,
            floor,
            known: HashMap::new(),
        };

        for (seq, key) in batch {
            if suspend.requested() {
                swept.suspended = true;
                return Ok(swept);
            }

            swept.examined += 1;

            if liveness.of(&key)?.is_some() {
                // Still held, so it moves to the newest root that holds it. Without that it would be
                // a candidate again on every later round, which is the cost this design avoids.
                store.log_written(newest, &key)?;
            } else {
                // An entry whose body has already gone frees nothing, and must not be counted as
                // a collection. Noting one replaces the store's identity, which costs the next
                // commit a rewrite of everything it still holds resident - and that rewrite
                // re-lists those nodes, manufacturing the very entries that would do it again.
                let present = node_present(store, &key)?;

                // Noted before the first removal, so a crash part-way still leaves a store that
                // knows an absent node may be one it collected.
                if present && swept.nodes == 0 {
                    store.note_collected()?;
                }

                let removed = remove_node(store, &key)?;

                if present {
                    swept.nodes += 1;
                    swept.bytes += removed.bytes;
                    swept.edges += removed.edges;
                }
            }

            store.unlog_written(seq, &key)?;
            after = Some((seq, key));
        }
    }
}

/// Whether a node body is still there to be removed.
///
/// A listed node whose body has gone is ordinary: an earlier round can have deleted it through a
/// lower listing while a higher one survived above the floor. It is what distinguishes a round
/// that reclaimed something from one that only tidied its own bookkeeping.
fn node_present(store: &MerkleStore, key: &[u8]) -> Result<bool, OperationalError> {
    match store.get(key) {
        Ok(_) => Ok(true),
        Err(Error::InvalidArgument(_)) => Ok(false),
        // A node this store already collected is gone, which is exactly what this asks.
        Err(Error::Operational(OperationalError::NodeCollected { .. })) => Ok(false),
        Err(Error::Operational(error)) => Err(error),
    }
}

/// What removing one node freed.
struct Removed {
    bytes: u64,
    edges: usize,
}

/// Delete the node stored under `key` and every edge that mentions it.
///
/// The edges into its children go with it: they record that this node referred to them, and it no
/// longer exists to. The edges to its own parents go too - every parent of a dead node is itself
/// dead, or the node would have been live through it.
fn remove_node(store: &MerkleStore, key: &[u8]) -> Result<Removed, OperationalError> {
    let mut removed = Removed {
        bytes: Hash::DIGEST_SIZE as u64,
        edges: 0,
    };

    // Read before deleting: the body is the only record of what this node referred to. A body
    // that is already gone is what a repeated round finds, and is not an error - but a read that
    // failed for any other reason is, and must not be taken for an absent body: the edges into
    // this node's children would then never be removed, and nothing revisits it to find them.
    let children = match store.get(key) {
        Ok(body) => {
            removed.bytes += body.as_ref().len() as u64;
            stored_children(body.as_ref())?
        }
        Err(Error::InvalidArgument(_)) => Vec::new(),
        // Also absent. Once this store has collected, an absent node is reported as collected
        // rather than as missing - which is right for a reader, but here the sweep is the thing
        // that collected it, and finding its own earlier work already done is ordinary.
        Err(Error::Operational(OperationalError::NodeCollected { .. })) => Vec::new(),
        Err(Error::Operational(error)) => return Err(error),
    };

    removed.edges += children.len();
    removed.edges += store.delete_node(key, &children)?;

    Ok(removed)
}

/// Read a store key back as the hash it is.
///
/// Anything of another length was not written by the Merkle layer, so it is nobody's root.
fn hash_of(key: &[u8]) -> Option<Hash> {
    <[u8; Hash::DIGEST_SIZE]>::try_from(key)
        .ok()
        .map(Hash::from)
}

/// Answers, and remembers, whether a node is still held by a retained root.
struct Liveness<'a> {
    store: &'a MerkleStore,
    roots: &'a HashMap<Hash, Seq>,
    floor: Seq,

    /// What has already been decided. `None` records a node shown to be unreachable, which is worth
    /// remembering as much as the other answer: its children ask the same question next.
    known: HashMap<Vec<u8>, Option<Seq>>,
}

impl Liveness<'_> {
    /// The most recent retained root holding the node under `key`, if any still does.
    fn of(&mut self, key: &[u8]) -> Result<Option<Seq>, OperationalError> {
        if let Some(known) = self.known.get(key) {
            return Ok(*known);
        }

        let answer = self.compute(key)?;
        self.known.insert(key.to_vec(), answer);

        Ok(answer)
    }

    /// Work out the answer for `key`, without consulting what is already known about it.
    fn compute(&mut self, key: &[u8]) -> Result<Option<Seq>, OperationalError> {
        // A retained root holds itself.
        if let Some(seq) = hash_of(key).and_then(|hash| self.roots.get(&hash)) {
            return Ok(Some(*seq));
        }

        let parents = self.store.parents_of(key)?;
        let mut held_by = None;

        for (parent, stamp) in &parents {
            // The stamp already says a retained root holds this child, so there is nothing to walk.
            if stamp.holds_at(self.floor) {
                return Ok(Some(self.floor));
            }

            if let Some(seq) = self.of(parent)? {
                held_by = Some(held_by.map_or(seq, |best: Seq| best.max(seq)));
            }
        }

        // Record what was learned on the edges that led to it, so a later walk through the same edge
        // stops there. Only edges to a live parent are stamped, which is what keeps a stamp a proof
        // rather than a guess.
        if let Some(seq) = held_by {
            for (parent, _) in &parents {
                if self.of(parent)?.is_some() {
                    self.store.stamp_edge(key, parent, Stamp::at(seq))?;
                }
            }
        }

        Ok(held_by)
    }
}

/// Roots that a sweep must not collect, and how recently each was committed.
///
/// Deliberately a plain map rather than anything cleverer: the number of retained roots is the
/// retention window, not the size of the state.
pub type RetainedRoots = HashMap<Hash, Seq>;
