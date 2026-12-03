// SPDX-FileCopyrightText: 2026 Nomadic Labs <contact@nomadic-labs.com>
//
// SPDX-License-Identifier: MIT

//! Durable storage lifecycle of the Etherlink kernel run by the EVM node, for blocks of ERC-20
//! transfers: storage accesses, state-root hashing and commits, with optional checkouts and garbage
//! collection.
//!
//! The durable storage is modelled as a [`Registry`] of the kernel's five keyspaces (see
//! [`BASE_DB`] and the following constants). Blocks of ERC-20 transfers are replayed from the
//! recorded store-access trace, with each transfer between a random sender and recipient drawn from
//! the prepopulated accounts, so the number of dirtied keys grows with the block size. The Tezos
//! keyspaces are prepopulated but never touched afterwards.
//!
//! As the kernel does with the Tezos runtime enabled, each block copies the four world-state and
//! accounts keyspaces into `/tmp` backups (further databases of the registry) after its setup, so
//! that it could revert. It runs against the originals, and clears the backups at its end.
//!
//! A number of warm-up blocks are run, then the measured ones, all on one chain. Each block is
//! timed in parts: storage access, split into its critical part (replaying its accesses, and
//! copying and clearing the backups) and the catch-up (waiting for the accounts keyspaces' Merkle
//! workers to apply the block's writes, if they are hashed), waiting for pending asynchronous
//! commits before a checkout, and the end of the block: hashing the two accounts keyspaces (as the
//! kernel does for its state roots), if enabled, and committing the registry, if the block is one
//! that commits. Checkouts and garbage collections, with their compactions, are timed separately.
//! At the end of the run, each part, the end of the block, the whole block, the checkouts and the
//! collections are summarised over the measured blocks (commits over those that commit), followed
//! by the throughput in transactions per second over the measured blocks' durations.
//!
//! After each block, a summary is printed: the block's duration, split into its parts, and, if it
//! commits, how much the committed state on disk grew, and the sizes of the committed state and of
//! the working databases.
//! Each checkout and collection is printed on its own line with its duration; a collection also
//! with what it removed and how much disk it freed.
//!
//! The benchmark runs for hours with the default sizes, so it only runs when opted into with
//! `RUN_ETHERLINK_BENCH=1`; otherwise, as when `cargo bench` runs every benchmark of the crate, it
//! exits at once.
//!
//! Configuration, through environment variables:
//!
//! - `BLOCK_COUNT`: measured blocks.
//! - `WARM_UP_BLOCKS`: blocks run before the measured ones, left out of the summary.
//! - `TRANSACTIONS_PER_BLOCK`: ERC-20 transfers per block. The block's values are scaled from
//!   those of the recorded block of [`TRACE_TRANSACTIONS`] transactions: its blueprint (written and
//!   deleted within the block, so never committed) and its transaction receipts and objects in
//!   proportion, and the block itself by a transaction hash each. Beyond about 2,200 transfers, the
//!   blueprint is larger than the 512 KiB a sequencer blueprint can take.
//! - `COMMIT_INTERVAL_BLOCKS`: commit every this many blocks.
//! - `CHECKOUT_INTERVAL_BLOCKS`: check the registry out afresh from the last commit every this
//!   many blocks, instead of continuing from the in-memory state. `0` never checks out. Must be a
//!   multiple of `COMMIT_INTERVAL_BLOCKS`, so that no uncommitted block is dropped.
//! - `HASH_STATE_ROOTS`: whether to hash the accounts keyspaces at the end of every block.
//! - `COMMIT_TYPE`: how blocks commit, one of:
//!   - `full` (the default): a Merkle commit with [`Registry::commit`].
//!   - `async`: a Merkle commit with [`Registry::commit_async`]. The timed commit is then the call
//!     alone. Commits stay in flight, overlapping the following blocks, and are collected once
//!     complete. They are waited for only before a checkout (the flush wait), before a collection
//!     (untimed), and at the end of the run (the final flush wait, which the time per block spreads
//!     over the measured blocks). The growth reported with each block that commits is that of the
//!     committed state since the previous measurement, and the sizes are those before its commit.
//!     They are measured only when no earlier commit is in flight, so that measuring overlaps no
//!     flush.
//!   - `partial`: the first commit is a Merkle commit and every later one a partial commit
//!     ([`Registry::commit_partial`]). Checkouts are then all from that first commit, and
//!     collections retain it as the base of the partial commits they target.
//! - `GC_INTERVAL_BLOCKS`: collect garbage every this many blocks. `0` never collects. Must be a
//!   multiple of `COMMIT_INTERVAL_BLOCKS`.
//! - `GC_KEEP_COMMITS`: how many of the most recent commits a collection retains.
//! - `ZIPF_EXPONENT`: draw the senders and recipients of transfers from a Zipf distribution of
//!   this exponent over the accounts, rather than uniformly. Popular accounts are spread across the
//!   key space, as each account's keys are derived from its rank.
//! - `NODE_CACHE_MIB`: capacity in MiB of the block cache for Merkle node bodies in the run's
//!   repository. Unset uses the default of [`RepositoryConfig`].
//! - `ACCESS_STATS`: time every replayed access and print, at the end of the run, where the
//!   critical part of storage access went: by database, access and key, split by whether the key
//!   was read or written before, with the lookups that caches of the last keys touched would have
//!   served, and the time of each phase and copy. The bookkeeping is itself inside the critical
//!   part, so its total is somewhat inflated.
//! - `JSON_OUT`: append the means of the timed parts and the throughput to this file, as one line
//!   of JSON per run.
//! - `PAGE_CACHE_DROPPED`: set by a caller that dropped the page cache before the run, so that
//!   reusing the prepopulated repository does not warn of a warm cache.
//! - `ETH_ACCOUNT_COUNT`, `EVM_WORLD_STATE_KEYS_COUNT`, `TEZ_ACCOUNTS_KEYS_COUNT`,
//!   `TEZ_WORLD_STATE_KEYS_COUNT`: prepopulation sizes.
//! - `ETHERLINK_BENCH_DIR`: where the repositories live. Nothing else in it is touched. The run's
//!   repository is wiped at the start and at the end of the run.
//!
//! The prepopulated repository is kept in `ETHERLINK_BENCH_DIR` beside the run's, which is built
//! from it by hard links. If one built with the same prepopulation sizes is already there, it is
//! reused rather than built again. It is removed at the end of the run unless the benchmark is
//! passed `--keep-prepopulated-context`, for example:
//!
//! ```text
//! RUN_ETHERLINK_BENCH=1 cargo bench --features rocksdb --bench etherlink_lifecycle -- \
//!     --keep-prepopulated-context
//! ```
//!
//! A kept repository is reused if it was built with the same prepopulation sizes and holds the
//! accounts the benchmark derives; otherwise it is deleted and built again. A change to the storage
//! format is not detected, so the kept repository must then be deleted. The trace itself reads keys
//! it has deleted, so a missing fixed key is tolerated, as the kernel does.
//!
//! Hard-linked files share the operating system's page cache, so a run reusing the prepopulated
//! repository reads what earlier runs left cached. Storage access and hashing, which load nodes
//! lazily from disk, get markedly faster from one run to the next. To compare configurations,
//! discard a first run and alternate between them, or drop the page cache before each run (`sudo
//! purge` on macOS, `echo 3 | sudo tee /proc/sys/vm/drop_caches` on Linux).
//!
//! [`Registry`]: octez_riscv_durable_storage::registry::Registry
//! [`Registry::commit`]: octez_riscv_durable_storage::registry::Registry::commit
//! [`Registry::commit_async`]: octez_riscv_durable_storage::registry::Registry::commit_async
//! [`Registry::commit_partial`]: octez_riscv_durable_storage::registry::Registry::commit_partial
//! [`RepositoryConfig`]: octez_riscv_durable_storage::repo::RepositoryConfig

mod erc20_trace;
mod random;
mod registry_common;

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::time::Duration;
use std::time::Instant;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use bytes::Bytes;
use octez_riscv_data::hash::Hash;
use octez_riscv_durable_storage::collect::Suspend;
use octez_riscv_durable_storage::collect::collect_all;
use octez_riscv_durable_storage::commit::CommitId;
use octez_riscv_durable_storage::database::DirectoryManager;
use octez_riscv_durable_storage::gc_space::disk_usage;
use octez_riscv_durable_storage::key::Key;
use octez_riscv_durable_storage::registry::PendingCommit;
use octez_riscv_durable_storage::repo::RepositoryConfig;
use rand::prelude::*;
use rand::rngs::SmallRng;
use serde::Deserialize;
use serde::Serialize;

use crate::erc20_trace::Operation;
use crate::erc20_trace::SerialisedOperation;
use crate::erc20_trace::apply_operation;
use crate::erc20_trace::database_write_all;
use crate::erc20_trace::load_store_accesses;
use crate::random::generate_keys;
use crate::random::generate_random_bytes;
use crate::random::generate_random_bytes_in_range;
use crate::registry_common::Reg;
use crate::registry_common::env_usize;
use crate::registry_common::populate_registry;

/// `/base`
const BASE_DB: usize = 0;
/// `/evm/eth_accounts`
const ETH_ACCOUNTS_DB: usize = 1;
/// `/evm/world_state`
const EVM_WORLD_STATE_DB: usize = 2;
/// `/tez/tez_accounts`
const TEZ_ACCOUNTS_DB: usize = 3;
/// `/tez/world_state`
const TEZ_WORLD_STATE_DB: usize = 4;
const DATABASE_COUNT: usize = 5;
const DATABASE_NAMES: [&str; DATABASE_COUNT] = [
    "/base",
    "/evm/eth_accounts",
    "/evm/world_state",
    "/tez/tez_accounts",
    "/tez/world_state",
];
/// The databases the kernel copies into `/tmp` backups for each block, so that it can revert it.
const SAFE_ROOTS: [usize; 4] = [
    ETH_ACCOUNTS_DB,
    EVM_WORLD_STATE_DB,
    TEZ_ACCOUNTS_DB,
    TEZ_WORLD_STATE_DB,
];
/// The prepopulated databases, followed by the `/tmp` backups of [`SAFE_ROOTS`].
const REGISTRY_SIZE: usize = DATABASE_COUNT + SAFE_ROOTS.len();

/// The index of the `/tmp` backup of the safe root `database`.
fn backup(database: usize) -> usize {
    let position = SAFE_ROOTS
        .iter()
        .position(|&root| root == database)
        .expect("Only safe roots have backups");
    DATABASE_COUNT + position
}

// Default values that can be overridden by passing environment variables.
const BLOCK_COUNT: usize = 50;
const WARM_UP_BLOCKS: usize = 3;
const TRANSACTIONS_PER_BLOCK: usize = 1_000;
const COMMIT_INTERVAL_BLOCKS: usize = 1;
const CHECKOUT_INTERVAL_BLOCKS: usize = 0;
const HASH_STATE_ROOTS: bool = true;
const COMMIT_TYPE: CommitType = CommitType::Full;
const GC_INTERVAL_BLOCKS: usize = 0;
const GC_KEEP_COMMITS: usize = 1;
const ETH_ACCOUNT_COUNT: usize = 5_000_000;
const EVM_WORLD_STATE_KEYS_COUNT: usize = 100_000;
const TEZ_ACCOUNTS_KEYS_COUNT: usize = 1_000_000;
const TEZ_WORLD_STATE_KEYS_COUNT: usize = 100_000;

/// The transactions in the recorded block, from which the block's values are scaled.
const TRACE_TRANSACTIONS: usize = 205;
/// The size of a transaction hash in the block.
const TRANSACTION_HASH_SIZE: usize = 32;
/// The sender of the recorded transfer, replaced by a random account.
const TRACE_SENDER: &str = "f0affc80a5f69f4a9a3ee01a640873b6ba53e539";
/// The ERC-20 contract of the recorded transfer.
const TRACE_ERC20: &str = "12f142944da31ab85458787aaecaf5e34128619d";
/// The balance slots of the recorded transfer, replaced by those of random accounts.
const TRACE_SENDER_SLOT: &str = "53a660bc3650c8e2ac16d52c0384149d93b4a8bb3796a1b3c6a241218b21b272";
const TRACE_RECIPIENT_SLOT: &str =
    "08e00ad51b7ea136b939b8b13bad52c822c0f203c98e9e0f355bcdfe4b989af2";

/// Passed to the benchmark to keep the prepopulated repository after the run.
const KEEP_PREPOPULATED_FLAG: &str = "--keep-prepopulated-context";
/// Set to opt into running the benchmark.
const RUN_FLAG: &str = "RUN_ETHERLINK_BENCH";

/// Directories and files within `ETHERLINK_BENCH_DIR`.
const PREPOPULATED_DIR: &str = "prepopulated";
const PREPOPULATED_MANIFEST: &str = "prepopulated.json";
const RUN_DIR: &str = "run";

const MIB: usize = 1 << 20;

const ACCOUNT_INFO_SIZE: usize = 77;
const BALANCE_SIZE: usize = 32;

/// How a block commits.
#[derive(Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
enum CommitType {
    Full,
    Async,
    Partial,
}

impl CommitType {
    fn from_env(name: &str, default: Self) -> Self {
        match std::env::var(name).as_deref() {
            Ok("full") => CommitType::Full,
            Ok("async") => CommitType::Async,
            Ok("partial") => CommitType::Partial,
            Ok(_) => panic!("{name} must be full, async or partial"),
            Err(_) => default,
        }
    }
}

impl std::fmt::Display for CommitType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            CommitType::Full => "full",
            CommitType::Async => "async",
            CommitType::Partial => "partial",
        })
    }
}

fn env_f64(name: &str) -> Option<f64> {
    let value = std::env::var(name).ok()?;
    Some(
        value
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a number")),
    )
}

fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name).as_deref() {
        Ok("1" | "true") => true,
        Ok("0" | "false") => false,
        Ok(_) => panic!("{name} must be true or false"),
        Err(_) => default,
    }
}

/// The prepopulation sizes, which decide whether a kept repository can be reused.
#[derive(Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Shape {
    eth_account_count: usize,
    evm_world_state_keys_count: usize,
    tez_accounts_keys_count: usize,
    tez_world_state_keys_count: usize,
}

struct Config {
    block_count: usize,
    warm_up_blocks: usize,
    transactions_per_block: usize,
    commit_interval_blocks: usize,
    checkout_interval_blocks: usize,
    hash_state_roots: bool,
    commit_type: CommitType,
    gc_interval_blocks: usize,
    gc_keep_commits: usize,
    /// `None` to draw accounts uniformly.
    zipf_exponent: Option<f64>,
    /// How the run's repository is opened.
    repository: RepositoryConfig,
    shape: Shape,
}

impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} Ethereum accounts, {} EVM world state keys, {} Tezos accounts keys, {} Tezos \
             world state keys",
            self.eth_account_count,
            self.evm_world_state_keys_count,
            self.tez_accounts_keys_count,
            self.tez_world_state_keys_count,
        )
    }
}

impl Config {
    fn async_commits(&self) -> bool {
        self.commit_type == CommitType::Async
    }

    /// Whether blocks can wait for pending asynchronous commits before a checkout.
    fn has_flush_wait(&self) -> bool {
        self.async_commits() && self.checkout_interval_blocks > 0
    }

    fn print(&self) {
        let every = |interval: usize| match interval {
            0 => "never".to_owned(),
            interval => format!("every {interval} blocks"),
        };
        let gc = match self.gc_interval_blocks {
            0 => "off".to_owned(),
            interval => format!(
                "every {interval} blocks, keeping {} commits",
                self.gc_keep_commits
            ),
        };

        eprintln!("Configuration:");
        eprintln!(
            "  blocks                   {} (after {} warm-up)",
            self.block_count, self.warm_up_blocks
        );
        eprintln!("  transactions per block   {}", self.transactions_per_block);
        eprintln!(
            "  commit                   {}",
            every(self.commit_interval_blocks)
        );
        eprintln!(
            "  checkout                 {}",
            every(self.checkout_interval_blocks)
        );
        eprintln!("  hash state roots         {}", self.hash_state_roots);
        eprintln!("  commit type              {}", self.commit_type);
        eprintln!("  GC                       {gc}");
        eprintln!(
            "  node cache               {} MiB",
            self.repository.node_cache_capacity / MIB
        );
    }

    /// Describe how accounts are drawn.
    fn print_accounts(&self, accounts: &Accounts) {
        let description = match (self.zipf_exponent, accounts) {
            (Some(exponent), Accounts::Zipf { cdf }) => {
                let share = |count: usize| 100.0 * cdf[count.max(1) - 1] / cdf[cdf.len() - 1];
                let count = cdf.len();
                format!(
                    "Zipf, exponent {exponent} (draws of the top 0.01%, 1% and 10% of accounts: \
                     {:.1}%, {:.1}%, {:.1}%)",
                    share(count / 10_000),
                    share(count / 100),
                    share(count / 10),
                )
            }
            _ => "uniform".to_owned(),
        };
        eprintln!("  accounts                 {description}");
    }

    fn from_env() -> Self {
        let mut repository = RepositoryConfig::default();
        if std::env::var_os("NODE_CACHE_MIB").is_some() {
            repository.node_cache_capacity = env_usize("NODE_CACHE_MIB", 0) * MIB;
        }

        let config = Self {
            block_count: env_usize("BLOCK_COUNT", BLOCK_COUNT),
            warm_up_blocks: env_usize("WARM_UP_BLOCKS", WARM_UP_BLOCKS),
            transactions_per_block: env_usize("TRANSACTIONS_PER_BLOCK", TRANSACTIONS_PER_BLOCK),
            commit_interval_blocks: env_usize("COMMIT_INTERVAL_BLOCKS", COMMIT_INTERVAL_BLOCKS),
            checkout_interval_blocks: env_usize(
                "CHECKOUT_INTERVAL_BLOCKS",
                CHECKOUT_INTERVAL_BLOCKS,
            ),
            hash_state_roots: env_bool("HASH_STATE_ROOTS", HASH_STATE_ROOTS),
            commit_type: CommitType::from_env("COMMIT_TYPE", COMMIT_TYPE),
            gc_interval_blocks: env_usize("GC_INTERVAL_BLOCKS", GC_INTERVAL_BLOCKS),
            gc_keep_commits: env_usize("GC_KEEP_COMMITS", GC_KEEP_COMMITS),
            zipf_exponent: env_f64("ZIPF_EXPONENT"),
            repository,
            shape: Shape {
                eth_account_count: env_usize("ETH_ACCOUNT_COUNT", ETH_ACCOUNT_COUNT),
                evm_world_state_keys_count: env_usize(
                    "EVM_WORLD_STATE_KEYS_COUNT",
                    EVM_WORLD_STATE_KEYS_COUNT,
                ),
                tez_accounts_keys_count: env_usize(
                    "TEZ_ACCOUNTS_KEYS_COUNT",
                    TEZ_ACCOUNTS_KEYS_COUNT,
                ),
                tez_world_state_keys_count: env_usize(
                    "TEZ_WORLD_STATE_KEYS_COUNT",
                    TEZ_WORLD_STATE_KEYS_COUNT,
                ),
            },
        };
        assert!(
            config.shape.eth_account_count >= 2,
            "Transfers need at least two accounts"
        );
        assert!(
            config.transactions_per_block >= 1,
            "TRANSACTIONS_PER_BLOCK must be at least 1"
        );
        assert!(
            config.gc_keep_commits >= 1,
            "Collection must keep at least the latest commit"
        );
        let commit_interval = config.commit_interval_blocks;
        assert!(
            commit_interval >= 1,
            "COMMIT_INTERVAL_BLOCKS must be at least 1"
        );
        for (name, interval) in [
            ("CHECKOUT_INTERVAL_BLOCKS", config.checkout_interval_blocks),
            ("GC_INTERVAL_BLOCKS", config.gc_interval_blocks),
        ] {
            assert!(
                interval.is_multiple_of(commit_interval),
                "{name} must be a multiple of COMMIT_INTERVAL_BLOCKS ({commit_interval})"
            );
        }
        config
    }
}

/// A prepopulated Ethereum account.
///
/// Derived from the account's index, so any account can be picked without keeping millions of
/// keys in memory.
struct Account {
    info: Key,
    balance: Key,
}

impl Account {
    fn new(index: usize) -> Self {
        let mut rng = SmallRng::seed_from_u64(index as u64);
        let mut address = [0u8; 20];
        let mut slot = [0u8; 32];
        rng.fill(&mut address);
        rng.fill(&mut slot);

        Account {
            info: key(&format!("/{}/info", hex::encode(address))),
            balance: key(&format!("/{TRACE_ERC20}/storage/{}", hex::encode(slot))),
        }
    }
}

/// The means over the measured blocks of a run, as written to `JSON_OUT`.
#[derive(Serialize)]
struct Summary {
    transactions_per_block: usize,
    zipf_exponent: Option<f64>,
    commit_type: CommitType,
    blocks: usize,
    storage_access_critical_ms: f64,
    storage_access_catch_up_ms: f64,
    hashing_ms: f64,
    /// `None` if no measured block commits.
    commit_ms: Option<f64>,
    end_of_block_ms: f64,
    block_ms: f64,
    transactions_per_second: f64,
}

/// The mean of `samples` in milliseconds, if there are any.
fn mean_millis(samples: impl Iterator<Item = Duration>) -> Option<f64> {
    let (count, total) = samples.fold((0u32, Duration::ZERO), |(count, total), sample| {
        (count + 1, total + sample)
    });
    (count > 0).then(|| millis(total / count))
}

fn print_stats(name: &str, samples: impl Iterator<Item = Duration>) {
    let mut samples: Vec<Duration> = samples.collect();
    samples.sort();

    let Some(&max) = samples.last() else {
        return;
    };
    let mean = samples.iter().sum::<Duration>() / samples.len() as u32;
    let percentile = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];

    eprintln!(
        "  {name:<36} mean {:>10.2} ms, median {:>10.2} ms, p95 {:>10.2} ms, min {:>10.2} ms, \
         max {:>10.2} ms",
        millis(mean),
        millis(percentile(0.5)),
        millis(percentile(0.95)),
        millis(samples[0]),
        millis(max),
    );
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn mib(bytes: i64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn key(path: &str) -> Key {
    Key::new(path.as_bytes()).expect("The path should be a valid key")
}

/// Where the key of a replayed step comes from.
enum KeyTemplate {
    Fixed(Key),
    SenderInfo,
    SenderBalance,
    RecipientBalance,
    /// `{prefix}{block number}{suffix}`
    PerBlock {
        prefix: &'static str,
        suffix: String,
    },
}

#[derive(Clone, Copy)]
enum Access {
    Delete,
    Exists,
    Read(usize),
    ValueLength,
    Write(usize),
}

impl Access {
    fn operation(self, key: Key) -> Operation {
        match self {
            Access::Delete => Operation::Delete { key },
            Access::Exists => Operation::Exists { key },
            Access::Read(size) => Operation::Read { key, size },
            Access::ValueLength => Operation::ValueLength { key },
            Access::Write(size) => Operation::Write { key, size },
        }
    }
}

/// A trace operation mapped onto a database of the registry.
struct Step {
    database: usize,
    key: KeyTemplate,
    access: Access,
    growth: Growth,
}

/// How the accessed value grows with the transactions in the block.
#[derive(Clone, Copy)]
enum Growth {
    None,
    Proportional,
    /// By a transaction hash for each, after a fixed header.
    TransactionHashes,
}

impl Growth {
    /// Scale `size`, recorded for [`TRACE_TRANSACTIONS`] transactions, to `transactions`.
    fn scale(self, size: usize, transactions: usize) -> usize {
        match self {
            Growth::None => size,
            Growth::Proportional => (size * transactions).div_ceil(TRACE_TRANSACTIONS),
            Growth::TransactionHashes => {
                size - TRANSACTION_HASH_SIZE * TRACE_TRANSACTIONS
                    + TRANSACTION_HASH_SIZE * transactions
            }
        }
    }
}

impl Step {
    /// Map a recorded operation from the trace's single-tree layout onto the registry.
    ///
    /// The trace runs each block against the `/tmp` copies; those accesses are mapped onto the
    /// originals.
    ///
    /// Returns `None` for operations with no counterpart: the copy into `/tmp` (which the block
    /// makes itself), the trace's own hash (replaced by `HASH_STATE_ROOTS`), and the code
    /// reference count writes (which the kernel only makes on deployment).
    fn from_trace(operation: SerialisedOperation) -> Option<Self> {
        let (key, access) = match Operation::from(operation) {
            Operation::Clone | Operation::Hash => return None,
            Operation::Delete { key } => (key, Access::Delete),
            Operation::Exists { key } => (key, Access::Exists),
            Operation::Read { key, size } => (key, Access::Read(size)),
            Operation::ValueLength { key } => (key, Access::ValueLength),
            Operation::Write { key, size } => (key, Access::Write(size)),
        };
        let path = std::str::from_utf8(key.as_ref()).expect("Trace paths should be UTF-8");
        let growth = match path.strip_prefix("/tmp").unwrap_or(path) {
            "/evm/blueprints/0/0"
            | "/evm/world_state/blocks/current/transactions_receipts"
            | "/evm/world_state/blocks/current/transactions_objects" => Growth::Proportional,
            "/evm/world_state/blocks/current/block" => Growth::TransactionHashes,
            _ => Growth::None,
        };

        let world_state = path
            .strip_prefix("/tmp")
            .unwrap_or(path)
            .strip_prefix("/evm/world_state");

        let (database, key) = if let Some(rest) = world_state {
            if let Some(account) = rest.strip_prefix("/eth_accounts") {
                let template = if account == format!("/{TRACE_SENDER}/info") {
                    KeyTemplate::SenderInfo
                } else if account.ends_with(TRACE_SENDER_SLOT) {
                    KeyTemplate::SenderBalance
                } else if account.ends_with(TRACE_RECIPIENT_SLOT) {
                    KeyTemplate::RecipientBalance
                } else {
                    KeyTemplate::Fixed(self::key(account))
                };
                (ETH_ACCOUNTS_DB, template)
            } else if rest.starts_with("/eth_codes") {
                if rest.ends_with("/ref_count") && matches!(access, Access::Write(_)) {
                    return None;
                }
                (ETH_ACCOUNTS_DB, KeyTemplate::Fixed(self::key(rest)))
            } else if rest == "/indexes/blocks/0" {
                let template = KeyTemplate::PerBlock {
                    prefix: "/blocks/indexes/",
                    suffix: String::new(),
                };
                (EVM_WORLD_STATE_DB, template)
            } else {
                (EVM_WORLD_STATE_DB, KeyTemplate::Fixed(self::key(rest)))
            }
        } else if let Some(rest) = path.strip_prefix("/evm") {
            let template = match rest.strip_prefix("/blueprints/0") {
                Some(suffix) => KeyTemplate::PerBlock {
                    prefix: "/blueprints/",
                    suffix: suffix.to_owned(),
                },
                None => KeyTemplate::Fixed(self::key(rest)),
            };
            (BASE_DB, template)
        } else {
            (BASE_DB, KeyTemplate::Fixed(key))
        };

        Some(Step {
            database,
            key,
            access,
            growth,
        })
    }
}

fn steps(operations: Vec<SerialisedOperation>) -> Vec<Step> {
    operations
        .into_iter()
        .filter_map(Step::from_trace)
        .collect()
}

/// The mapped trace, and the data needed to replay it.
struct Workload {
    setup: Vec<Step>,
    transaction: Vec<Step>,
    block_creation: Vec<Step>,
    read_max_size: usize,
    random_data: Vec<u8>,
}

impl Workload {
    fn new(rng: &mut impl Rng, transactions_per_block: usize) -> Self {
        let store_accesses = load_store_accesses();
        let mut setup = steps(store_accesses.setup);
        let transaction = steps(store_accesses.transaction);
        let mut block_creation = steps(store_accesses.block_creation);

        for step in setup.iter_mut().chain(&mut block_creation) {
            let scale = |size| step.growth.scale(size, transactions_per_block);
            step.access = match step.access {
                Access::Read(size) => Access::Read(scale(size)),
                Access::Write(size) => Access::Write(scale(size)),
                access => access,
            };
        }

        let (read_max_size, write_max_size) = setup
            .iter()
            .chain(&transaction)
            .chain(&block_creation)
            .fold((0, 0), |(read, write), step| match step.access {
                Access::Read(size) => (read.max(size), write),
                Access::Write(size) => (read, write.max(size)),
                _ => (read, write),
            });

        Workload {
            setup,
            transaction,
            block_creation,
            read_max_size,
            random_data: generate_random_bytes(rng, write_max_size),
        }
    }

    /// The fixed keys the trace reads, per database, with the largest size read from each.
    ///
    /// These are written up front so that the reads find values. Per-transaction keys are covered
    /// by the prepopulated accounts, and per-block keys are written before they are read.
    fn read_keys(&self) -> Vec<HashMap<Key, usize>> {
        let mut reads = vec![HashMap::new(); DATABASE_COUNT];
        for step in self
            .setup
            .iter()
            .chain(&self.transaction)
            .chain(&self.block_creation)
        {
            if let (KeyTemplate::Fixed(key), Access::Read(size)) = (&step.key, step.access) {
                let entry = reads[step.database].entry(key.clone()).or_insert(0);
                *entry = (*entry).max(size);
            }
        }
        reads
    }
}

/// Build the five-database registry the benchmark starts from.
fn populate(repo: &DirectoryManager, config: &Config, workload: &Workload) -> Manifest {
    let reads = workload.read_keys();
    let mut rng = rand::rng();

    let (_, key_counts, commit_id) = populate_registry(repo, DATABASE_COUNT, |index, database| {
        let filler_keys_count = match index {
            EVM_WORLD_STATE_DB => config.shape.evm_world_state_keys_count,
            TEZ_ACCOUNTS_DB => config.shape.tez_accounts_keys_count,
            TEZ_WORLD_STATE_DB => config.shape.tez_world_state_keys_count,
            _ => 0,
        };
        for key in generate_keys(&mut rng, filler_keys_count) {
            let value = Bytes::from(generate_random_bytes_in_range(&mut rng, 1..32));
            database.set(key, value).ok();
        }

        let mut account_keys_count = 0;
        if index == ETH_ACCOUNTS_DB {
            account_keys_count = 2 * config.shape.eth_account_count;
            for account in (0..config.shape.eth_account_count).map(Account::new) {
                let info = Bytes::from(generate_random_bytes(&mut rng, ACCOUNT_INFO_SIZE));
                let balance = Bytes::from(generate_random_bytes(&mut rng, BALANCE_SIZE));
                database
                    .set(account.info, info)
                    .expect("Writing an account should succeed");
                database
                    .set(account.balance, balance)
                    .expect("Writing a balance should succeed");
            }
        }

        for (key, &size) in &reads[index] {
            let value = generate_random_bytes(&mut rng, size);
            database_write_all(database, key.clone(), &value)
                .expect("Writing a read value should succeed");
        }

        filler_keys_count + account_keys_count + reads[index].len()
    });

    Manifest {
        format: STORAGE_FORMAT,
        shape: config.shape,
        commit_id,
        key_counts,
    }
}

/// The storage format of the prepopulated repository, bumped when an older one cannot be read.
const STORAGE_FORMAT: u32 = 1;

/// Describes the prepopulated repository kept in `ETHERLINK_BENCH_DIR`.
#[derive(Serialize, Deserialize)]
struct Manifest {
    #[serde(default)]
    format: u32,
    shape: Shape,
    commit_id: CommitId,
    key_counts: Vec<usize>,
}

/// Return the prepopulated repository's manifest, building the repository first unless one with
/// the configured shape is already in `bench_dir`.
fn prepopulated(bench_dir: &Path, config: &Config, workload: &Workload) -> Manifest {
    let manifest_path = bench_dir.join(PREPOPULATED_MANIFEST);
    let repo_dir = bench_dir.join(PREPOPULATED_DIR);

    let existing = std::fs::File::open(&manifest_path)
        .ok()
        .and_then(|file| serde_json::from_reader::<_, Manifest>(file).ok());
    let shape = config.shape;
    let reason = match existing {
        Some(manifest) if manifest.format != STORAGE_FORMAT => {
            Some("it was built with an older storage format".to_owned())
        }
        Some(manifest) if manifest.shape == shape && repo_dir.exists() => {
            eprintln!(
                "Reusing the prepopulated repository at {}.",
                repo_dir.display()
            );
            if !env_bool("PAGE_CACHE_DROPPED", false) {
                eprintln!(
                    "Warning: earlier runs may have left it in the page cache, which speeds up \
                     storage access and hashing. Discard a first run, or drop the page cache, \
                     before comparing runs."
                );
            }
            return manifest;
        }
        Some(manifest) if manifest.shape != shape => Some(format!(
            "it was built with {}, but {shape} were requested",
            manifest.shape
        )),
        Some(_) => Some("its manifest names a repository that is missing".to_owned()),
        None if repo_dir.exists() || manifest_path.exists() => Some(
            "it has no readable manifest, so it may be left from an interrupted run".to_owned(),
        ),
        None => None,
    };

    if let Some(reason) = reason {
        eprintln!(
            "Deleting the prepopulated repository at {}: {reason}.",
            repo_dir.display()
        );
    }

    build_prepopulated(bench_dir, config, workload)
}

/// Build the prepopulated repository in `bench_dir`, replacing any that is there.
fn build_prepopulated(bench_dir: &Path, config: &Config, workload: &Workload) -> Manifest {
    let manifest_path = bench_dir.join(PREPOPULATED_MANIFEST);
    let repo_dir = bench_dir.join(PREPOPULATED_DIR);

    // The manifest goes first, so that an interruption leaves no manifest naming a partial repository.
    remove_file(&manifest_path);
    remove_dir(&repo_dir);

    let repo = DirectoryManager::new(&repo_dir).expect("Failed to create directory manager");
    let manifest = populate(&repo, config, workload);

    let file = std::fs::File::create(&manifest_path).expect("Creating the manifest should succeed");
    serde_json::to_writer_pretty(file, &manifest).expect("Writing the manifest should succeed");

    manifest
}

/// Build the run's repository from the prepopulated one, and check its registry out.
fn open_run(bench_dir: &BenchDir, config: &Config, manifest: &Manifest) -> (DirectoryManager, Reg) {
    let run_dir = bench_dir.run();
    build_run_repo(&bench_dir.path.join(PREPOPULATED_DIR), &run_dir);
    let repo = DirectoryManager::with_config(&run_dir, config.repository)
        .expect("Failed to create directory manager");
    let registry = Reg::checkout(repo.clone(), manifest.commit_id)
        .expect("Checking out the prepopulated commit should succeed");
    (repo, registry)
}

/// Build the run's repository at `run_dir` from the prepopulated one at `prepopulated_dir`.
///
/// The Merkle store is checkpointed, and the published database commits - which are never modified
/// in place - are hard-linked, so this costs next to nothing and leaves the prepopulated repository
/// as it was.
fn build_run_repo(prepopulated_dir: &Path, run_dir: &Path) {
    let prepopulated = DirectoryManager::new(prepopulated_dir)
        .expect("Failed to open the prepopulated repository");

    std::fs::create_dir_all(run_dir).expect("Creating the run directory should succeed");
    prepopulated
        .merkle_store()
        .checkpoint(&DirectoryManager::merkle_dir_in(run_dir))
        .expect("Checkpointing the Merkle store should succeed");

    for dir in [
        Path::new("databases").join("commits"),
        PathBuf::from("registries"),
    ] {
        link_tree(&prepopulated_dir.join(&dir), &run_dir.join(&dir));
    }
}

/// Copy the tree at `from` to `to`, hard-linking RocksDB's immutable table and blob files and
/// copying the rest, which RocksDB may rewrite.
fn link_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("Creating a directory should succeed");
    for entry in std::fs::read_dir(from).expect("Reading a directory should succeed") {
        let entry = entry.expect("Reading a directory entry should succeed");
        let (source, target) = (entry.path(), to.join(entry.file_name()));

        let is_dir = entry
            .file_type()
            .expect("Reading a file type should succeed")
            .is_dir();
        if is_dir {
            link_tree(&source, &target);
        } else if matches!(
            source.extension().and_then(|extension| extension.to_str()),
            Some("sst" | "blob")
        ) {
            std::fs::hard_link(&source, &target).expect("Hard-linking a file should succeed");
        } else {
            std::fs::copy(&source, &target).expect("Copying a file should succeed");
        }
    }
}

/// How the accounts of transfers are drawn, by index.
enum Accounts {
    Uniform {
        count: usize,
    },
    /// The cumulative weights of the accounts, `1 / rank^exponent` for the account of index
    /// `rank - 1`.
    Zipf {
        cdf: Vec<f64>,
    },
}

impl Accounts {
    fn new(config: &Config) -> Self {
        let count = config.shape.eth_account_count;
        match config.zipf_exponent {
            None => Accounts::Uniform { count },
            Some(exponent) => {
                assert!(exponent >= 0.0, "ZIPF_EXPONENT must not be negative");
                let mut total = 0.0;
                let cdf = (1..=count)
                    .map(|rank| {
                        total += (rank as f64).powf(-exponent);
                        total
                    })
                    .collect();
                Accounts::Zipf { cdf }
            }
        }
    }

    fn draw(&self, rng: &mut impl Rng) -> usize {
        match self {
            Accounts::Uniform { count } => rng.random_range(0..*count),
            Accounts::Zipf { cdf } => {
                let point = rng.random::<f64>() * cdf[cdf.len() - 1];
                cdf.partition_point(|&weight| weight <= point)
                    .min(cdf.len() - 1)
            }
        }
    }

    /// Draw a sender and a distinct recipient.
    fn draw_transfer(&self, rng: &mut impl Rng) -> Transfer {
        let sender = self.draw(rng);
        let recipient = loop {
            let recipient = self.draw(rng);
            if recipient != sender {
                break recipient;
            }
        };
        Transfer {
            sender: Account::new(sender),
            recipient: Account::new(recipient),
        }
    }
}

/// The keys of the transfer being replayed.
struct Transfer {
    sender: Account,
    recipient: Account,
}

/// Capacities, in entries per database, of the simulated value caches.
const SIMULATED_CACHE_ENTRIES: [usize; 4] = [1_000, 10_000, 100_000, 1_000_000];

/// The names of the phases of the critical part of storage access.
const PHASES: [&str; 5] = [
    "setup",
    "copies",
    "transactions",
    "block creation",
    "clears",
];

/// A least-recently-used set of keys.
#[derive(Default)]
struct LruKeys {
    stamps: HashMap<Key, u64>,
    order: BTreeMap<u64, Key>,
    clock: u64,
}

impl LruKeys {
    /// Touch `key`, returning whether it was held, and evict down to `capacity`.
    fn touch(&mut self, key: &Key, capacity: usize) -> bool {
        self.clock += 1;
        let held = match self.stamps.insert(key.clone(), self.clock) {
            Some(stamp) => {
                self.order.remove(&stamp);
                true
            }
            None => false,
        };
        self.order.insert(self.clock, key.clone());
        while self.stamps.len() > capacity {
            let (_, evicted) = self
                .order
                .pop_first()
                .expect("The order should hold every key");
            self.stamps.remove(&evicted);
        }
        held
    }
}

/// A count of accesses and the time they took.
#[derive(Clone, Copy, Default)]
struct Tally {
    count: u64,
    time: Duration,
}

impl Tally {
    fn add(&mut self, elapsed: Duration) {
        self.count += 1;
        self.time += elapsed;
    }
}

/// Where the critical part of storage access goes, and what a cache of values in front of each
/// database would have served. Collected if `ACCESS_STATS` is set.
#[derive(Default)]
struct AccessStats {
    enabled: bool,
    /// Whether the current block is a measured one.
    recording: bool,
    blocks: u32,
    /// Keys read or written in the current block, per database.
    in_block: Vec<HashSet<Key>>,
    /// Keys read or written in any block, per database.
    ever: Vec<HashSet<Key>>,
    /// Per database, the last keys read or written, for each of [`SIMULATED_CACHE_ENTRIES`].
    lru: Vec<[LruKeys; 4]>,
    /// By database, access, kind of key and when the key was last touched.
    rows: BTreeMap<(usize, &'static str, &'static str, &'static str), Tally>,
    /// Lookups of keys held, for each of [`SIMULATED_CACHE_ENTRIES`].
    lru_hits: [Tally; 4],
    /// The time of each of [`PHASES`].
    phases: [Duration; 5],
    /// The time of the copy of each of [`SAFE_ROOTS`].
    copies: [Duration; 4],
}

impl AccessStats {
    fn new() -> Self {
        AccessStats {
            enabled: env_bool("ACCESS_STATS", false),
            in_block: vec![HashSet::new(); REGISTRY_SIZE],
            ever: vec![HashSet::new(); REGISTRY_SIZE],
            lru: (0..REGISTRY_SIZE).map(|_| Default::default()).collect(),
            ..Default::default()
        }
    }

    fn start_block(&mut self, measured: bool) {
        self.recording = measured;
        if measured {
            self.blocks += 1;
        }
        for keys in &mut self.in_block {
            keys.clear();
        }
    }

    /// Record an access of `key` that took `elapsed`.
    fn record(&mut self, step: &Step, key: &Key, elapsed: Duration) {
        let database = step.database;
        let (access, lookup) = match step.access {
            Access::Read(_) => ("read", true),
            Access::Exists => ("exists", true),
            Access::ValueLength => ("length", true),
            Access::Write(_) => ("write", false),
            Access::Delete => ("delete", false),
        };
        let kind = match step.key {
            KeyTemplate::Fixed(_) => "fixed",
            KeyTemplate::SenderInfo => "sender info",
            KeyTemplate::SenderBalance => "sender balance",
            KeyTemplate::RecipientBalance => "recipient balance",
            KeyTemplate::PerBlock { .. } => "per block",
        };
        let touched = if !self.in_block[database].insert(key.clone()) {
            "this block"
        } else if self.ever[database].contains(key) {
            "earlier block"
        } else {
            "never"
        };
        self.ever[database].insert(key.clone());

        for (index, capacity) in SIMULATED_CACHE_ENTRIES.into_iter().enumerate() {
            let held = self.lru[database][index].touch(key, capacity);
            if held && lookup && self.recording {
                self.lru_hits[index].add(elapsed);
            }
        }

        if self.recording {
            let touched = if lookup { touched } else { "-" };
            self.rows
                .entry((database, access, kind, touched))
                .or_default()
                .add(elapsed);
        }
    }

    fn print(&self) {
        if !self.enabled || self.blocks == 0 {
            return;
        }
        let blocks = f64::from(self.blocks);
        let per_block = |tally: Tally| {
            (
                tally.count as f64 / blocks,
                millis(tally.time) / blocks,
                tally.time.as_secs_f64() * 1e6 / tally.count as f64,
            )
        };

        eprintln!("Accesses per measured block:");
        eprintln!(
            "  {:<18} {:<7} {:<17} {:<13} {:>9} {:>10} {:>9}",
            "database", "access", "key", "last touched", "count", "ms", "mean us"
        );
        let mut totals: BTreeMap<(&str, &str), Tally> = BTreeMap::new();
        for (&(database, access, kind, touched), &tally) in &self.rows {
            let (count, time, mean) = per_block(tally);
            let name = DATABASE_NAMES[database];
            eprintln!(
                "  {name:<18} {access:<7} {kind:<17} {touched:<13} {count:>9.1} {time:>10.3} \
                 {mean:>9.2}"
            );

            let class = match access {
                "write" | "delete" => "modifications",
                _ => "lookups",
            };
            let total = totals.entry((class, touched)).or_default();
            total.count += tally.count;
            total.time += tally.time;
        }

        eprintln!("Totals per measured block:");
        for ((class, touched), tally) in totals {
            let (count, time, mean) = per_block(tally);
            eprintln!("  {class:<13} {touched:<13} {count:>9.1} {time:>10.3} ms {mean:>9.2} us");
        }

        eprintln!(
            "Lookups per measured block of keys among the last read or written in their database:"
        );
        for (capacity, tally) in SIMULATED_CACHE_ENTRIES.into_iter().zip(self.lru_hits) {
            let (count, time, _) = per_block(tally);
            eprintln!("  last {capacity:>9} keys {count:>9.1} {time:>10.3} ms");
        }

        eprintln!("Phases of the critical part per measured block:");
        for (name, time) in PHASES.into_iter().zip(self.phases) {
            eprintln!("  {name:<27} {:>10.3} ms", millis(time) / blocks);
        }
        for (root, time) in SAFE_ROOTS.into_iter().zip(self.copies) {
            let name = DATABASE_NAMES[root];
            eprintln!("  copy of {name:<19} {:>10.3} ms", millis(time) / blocks);
        }

        let distinct: Vec<String> = self
            .ever
            .iter()
            .zip(DATABASE_NAMES)
            .map(|(keys, name)| format!("{name} {}", keys.len()))
            .collect();
        eprintln!(
            "Distinct keys touched over the run: {}",
            distinct.join(", ")
        );
    }
}

/// The chain of blocks being run.
struct Chain<'a> {
    config: &'a Config,
    workload: &'a Workload,
    read_buffer: Vec<u8>,
    repo: DirectoryManager,
    repo_dir: &'a Path,
    registry: Reg,
    /// Merkle and partial commits, most recent last, trimmed to `GC_KEEP_COMMITS` whenever garbage
    /// is collected.
    recent_commits: VecDeque<CommitId>,
    /// What checkouts start from.
    last_merkle_commit: CommitId,
    /// Whether the chain has made a commit of its own.
    has_committed: bool,
    /// Makes partial commit ids unique to the run.
    partial_salt: u128,
    /// The Merkle commits started under `COMMIT_TYPE=async` and not yet collected, oldest first.
    pending: VecDeque<PendingCommit>,
    /// The committed state's size on disk, as last measured.
    last_committed_size: u64,
    /// Waiting for the pending commits at the end of the run.
    final_flush_wait: Duration,
    block_number: usize,
    blocks_since_checkout: usize,
    rng: ThreadRng,
    accounts: Accounts,
    /// The timed parts of the measured blocks.
    times: Vec<BlockTimes>,
    /// The Merkle store's block cache data hits and misses when last printed.
    last_cache: (u64, u64),
    /// The checkouts before the measured blocks.
    checkout_times: Vec<Duration>,
    /// The collections after the measured blocks.
    gc_times: Vec<GcTimes>,
    access_stats: AccessStats,
}

/// The timed parts of a block.
struct BlockTimes {
    /// The critical part of storage access: replaying the block, copying the safe roots into their
    /// backups and clearing those.
    storage_access: Duration,
    /// Waiting for the pending asynchronous commits before a checkout.
    flush_wait: Duration,
    /// The catch-up part of storage access: waiting for the accounts keyspaces' Merkle trees to
    /// apply the block's writes, before hashing.
    merkle_catch_up: Duration,
    /// The accounts keyspaces, if their state roots are hashed.
    hashing: Duration,
    /// `None` if the block does not commit.
    commit: Option<Duration>,
}

/// The timed parts of a garbage collection.
struct GcTimes {
    collect: Duration,
    compact: Duration,
}

impl BlockTimes {
    /// The hashing and the commit.
    fn end(&self) -> Duration {
        self.hashing + self.commit.unwrap_or_default()
    }

    fn block(&self) -> Duration {
        self.storage_access + self.merkle_catch_up + self.flush_wait + self.end()
    }
}

impl Chain<'_> {
    /// Run one block, recording its timed parts if it is `measured`.
    fn run_block(&mut self, measured: bool) {
        // Warm-up and measured blocks are each numbered from 1.
        let label = if measured {
            format!(
                "block {}",
                self.block_number + 1 - self.config.warm_up_blocks
            )
        } else {
            format!("warm-up block {}", self.block_number + 1)
        };

        let mut flush_wait = Duration::ZERO;
        let interval = self.config.checkout_interval_blocks;
        if interval > 0 && self.blocks_since_checkout >= interval {
            flush_wait = self.resolve_pending();
            let start = Instant::now();
            let registry = Reg::checkout(self.repo.clone(), self.last_merkle_commit)
                .expect("Checking out the last Merkle commit should succeed");
            let checkout_time = start.elapsed();
            self.registry = registry;
            self.blocks_since_checkout = 0;

            eprintln!("checkout before {label}: {:.2} ms", millis(checkout_time));
            if measured {
                self.checkout_times.push(checkout_time);
            }
        }

        let commits = (self.block_number + 1).is_multiple_of(self.config.commit_interval_blocks);
        // An asynchronous commit is measured before it starts and before storage access, while the
        // Merkle workers are idle, and only when no earlier commit is in flight, so that measuring
        // overlaps no flush.
        let sizes_before = if commits && self.config.async_commits() {
            self.collect_finished();
            self.pending
                .is_empty()
                .then(|| (self.committed_size(), self.disk_usage(self.repo_dir)))
        } else {
            None
        };

        let workload = self.workload;
        let transfers: Vec<Transfer> = (0..self.config.transactions_per_block)
            .map(|_| self.accounts.draw_transfer(&mut self.rng))
            .collect();
        self.access_stats.start_block(measured);
        let start = Instant::now();
        self.replay(&workload.setup, None);
        let after_setup = start.elapsed();
        // The kernel copies the safe roots at the end of the setup, where the trace has its copy.
        for (index, root) in SAFE_ROOTS.into_iter().enumerate() {
            let copy_start = Instant::now();
            self.registry
                .copy_database(root, backup(root))
                .expect("Copying a safe root should succeed");
            if measured {
                self.access_stats.copies[index] += copy_start.elapsed();
            }
        }
        let after_copies = start.elapsed();
        for transfer in &transfers {
            self.replay(&workload.transaction, Some(transfer));
        }
        let after_transactions = start.elapsed();
        self.replay(&workload.block_creation, None);
        let after_block_creation = start.elapsed();
        for root in SAFE_ROOTS {
            self.registry
                .clear_database(backup(root))
                .expect("Clearing a backup should succeed");
        }
        let storage_access = start.elapsed();

        if measured {
            let ends = [
                after_setup,
                after_copies,
                after_transactions,
                after_block_creation,
                storage_access,
            ];
            let mut last = Duration::ZERO;
            for (phase, end) in self.access_stats.phases.iter_mut().zip(ends) {
                *phase += end - last;
                last = end;
            }
        }

        self.collect_finished();

        let start = Instant::now();
        if self.config.hash_state_roots {
            for index in [ETH_ACCOUNTS_DB, TEZ_ACCOUNTS_DB] {
                self.registry
                    .database(index)
                    .expect("The database index should be valid")
                    .wait_for_merkle()
                    .expect("Waiting for the Merkle tree should succeed");
            }
        }
        let merkle_catch_up = start.elapsed();

        let start = Instant::now();
        if self.config.hash_state_roots {
            for index in [ETH_ACCOUNTS_DB, TEZ_ACCOUNTS_DB] {
                black_box(
                    self.registry
                        .database(index)
                        .expect("The database index should be valid")
                        .hash()
                        .expect("Hashing should succeed"),
                );
            }
        }
        let hashing = start.elapsed();

        let kind = match self.config.commit_type {
            CommitType::Partial if !self.has_committed => CommitType::Full,
            commit_type => commit_type,
        };
        let commit = commits.then(|| {
            let start = Instant::now();
            match kind {
                CommitType::Async => {
                    let pending = self
                        .registry
                        .commit_async()
                        .expect("Starting a commit should succeed");
                    self.pending.push_back(pending);
                }
                CommitType::Full => {
                    let commit_id = self.registry.commit().expect("Committing should succeed");
                    self.recent_commits.push_back(commit_id);
                    self.last_merkle_commit = commit_id;
                }
                CommitType::Partial => {
                    let commit_id = self.partial_id();
                    self.registry
                        .commit_partial(commit_id)
                        .expect("Committing partially should succeed");
                    self.recent_commits.push_back(commit_id);
                }
            }
            self.has_committed = true;
            start.elapsed()
        });
        let times = BlockTimes {
            storage_access,
            flush_wait,
            merkle_catch_up,
            hashing,
            commit,
        };

        self.block_number += 1;
        self.blocks_since_checkout += 1;

        let flush_wait = if self.config.has_flush_wait() {
            format!("flush wait {:.2} ms, ", millis(times.flush_wait))
        } else {
            String::new()
        };
        // A synchronous commit is measured after it completes, which leaves the Merkle workers idle.
        let commit = match times.commit {
            Some(commit) => {
                let commit_label = match kind {
                    CommitType::Full | CommitType::Async => "commit",
                    CommitType::Partial => "partial commit",
                };
                let sizes = if self.config.async_commits() {
                    sizes_before
                } else {
                    Some((self.committed_size(), self.disk_usage(self.repo_dir)))
                };
                match sizes {
                    Some((size, total)) => {
                        let growth = size as i64 - self.last_committed_size as i64;
                        self.last_committed_size = size;
                        let growth_label = if self.config.async_commits() {
                            format!("{} pending, committed state", self.pending.len())
                        } else {
                            "commit".to_owned()
                        };
                        format!(
                            "{commit_label} {:.2} ms), {growth_label} {:+.2} MiB, committed \
                             {:.2} MiB, working {:.2} MiB",
                            millis(commit),
                            mib(growth),
                            mib(size as i64),
                            mib(total as i64 - size as i64),
                        )
                    }
                    None => format!(
                        "{commit_label} {:.2} ms), {} pending, sizes not measured",
                        millis(commit),
                        self.pending.len(),
                    ),
                }
            }
            None => "no commit)".to_owned(),
        };
        let summary = format!(
            "{label}: {:.2} ms (storage access - critical {:.2} ms, {flush_wait}storage access - catch-up {:.2} ms, \
             hashing {:.2} ms, {commit}",
            millis(times.block()),
            millis(times.storage_access),
            millis(times.merkle_catch_up),
            millis(times.hashing),
        );

        eprintln!("{summary}");
        if measured {
            self.times.push(times);
        }
        if env_bool("MERKLE_STATS", false) {
            self.print_merkle_stats();
        }

        let interval = self.config.gc_interval_blocks;
        if interval > 0 && self.block_number.is_multiple_of(interval) {
            let (description, gc_times) = self.collect_garbage();
            eprintln!("GC after {label}: {description}");
            if measured {
                self.gc_times.push(gc_times);
            }
        }
    }

    /// Print what the Merkle workers did since the last call.
    fn print_merkle_stats(&mut self) {
        for index in 0..REGISTRY_SIZE {
            let stats = self
                .registry
                .database(index)
                .expect("The database index should be valid")
                .take_merkle_stats();
            if stats.commands == 0 {
                continue;
            }
            let name = DATABASE_NAMES
                .get(index)
                .map_or_else(|| format!("backup {index}"), |name| (*name).to_owned());
            eprintln!(
                "    {name:<22} commands {:>7}, node loads {:>7} in {:>8.2} ms, apply {:>8.2} ms, \
                 warm {:>7} keys in {:>8.2} ms, queue depth mean {:>8.0} max {:>7}",
                stats.commands,
                stats.node_loads,
                stats.node_load_nanos as f64 / 1e6,
                stats.apply_nanos as f64 / 1e6,
                stats.warm_keys,
                stats.warm_nanos as f64 / 1e6,
                stats.depth_sum as f64 / stats.commands as f64,
                stats.depth_max,
            );
        }

        let histogram = octez_riscv_durable_storage::merkle_stats::take_histogram();
        let total: u64 = histogram.iter().map(|(_, count)| count).sum();
        if total > 0 {
            let quantile = |q: f64| {
                let mut seen = 0;
                for (bound, count) in &histogram {
                    seen += count;
                    if seen as f64 >= q * total as f64 {
                        return *bound as f64 / 1e3;
                    }
                }
                0.0
            };
            let buckets: Vec<String> = histogram
                .iter()
                .map(|(bound, count)| format!("{:.0}us:{count}", *bound as f64 / 1e3))
                .collect();
            eprintln!(
                "    node loads {total}: p50 >= {:.1} us, p90 >= {:.1} us, p99 >= {:.1} us [{}]",
                quantile(0.5),
                quantile(0.9),
                quantile(0.99),
                buckets.join(" "),
            );
        }

        if let Some(statistics) = self.repo.merkle_store().statistics() {
            let ticker = |name: &str| {
                statistics
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix(name)?
                            .strip_prefix(" COUNT : ")?
                            .parse()
                            .ok()
                    })
                    .unwrap_or(0u64)
            };
            let hit = ticker("rocksdb.block.cache.data.hit");
            let miss = ticker("rocksdb.block.cache.data.miss");
            let (last_hit, last_miss) = self.last_cache;
            self.last_cache = (hit, miss);
            eprintln!(
                "    node block cache: hits {}, misses {}",
                hit - last_hit,
                miss - last_miss
            );
        }
    }

    /// Print the histograms of the Merkle store and of the Ethereum accounts' values, for those
    /// that collect statistics.
    fn print_rocksdb_histograms(&self) {
        let print = |title: &str, statistics: Option<String>, names: &[&str]| {
            let Some(statistics) = statistics else {
                return;
            };
            eprintln!("{title}:");
            for name in names {
                if let Some(line) = statistics.lines().find(|line| line.starts_with(name)) {
                    eprintln!("  {line}");
                }
            }
        };

        print(
            "Merkle store",
            self.repo.merkle_store().statistics(),
            &[
                "rocksdb.db.get.micros",
                "rocksdb.read.block.get.micros",
                "rocksdb.sst.read.micros",
                "rocksdb.bytes.per.read",
            ],
        );
        print(
            &format!("Values of {}", DATABASE_NAMES[ETH_ACCOUNTS_DB]),
            self.registry
                .database(ETH_ACCOUNTS_DB)
                .expect("The database index should be valid")
                .value_statistics(),
            &[
                "rocksdb.db.get.micros",
                "rocksdb.db.write.micros",
                "rocksdb.read.block.get.micros",
                "rocksdb.block.cache.data.hit",
                "rocksdb.block.cache.data.miss",
                "rocksdb.memtable.hit",
                "rocksdb.memtable.miss",
            ],
        );
    }

    /// Print statistics of the timed parts of every measured block run so far.
    fn print_summary(&self) {
        eprintln!("Timed parts of {} measured blocks:", self.times.len());

        print_stats(
            "storage access - critical",
            self.times.iter().map(|times| times.storage_access),
        );
        if self.config.has_flush_wait() {
            print_stats(
                "flush wait",
                self.times.iter().map(|times| times.flush_wait),
            );
        }
        print_stats(
            "storage access - catch-up",
            self.times.iter().map(|times| times.merkle_catch_up),
        );
        print_stats("hashing", self.times.iter().map(|times| times.hashing));
        let commits: Vec<Duration> = self.times.iter().filter_map(|times| times.commit).collect();
        print_stats(
            &format!("commit ({} commits)", commits.len()),
            commits.into_iter(),
        );
        print_stats("end of block", self.times.iter().map(BlockTimes::end));
        print_stats("block", self.times.iter().map(BlockTimes::block));
        print_stats(
            &format!("checkout ({} checkouts)", self.checkout_times.len()),
            self.checkout_times.iter().copied(),
        );
        let rounds = self.gc_times.len();
        print_stats(
            &format!("GC collection ({rounds} rounds)"),
            self.gc_times.iter().map(|times| times.collect),
        );
        print_stats(
            &format!("GC compaction ({rounds} rounds)"),
            self.gc_times.iter().map(|times| times.compact),
        );

        if self.config.async_commits() && !self.times.is_empty() {
            let blocks: Duration = self.times.iter().map(BlockTimes::block).sum();
            let per_block = (blocks + self.final_flush_wait) / self.times.len() as u32;
            eprintln!(
                "  {:<36} {:>13.2} ms",
                "final flush wait",
                millis(self.final_flush_wait)
            );
            eprintln!("  {:<36} {:>13.2} ms", "time per block", millis(per_block));
        }

        // The final flush wait is left out, as a continuously running chain never waits for it.
        let blocks: Duration = self.times.iter().map(BlockTimes::block).sum();
        if !blocks.is_zero() {
            let transactions = self.times.len() * self.config.transactions_per_block;
            eprintln!(
                "  {:<36} {:>13.2}",
                "transactions per second",
                transactions as f64 / blocks.as_secs_f64()
            );
        }
    }

    /// Append the means of the timed parts of the measured blocks to the file at `path`.
    fn write_summary(&self, path: &Path) {
        let mean = |part: fn(&BlockTimes) -> Duration| {
            mean_millis(self.times.iter().map(part)).unwrap_or_default()
        };
        let blocks: Duration = self.times.iter().map(BlockTimes::block).sum();
        if blocks.is_zero() {
            return;
        }

        let transactions = self.times.len() * self.config.transactions_per_block;
        let summary = Summary {
            transactions_per_block: self.config.transactions_per_block,
            zipf_exponent: self.config.zipf_exponent,
            commit_type: self.config.commit_type,
            blocks: self.times.len(),
            storage_access_critical_ms: mean(|times| times.storage_access),
            storage_access_catch_up_ms: mean(|times| times.merkle_catch_up),
            hashing_ms: mean(|times| times.hashing),
            commit_ms: mean_millis(self.times.iter().filter_map(|times| times.commit)),
            end_of_block_ms: mean(BlockTimes::end),
            block_ms: mean(BlockTimes::block),
            transactions_per_second: transactions as f64 / blocks.as_secs_f64(),
        };

        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap_or_else(|e| panic!("Failed to open {}: {e}", path.display()));
        serde_json::to_writer(&mut file, &summary).expect("Writing the summary should succeed");
        writeln!(file).expect("Writing the summary should succeed");
    }

    /// Collect the pending commits that have completed, without waiting.
    fn collect_finished(&mut self) {
        while let Some(result) = self.pending.front().and_then(PendingCommit::try_get) {
            self.pending.pop_front();
            let commit_id = result.expect("Committing should succeed");
            self.recent_commits.push_back(commit_id);
            self.last_merkle_commit = commit_id;
        }
    }

    /// Wait for every pending commit, returning how long that took.
    fn resolve_pending(&mut self) -> Duration {
        let start = Instant::now();
        while let Some(pending) = self.pending.pop_front() {
            let commit_id = pending.wait().expect("Committing should succeed");
            self.recent_commits.push_back(commit_id);
            self.last_merkle_commit = commit_id;
        }
        start.elapsed()
    }

    /// The id of the current block's partial commit.
    fn partial_id(&self) -> CommitId {
        let mut bytes = Vec::with_capacity(24);
        bytes.extend_from_slice(&self.partial_salt.to_le_bytes());
        bytes.extend_from_slice(&(self.block_number as u64).to_le_bytes());
        CommitId::from(Hash::hash_bytes(&bytes))
    }

    /// Bytes `dir` occupies on disk, counting hard-linked files once.
    fn disk_usage(&self, dir: &Path) -> u64 {
        disk_usage(dir)
            .expect("Measuring the repository should succeed")
            .unique_bytes
    }

    /// Bytes the committed state occupies on disk: the database commits, the registry manifests
    /// and the Merkle store.
    ///
    /// The working databases are left out. Checking out replaces them, and the old ones are
    /// deleted once their Merkle workers stop (see [`remove_dir`]), which can happen while the
    /// commit is being measured.
    fn committed_size(&self) -> u64 {
        [
            self.repo_dir.join("databases").join("commits"),
            self.repo_dir.join("registries"),
            self.repo.merkle_store_dir(),
            self.repo.merkle_slots_dir(),
        ]
        .iter()
        .map(|dir| self.disk_usage(dir))
        .sum()
    }

    /// Drop the commits older than the `GC_KEEP_COMMITS` most recent, describe what that took,
    /// removed and freed, and return how long it took.
    ///
    /// The store is compacted straight away, so that the freed space is measured rather than left
    /// to RocksDB's background compaction.
    fn collect_garbage(&mut self) -> (String, GcTimes) {
        // Collection is refused while a commit is pending.
        self.resolve_pending();
        while self.recent_commits.len() > self.config.gc_keep_commits {
            self.recent_commits.pop_front();
        }
        let oldest = self
            .recent_commits
            .front()
            .expect("There is always at least one commit");

        let size_before = self.committed_size();

        let start = Instant::now();
        let round =
            collect_all(&self.repo, oldest, &Suspend::new()).expect("Collecting should succeed");
        let collect_time = start.elapsed();

        let start = Instant::now();
        self.repo.merkle_store().compact();
        let compact_time = start.elapsed();

        self.last_committed_size = self.committed_size();
        let freed = size_before as i64 - self.last_committed_size as i64;
        let description = format!(
            "removed {} registry commits, {} database commits, {} of {} examined nodes \
             ({:.2} MiB) in {:.2} s, compacted in {:.2} s, freed {:.2} MiB",
            round.collected.registry_commits,
            round.collected.database_commits,
            round.swept.nodes,
            round.swept.examined,
            mib(round.swept.bytes as i64),
            collect_time.as_secs_f64(),
            compact_time.as_secs_f64(),
            mib(freed),
        );
        let times = GcTimes {
            collect: collect_time,
            compact: compact_time,
        };
        (description, times)
    }

    fn replay(&mut self, steps: &[Step], transfer: Option<&Transfer>) {
        for step in steps {
            let transfer = || transfer.expect("Only transactions use transfer keys");
            let key = match &step.key {
                KeyTemplate::Fixed(key) => key.clone(),
                KeyTemplate::SenderInfo => transfer().sender.info.clone(),
                KeyTemplate::SenderBalance => transfer().sender.balance.clone(),
                KeyTemplate::RecipientBalance => transfer().recipient.balance.clone(),
                KeyTemplate::PerBlock { prefix, suffix } => {
                    key(&format!("{prefix}{}{suffix}", self.block_number))
                }
            };

            let database = self
                .registry
                .database_mut(step.database)
                .expect("The database index should be valid");
            if !self.access_stats.enabled {
                apply_operation(
                    database,
                    step.access.operation(key),
                    &mut self.read_buffer,
                    &self.workload.random_data,
                );
                continue;
            }

            let operation = step.access.operation(key.clone());
            let start = Instant::now();
            apply_operation(
                database,
                operation,
                &mut self.read_buffer,
                &self.workload.random_data,
            );
            let elapsed = start.elapsed();
            self.access_stats.record(step, &key, elapsed);
        }
    }
}

/// Whether the prepopulated accounts are where the transfers look for them.
///
/// A kept repository is reused on its shape alone, so this catches a change to [`Account::new`]
/// (such as a `rand` bump changing `SmallRng`'s output) that would otherwise make every transfer
/// access accounts that are not there, and silently measure a different workload.
fn has_accounts(registry: &Reg, config: &Config) -> bool {
    let database = registry
        .database(ETH_ACCOUNTS_DB)
        .expect("The database index should be valid");
    [0, config.shape.eth_account_count - 1]
        .into_iter()
        .all(|index| {
            let account = Account::new(index);
            database
                .exists(&account.info)
                .expect("The existence check should succeed")
                && database
                    .exists(&account.balance)
                    .expect("The existence check should succeed")
        })
}

/// The directory holding the benchmark's repositories.
///
/// When dropped, the run's repository is removed, and so is the prepopulated one unless it is
/// being kept. The directory itself, and anything else in it, is left alone.
struct BenchDir {
    path: PathBuf,
    keep_prepopulated: bool,
}

impl BenchDir {
    /// Create the directory, first removing any run repository an interrupted run left behind.
    fn create(path: PathBuf, keep_prepopulated: bool) -> Self {
        std::fs::create_dir_all(&path).expect("Creating the benchmark directory should succeed");
        let bench_dir = BenchDir {
            path,
            keep_prepopulated,
        };
        remove_dir(&bench_dir.run());

        let kept = if keep_prepopulated { "kept" } else { "removed" };
        eprintln!(
            "Using {} for the repositories; the prepopulated one is {kept} at the end of the run.",
            bench_dir.path.display()
        );
        bench_dir
    }

    fn run(&self) -> PathBuf {
        self.path.join(RUN_DIR)
    }
}

impl Drop for BenchDir {
    fn drop(&mut self) {
        remove_dir(&self.run());
        if !self.keep_prepopulated {
            remove_file(&self.path.join(PREPOPULATED_MANIFEST));
            remove_dir(&self.path.join(PREPOPULATED_DIR));
        }
    }
}

fn remove_file(path: &Path) {
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => panic!("Failed to remove {}: {e}", path.display()),
    }
}

/// Remove the directory at `path`, if there is one.
///
/// A dropped database deletes its working directory once its Merkle worker stops, which can be
/// after the database is dropped. Removing a repository can therefore race with such deletions,
/// which abort the removal part-way; it is retried until the directory is gone, for a while.
fn remove_dir(path: &Path) {
    const ATTEMPTS: usize = 100;
    const PAUSE: Duration = Duration::from_millis(100);

    for attempt in 1.. {
        let error = match std::fs::remove_dir_all(path) {
            Ok(()) => return,
            Err(e) => e,
        };
        if !path.exists() {
            return;
        }
        if attempt == ATTEMPTS {
            eprintln!("Failed to remove {}: {error}", path.display());
            return;
        }
        std::thread::sleep(PAUSE);
    }
}

fn main() {
    if !env_bool(RUN_FLAG, false) {
        eprintln!("Skipping the Etherlink lifecycle benchmark; set {RUN_FLAG}=1 to run it.");
        return;
    }

    let mut keep_prepopulated = false;
    // `cargo bench` passes `--bench`.
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            KEEP_PREPOPULATED_FLAG => keep_prepopulated = true,
            "--bench" => {}
            _ => {
                eprintln!(
                    "Unknown argument {arg}; the only one accepted is {KEEP_PREPOPULATED_FLAG}."
                );
                std::process::exit(2);
            }
        }
    }

    let config = Config::from_env();

    // Declared first so it is dropped last, once the registry has let go of the repository.
    let bench_dir = BenchDir::create(
        std::env::var_os("ETHERLINK_BENCH_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("etherlink-lifecycle-bench")),
        keep_prepopulated,
    );

    let workload = Workload::new(&mut rand::rng(), config.transactions_per_block);
    let run_dir = bench_dir.run();
    let mut manifest = prepopulated(&bench_dir.path, &config, &workload);
    let (mut repo, mut registry) = open_run(&bench_dir, &config, &manifest);
    if !has_accounts(&registry, &config) {
        eprintln!(
            "Deleting the prepopulated repository at {}: it does not hold the accounts of the \
             transfers.",
            bench_dir.path.join(PREPOPULATED_DIR).display()
        );
        drop(registry);
        drop(repo);
        remove_dir(&run_dir);
        manifest = build_prepopulated(&bench_dir.path, &config, &workload);
        (repo, registry) = open_run(&bench_dir, &config, &manifest);
        assert!(
            has_accounts(&registry, &config),
            "The prepopulated repository should hold the accounts of the transfers"
        );
    }
    for (name, count) in DATABASE_NAMES.iter().zip(&manifest.key_counts) {
        eprintln!("Populated {name} with {count} keys.");
    }

    for size in DATABASE_COUNT + 1..=REGISTRY_SIZE {
        registry
            .resize_tick(size)
            .expect("Adding the backups should succeed");
    }

    let mut chain = Chain {
        config: &config,
        workload: &workload,
        read_buffer: vec![0u8; workload.read_max_size],
        repo,
        repo_dir: &run_dir,
        registry,
        recent_commits: VecDeque::from([manifest.commit_id]),
        last_merkle_commit: manifest.commit_id,
        has_committed: false,
        partial_salt: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("System time should be after the epoch")
            .as_nanos(),
        pending: VecDeque::new(),
        last_committed_size: 0,
        final_flush_wait: Duration::ZERO,
        block_number: 0,
        blocks_since_checkout: 0,
        rng: rand::rng(),
        accounts: Accounts::new(&config),
        times: Vec::new(),
        last_cache: (0, 0),
        checkout_times: Vec::new(),
        gc_times: Vec::new(),
        access_stats: AccessStats::new(),
    };

    chain.last_committed_size = chain.committed_size();
    config.print();
    config.print_accounts(&chain.accounts);

    for measured in [false, true] {
        let count = if measured {
            config.block_count
        } else {
            config.warm_up_blocks
        };
        for _ in 0..count {
            chain.run_block(measured);
        }
    }

    chain.final_flush_wait = chain.resolve_pending();
    chain.print_summary();
    if let Some(path) = std::env::var_os("JSON_OUT") {
        chain.write_summary(Path::new(&path));
    }
    chain.access_stats.print();
    chain.print_rocksdb_histograms();
}
