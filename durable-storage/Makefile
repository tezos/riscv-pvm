# SPDX-FileCopyrightText: 2026 TriliTech <contact@trili.tech>
# SPDX-FileCopyrightText: 2026 Nomadic Labs <contact@nomadic-labs.com>
#
# SPDX-License-Identifier: MIT

# Where the space harness writes its samples for `bench-metrics` to read.
SPACE_SAMPLES ?= space-samples.jsonl

# Scale for the reference-machine runs. Large enough to be representative of a rollup
# node's storage, small enough that prepopulating it does not dominate the run.
REFERENCE_DATABASES ?= 4
REFERENCE_KEYS ?= 1000000
REFERENCE_MODIFIED ?= 25000

# Tag recorded with the reference metrics, so a change of scale is visible as a new series
# rather than a step change in an existing one.
REFERENCE_SHAPE ?= 4x1m

# Passed as MARKDOWN=--markdown to print the metrics as a table on stdout, for a CI comment;
# empty means one line per metric. The harness report goes to stderr either way, so redirecting
# stdout captures the table on its own.
MARKDOWN ?=

# Where the Etherlink lifecycle benchmark appends its summaries for `bench-metrics` to read.
ETHERLINK_SAMPLES ?= etherlink-samples.jsonl

# Where the Etherlink lifecycle benchmark keeps its prepopulated repository, reused from one run
# to the next. The reference machine runs in a fresh checkout, so it builds its own every time.
ETHERLINK_CONTEXT_DIR ?= bench-context

# Drops the operating system's page cache, so that no run reads what an earlier one left cached.
ifeq ($(shell uname),Darwin)
DROP_PAGE_CACHE ?= sync && sudo purge
else
DROP_PAGE_CACHE ?= sync && echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
endif

# The prefetching of node paths is experimental, and off unless the environment sets it.
ETHERLINK_WARM_THREADS ?= 8
ETHERLINK_WARM_BATCH ?= 1024

ETHERLINK_BENCH = RUN_ETHERLINK_BENCH=1 ETHERLINK_BENCH_DIR=$(ETHERLINK_CONTEXT_DIR) \
	OCTEZ_NDS_WARM_THREADS=$(ETHERLINK_WARM_THREADS) OCTEZ_NDS_WARM_BATCH=$(ETHERLINK_WARM_BATCH) \
	cargo bench --features rocksdb --bench etherlink_lifecycle -- --keep-prepopulated-context

all: check test

check:
	@cargo clippy --all-targets --no-default-features -- --deny warnings
	@cargo clippy -p xtask --all-targets -- --deny warnings
	@cargo clippy --features unstable-test-utils --bin long_test -- --deny warnings
	@cargo clippy --features unstable-test-utils --bin gc_space -- --deny warnings

# distinct from the workspace-level test in that it actually turns off
# rocksdb: using the in-memory implementation instead
test:
	@cargo nextest run --no-default-features

# Regenerate the checked-in inputs and refresh the matching goldenfiles for
# Database regression tests
reset-database-regressions:
	@cargo run -p xtask -- gen-database-regression-inputs
	@UPDATE_GOLDENFILES=1 cargo nextest run test_database_regression

# Regenerate the checked-in inputs and refresh the matching goldenfiles for
# Registry regression tests
reset-registry-regressions:
	@cargo run -p xtask -- gen-registry-regression-inputs
	@UPDATE_GOLDENFILES=1 cargo nextest run test_registry_proof_regression

reset-regressions: reset-database-regressions reset-registry-regressions

build-long-test:
	@cargo build --release --features rocksdb,unstable-test-utils --bin long_test

run-database-long-test:
	@cargo run --release --features rocksdb,unstable-test-utils \
		--bin long_test -- database test --max-minutes 10 --keep-epochs 1 \
		--fail-on-warning

run-registry-long-test:
	@cargo run --release --features rocksdb,unstable-test-utils \
		--bin long_test -- registry test --max-minutes 10 --keep-epochs 1 \
		--fail-on-warning

build-gc-space:
	@cargo build --release --features rocksdb,unstable-test-utils --bin gc_space

# Space accounting at a scale small enough for a pull request. Reports how much of the
# storage is garbage, what retaining a commit costs, and how much of a commit's bytes are
# shared with the previous one — the assumption retention depends on.
space-metrics: build-gc-space
	@cargo run --release --features rocksdb,unstable-test-utils --bin gc_space -- \
		--databases 1 --keys 100000 --commits 10 --modified-keys 1000 \
		--sample-every 1 --json-out $(SPACE_SAMPLES) --collect
	@cargo run -p bench-metrics -- --shape pr $(MARKDOWN) space $(SPACE_SAMPLES)

# Same, at the scale worth tracking over time. Intended to be driven by
# scripts/ci-durable-bench.sh on the reference machine: latencies measured anywhere else
# are noise.
space-metrics-reference: build-gc-space
	@cargo run --release --features rocksdb,unstable-test-utils --bin gc_space -- \
		--databases $(REFERENCE_DATABASES) --keys $(REFERENCE_KEYS) --commits 20 \
		--modified-keys $(REFERENCE_MODIFIED) --sample-every 2 \
		--json-out $(SPACE_SAMPLES) --collect
	@cargo run -p bench-metrics -- --shape $(REFERENCE_SHAPE) $(MARKDOWN) \
		space $(SPACE_SAMPLES)

# The same measurement over more commits, for the merge queue and the default branch. Ten commits
# mostly show the base state; by thirty the dead-node share and the cost of retention have moved far
# enough to be worth comparing between merges. Around ninety seconds, and two gigabytes of scratch.
#
# --sample-every 1 is deliberate. Sharing compares consecutive samples, not consecutive commits, so
# measuring every other commit would report the sharing of two commits at once and make the figure
# incomparable with the pull request run.
space-metrics-long: build-gc-space
	@cargo run --release --features rocksdb,unstable-test-utils --bin gc_space -- \
		--databases 1 --keys 250000 --commits 30 --modified-keys 2500 \
		--sample-every 1 --json-out $(SPACE_SAMPLES) --collect
	@cargo run -p bench-metrics -- --shape long $(MARKDOWN) space $(SPACE_SAMPLES)

# Block timings and throughput of the Etherlink lifecycle benchmark, for blocks of 1,000 and 10,000
# transfers between accounts drawn uniformly (Zipf exponent 0) and skewed (0.7), and again for the
# blocks of 10,000 transfers with asynchronous and with partial commits. Intended to be driven by
# scripts/ci-etherlink-lifecycle-bench.sh on the reference machine: timings measured anywhere else
# are noise.
#
# The first run measures no blocks. It builds the prepopulated repository if it is not there yet,
# so that building it happens before the page cache is dropped rather than within a measured run.
etherlink-lifecycle-metrics:
	@rm -f $(ETHERLINK_SAMPLES)
	@BLOCK_COUNT=0 WARM_UP_BLOCKS=0 $(ETHERLINK_BENCH)
	@for transactions in 1000 10000; do \
		for zipf in 0 0.7; do \
			$(DROP_PAGE_CACHE) || exit 1; \
			PAGE_CACHE_DROPPED=1 TRANSACTIONS_PER_BLOCK=$$transactions ZIPF_EXPONENT=$$zipf \
				JSON_OUT=$(ETHERLINK_SAMPLES) $(ETHERLINK_BENCH) || exit 1; \
		done; \
	done
	@for commit_type in async partial; do \
		for zipf in 0 0.7; do \
			$(DROP_PAGE_CACHE) || exit 1; \
			PAGE_CACHE_DROPPED=1 TRANSACTIONS_PER_BLOCK=10000 ZIPF_EXPONENT=$$zipf \
				COMMIT_TYPE=$$commit_type JSON_OUT=$(ETHERLINK_SAMPLES) $(ETHERLINK_BENCH) || exit 1; \
		done; \
	done
	@cargo run -p bench-metrics -- $(MARKDOWN) etherlink-lifecycle $(ETHERLINK_SAMPLES)

run-registry-long-test-stable:
	@cargo run --release --features rocksdb,unstable-test-utils \
		--bin long_test -- registry test --max-minutes 10 --keep-epochs 1 \
		--keep-stable-size --fail-on-warning

.PHONY: all check test run-database-long-test reset-database-regressions reset-registry-regressions reset-regressions build-long-test run-registry-long-test run-registry-long-test-stable build-gc-space space-metrics space-metrics-reference space-metrics-long etherlink-lifecycle-metrics
