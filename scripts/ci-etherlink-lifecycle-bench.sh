#!/usr/bin/env bash

set -e

# Git ref to checkout
ref=""

# Parse command line arguments
while getopts "r:" OPTION; do
  case "$OPTION" in
  r)
    ref="$OPTARG"
    ;;
  *)
    echo "Invalid parameter"
    exit 1
    ;;
  esac
done

# Make sure a ref is provided, otherwise we have nothing to benchmark
if [[ -z "$ref" ]]; then
  echo "No ref provided"
  exit 1
fi

# Make sure this process and all its children run with the highest priority to avoid flakiness
# during the benchmark runs
sudo renice -20 -p $$ >/dev/null

# Each asynchronous commit still in flight keeps several RocksDB instances open, and the commits of
# a run can fall dozens behind, which exceeds the usual soft limit of 1024 open files
ulimit -n "$(ulimit -Hn)"

# We need to source the Nix environment to gain access to our favourite tools
. /nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh

# Check out the repository so we have the source code to benchmark. The prepopulated repository is
# built within the checkout, so every run builds its own and removes it with the checkout.
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

cd "$dir"
git init --quiet .
git config --local gc.auto 0
git remote add origin git@github.com:tezos/riscv-pvm.git
git fetch --quiet --depth 1 origin "+$ref"
git checkout --quiet FETCH_HEAD

# The benchmark reports on stderr and the table is written on stdout. Cargo and make say nothing,
# to keep the table on its own.
export CARGO_TERM_QUIET=true

nix develop --command make --no-print-directory -C durable-storage etherlink-lifecycle-metrics \
  MARKDOWN=--markdown
