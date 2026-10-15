// SPDX-FileCopyrightText: 2026 Nomadic Labs <contact@nomadic-labs.com>
//
// SPDX-License-Identifier: MIT

//! Renders gauges as a markdown table, for a pull request comment.

use comfy_table::Table;
use comfy_table::presets::ASCII_MARKDOWN;
use kernel_bench_utils::datadog::Gauge;

use crate::CommitType;
use crate::EtherlinkRun;
use crate::PREFIX;

/// Render the gauges as a markdown table.
///
/// Two things are dropped because they are the same on every row and so say nothing: the metric
/// prefix, and the tags when one run produced them all. A run that measured several shapes or
/// operations keeps the tags, since that is then the only thing telling the rows apart.
pub(crate) fn table(gauges: &[Gauge]) -> String {
    let tagged = gauges.iter().any(|gauge| gauge.tags != gauges[0].tags);

    let mut table = Table::new();
    table.load_style(ASCII_MARKDOWN);

    let mut header = vec!["Metric", "Value", "Unit"];

    if tagged {
        header.push("Tags");
    }

    table.set_header(header);

    for gauge in gauges {
        let (value, unit) = display(gauge);
        let mut row = vec![
            gauge
                .name
                .trim_start_matches(PREFIX)
                .trim_start_matches('.')
                .to_owned(),
            value,
            unit.to_owned(),
        ];

        if tagged {
            row.push(gauge.tags.join(", "));
        }

        table.add_row(row);
    }

    table.to_string()
}

/// Render the runs of the Etherlink lifecycle benchmark as markdown tables, one for each way of
/// committing, in the order of the runs.
pub(crate) fn etherlink_tables(runs: &[EtherlinkRun]) -> String {
    let tables: Vec<String> = runs
        .chunk_by(|a, b| a.commit_type == b.commit_type)
        .map(|runs| {
            let heading = match runs[0].commit_type {
                CommitType::Full => "Full commits",
                CommitType::Async => "Commits with background Merkle flush",
                CommitType::AsyncThenFull => {
                    "Commits with background Merkle flush, the last one full"
                }
                CommitType::Partial => "Partial commits",
                CommitType::PartialThenFull => "Partial commits, the last one full",
            };
            format!("**{heading}**\n\n{}", etherlink_table(runs))
        })
        .collect();

    tables.join("\n\n")
}

/// Render runs of the Etherlink lifecycle benchmark as a markdown table, one row per run, named
/// after how its accounts were drawn.
///
/// Timings are the means over the run's measured blocks, in milliseconds, but for the final flush
/// wait, which is once per run. It has a column when a run has one, and the throughput then
/// includes it.
fn etherlink_table(runs: &[EtherlinkRun]) -> String {
    let mut table = Table::new();
    table.load_style(ASCII_MARKDOWN);

    let flushes = runs.iter().any(|run| run.final_flush_wait_ms.is_some());

    let mut header = vec![
        "Accounts",
        "Storage access, critical (ms)",
        "Storage access, catch-up (ms)",
        "Hashing (ms)",
        "Commit (ms)",
        "End of block (ms)",
        "Total (ms)",
    ];

    if flushes {
        header.push("Final flush wait (ms)");
    }

    header.push("TPS");
    table.set_header(header);

    let millis = |value: f64| format!("{value:.2}");
    let optional_millis = |value: Option<f64>| value.map_or_else(|| "-".to_owned(), millis);

    for run in runs {
        let accounts = if run.zipf_exponent.unwrap_or_default() == 0.0 {
            "Uniform"
        } else {
            "Skewed"
        };

        let mut row = vec![
            accounts.to_owned(),
            millis(run.storage_access_critical_ms),
            millis(run.storage_access_catch_up_ms),
            millis(run.hashing_ms),
            optional_millis(run.commit_ms),
            millis(run.end_of_block_ms),
            millis(run.block_ms),
        ];

        if flushes {
            row.push(optional_millis(run.final_flush_wait_ms));
        }

        row.push(format!("**{:.0}**", run.transactions_per_second));
        table.add_row(row);
    }

    table.to_string()
}

/// How a gauge's value reads to a person, as the value and the unit it is now in.
///
/// Byte counts become MiB: in bytes they run to eight digits, and nobody compares those across
/// two comments.
fn display(gauge: &Gauge) -> (String, &str) {
    match gauge.unit.as_str() {
        "bytes" => (format!("{:.2}", gauge.value / (1024.0 * 1024.0)), "MiB"),
        "percent" => (format!("{:.1}", gauge.value), "%"),
        unit => (format!("{:.3}", gauge.value), unit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gauge(name: &str, value: f64, unit: &str, tags: &[&str]) -> Gauge {
        Gauge {
            name: format!("{PREFIX}.{name}"),
            value,
            tags: tags.iter().map(|tag| (*tag).to_owned()).collect(),
            unit: unit.to_owned(),
        }
    }

    fn etherlink_run(zipf_exponent: Option<f64>, commit_type: CommitType) -> EtherlinkRun {
        EtherlinkRun {
            transactions_per_block: 10_000,
            zipf_exponent,
            commit_type,
            storage_access_critical_ms: 12.345,
            storage_access_catch_up_ms: 1.0,
            hashing_ms: 2.0,
            commit_ms: Some(3.0),
            end_of_block_ms: 5.0,
            block_ms: 18.345,
            final_flush_wait_ms: matches!(
                commit_type,
                CommitType::Async | CommitType::AsyncThenFull
            )
            .then_some(1234.567),
            transactions_per_second: 54_511.6,
        }
    }

    /// Each run is a row named after how its accounts were drawn, with the throughput in bold.
    #[test]
    fn etherlink_table_has_a_row_per_run() {
        let rendered = etherlink_table(&[
            etherlink_run(Some(0.0), CommitType::Full),
            etherlink_run(Some(0.7), CommitType::Full),
        ]);

        assert!(rendered.contains("| Uniform "), "{rendered}");
        assert!(rendered.contains("| Skewed "), "{rendered}");
        assert!(rendered.contains("12.35"), "{rendered}");
        assert!(rendered.contains("**54512**"), "{rendered}");
        assert!(!rendered.contains("Final flush wait"), "{rendered}");
    }

    /// Accounts drawn without a Zipf exponent are uniform too.
    #[test]
    fn etherlink_table_names_no_exponent_uniform() {
        let rendered = etherlink_table(&[etherlink_run(None, CommitType::Full)]);

        assert!(rendered.contains("| Uniform "), "{rendered}");
    }

    /// Only runs that flush in the background have a final flush wait to show.
    #[test]
    fn etherlink_table_shows_the_final_flush_wait() {
        let rendered = etherlink_table(&[etherlink_run(Some(0.0), CommitType::Async)]);

        assert!(rendered.contains("Final flush wait (ms)"), "{rendered}");
        assert!(rendered.contains("1234.57"), "{rendered}");
    }

    /// Runs are in a table for each way of committing, in the order they were made.
    #[test]
    fn etherlink_tables_are_split_by_commits() {
        let rendered = etherlink_tables(&[
            etherlink_run(Some(0.0), CommitType::Full),
            etherlink_run(Some(0.7), CommitType::Full),
            etherlink_run(Some(0.0), CommitType::Async),
            etherlink_run(Some(0.0), CommitType::Partial),
        ]);

        let (full, rest) = rendered
            .split_once("\n\n**Commits with background Merkle flush**\n\n")
            .unwrap_or_else(|| panic!("{rendered}"));
        let (background, partial) = rest
            .split_once("\n\n**Partial commits**\n\n")
            .unwrap_or_else(|| panic!("{rendered}"));

        assert!(full.starts_with("**Full commits**\n\n|"), "{rendered}");

        for (table, rows) in [(full, 2), (background, 1), (partial, 1)] {
            let count = table.matches("| Uniform ").count() + table.matches("| Skewed ").count();
            assert_eq!(count, rows, "{rendered}");
        }
    }

    /// One run of one shape: the tags are the same on every row, so the column is left out and
    /// bytes are shown in MiB.
    #[test]
    fn untagged_table_drops_the_tags_column() {
        let rendered = table(&[
            gauge(
                "repo_bytes_per_commit",
                2.0 * 1024.0 * 1024.0,
                "bytes",
                &["shape:pr"],
            ),
            gauge("dead_node_fraction", 33.25, "percent", &["shape:pr"]),
        ]);

        assert!(rendered.contains("| Metric"), "{rendered}");
        assert!(!rendered.contains("Tags"), "{rendered}");
        assert!(rendered.contains("| repo_bytes_per_commit"), "{rendered}");
        assert!(rendered.contains("2.00"), "{rendered}");
        assert!(rendered.contains("MiB"), "{rendered}");
        assert!(rendered.contains("33.2"), "{rendered}");
    }

    /// Rows that differ only in their tags keep them: without the column they would read as
    /// duplicates.
    #[test]
    fn differing_tags_earn_a_column() {
        let rendered = table(&[
            gauge("commit_ms", 1.5, "ms", &["shape:pr", "operation:commit"]),
            gauge("commit_ms", 2.5, "ms", &["shape:pr", "operation:checkout"]),
        ]);

        assert!(rendered.contains("Tags"), "{rendered}");
        assert!(rendered.contains("operation:commit"), "{rendered}");
        assert!(rendered.contains("operation:checkout"), "{rendered}");
        assert!(rendered.contains("1.500"), "{rendered}");
    }
}
