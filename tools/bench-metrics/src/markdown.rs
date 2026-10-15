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
                CommitType::Async => "Asynchronous commits",
                CommitType::Partial => "Partial commits",
            };
            format!("**{heading}**\n\n{}", etherlink_table(runs))
        })
        .collect();

    tables.join("\n\n")
}

/// Render runs of the Etherlink lifecycle benchmark as a markdown table, one row per run.
///
/// Timings are the means over the run's measured blocks, in milliseconds.
fn etherlink_table(runs: &[EtherlinkRun]) -> String {
    let mut table = Table::new();
    table.load_style(ASCII_MARKDOWN);

    table.set_header(vec![
        "Configuration",
        "Storage access, critical (ms)",
        "Storage access, catch-up (ms)",
        "Hashing (ms)",
        "Commit (ms)",
        "End of block (ms)",
        "Total (ms)",
        "TPS",
    ]);

    let millis = |value: f64| format!("{value:.2}");

    for run in runs {
        table.add_row(vec![
            format!(
                "{} tx per block, Zipf {}",
                run.transactions_per_block,
                run.zipf_exponent.unwrap_or_default()
            ),
            millis(run.storage_access_critical_ms),
            millis(run.storage_access_catch_up_ms),
            millis(run.hashing_ms),
            run.commit_ms.map_or_else(|| "-".to_owned(), millis),
            millis(run.end_of_block_ms),
            millis(run.block_ms),
            format!("**{:.0}**", run.transactions_per_second),
        ]);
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

    fn etherlink_run(
        transactions_per_block: usize,
        zipf_exponent: Option<f64>,
        commit_type: CommitType,
    ) -> EtherlinkRun {
        EtherlinkRun {
            transactions_per_block,
            zipf_exponent,
            commit_type,
            storage_access_critical_ms: 12.345,
            storage_access_catch_up_ms: 1.0,
            hashing_ms: 2.0,
            commit_ms: Some(3.0),
            end_of_block_ms: 5.0,
            block_ms: 18.345,
            transactions_per_second: 54_511.6,
        }
    }

    /// Each run is a row naming its configuration, with the throughput in bold.
    #[test]
    fn etherlink_table_has_a_row_per_run() {
        let rendered = etherlink_table(&[
            etherlink_run(1_000, Some(0.0), CommitType::Full),
            etherlink_run(10_000, Some(0.7), CommitType::Full),
        ]);

        assert!(
            rendered.contains("| 1000 tx per block, Zipf 0 "),
            "{rendered}"
        );
        assert!(
            rendered.contains("| 10000 tx per block, Zipf 0.7 "),
            "{rendered}"
        );
        assert!(rendered.contains("12.35"), "{rendered}");
        assert!(rendered.contains("**54512**"), "{rendered}");
    }

    /// Runs are in a table for each way of committing, in the order they were made.
    #[test]
    fn etherlink_tables_are_split_by_commits() {
        let rendered = etherlink_tables(&[
            etherlink_run(1_000, Some(0.0), CommitType::Full),
            etherlink_run(10_000, Some(0.0), CommitType::Full),
            etherlink_run(10_000, Some(0.0), CommitType::Async),
            etherlink_run(10_000, Some(0.0), CommitType::Partial),
        ]);

        let (full, rest) = rendered
            .split_once("\n\n**Asynchronous commits**\n\n")
            .unwrap_or_else(|| panic!("{rendered}"));
        let (asynchronous, partial) = rest
            .split_once("\n\n**Partial commits**\n\n")
            .unwrap_or_else(|| panic!("{rendered}"));

        assert!(full.starts_with("**Full commits**\n\n|"), "{rendered}");

        for (table, rows) in [(full, 2), (asynchronous, 1), (partial, 1)] {
            assert_eq!(table.matches("tx per block").count(), rows, "{rendered}");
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
