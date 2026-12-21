//! What the supply actually does over time, read from the emission schedule
//! itself rather than worked out by hand.
//!
//!   cargo run --release -p matter-core --example supply

use matter_core::params::*;

fn main() {
    let per_year = 365 * 24 * 3600 / BLOCK_SECONDS;
    println!("blocks per year: {per_year}");
    println!("half-life:       {HALF_LIFE_BLOCKS} blocks ({:.1} years)", HALF_LIFE_BLOCKS as f64 / per_year as f64);
    println!("initial:         {} MATTER/block", INITIAL_BLOCK_EMISSION / QUANTA_PER_MATTER);
    println!("tail:            {} MATTER/block\n", TAIL_BLOCK_EMISSION / QUANTA_PER_MATTER);

    let marks = [1u64, 2, 4, 8, 12, 16, 20, 24, 30, 40, 50, 100];
    let last = *marks.last().unwrap();

    println!("{:>5}  {:>18}  {:>15}  {:>10}", "year", "total supply", "added that year", "per block");
    let (mut total, mut prev, mut mark, mut tail_from) = (0u128, 0u128, 0usize, None);
    for y in 1..=last {
        for b in ((y - 1) * per_year + 1)..=(y * per_year) {
            let e = block_emission(b);
            if tail_from.is_none() && e == TAIL_BLOCK_EMISSION {
                tail_from = Some(b);
            }
            total += e as u128;
        }
        if mark < marks.len() && marks[mark] == y {
            let per_block = block_emission(y * per_year) as f64 / QUANTA_PER_MATTER as f64;
            println!(
                "{y:>5}  {:>18}  {:>15}  {per_block:>10.3}",
                fmt(total / QUANTA_PER_MATTER as u128),
                fmt((total - prev) / QUANTA_PER_MATTER as u128)
            );
            prev = total;
            mark += 1;
        }
    }
    if let Some(b) = tail_from {
        println!("\nthe tail begins at block {b} (year {:.1})", b as f64 / per_year as f64);
    }
    println!("after that: {} MATTER a year, for ever — there is no cap", fmt(per_year as u128));

    let (miner, pool) = split(INITIAL_BLOCK_EMISSION);
    println!(
        "\nevery block splits {MINER_SHARE_BPS}/{TASK_SHARE_BPS} bps — miner {} MATTER, task pool {} MATTER at the start",
        miner / QUANTA_PER_MATTER,
        pool / QUANTA_PER_MATTER
    );
}

fn fmt(n: u128) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
