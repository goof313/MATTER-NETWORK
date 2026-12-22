fn main() {
    for (name, rows) in [("idle", 1024usize), ("EGFR alone", 2648), ("pooled panel", 47191), ("huge", 200_000)] {
        println!("{:14} {:>7} rows -> {:>7} steps", name, rows, matter_train::ceiling_for(rows));
    }
}
