//! The on-disk store: redb, one table with table-prefixed keys.
//!
//! Matter's node is large on purpose — it keeps its science rather than pruning
//! it — so storage is a real database rather than a file of blocks.

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use std::path::Path;

use crate::kv::{Kv, Table};

const ALL: TableDefinition<&[u8], &[u8]> = TableDefinition::new("matter");

pub struct DiskKv {
    db: Database,
}

fn k(t: Table, key: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(key.len() + 1);
    v.push(t as u8);
    v.extend_from_slice(key);
    v
}

impl DiskKv {
    pub fn open(path: &Path) -> Result<Self, String> {
        let db = Database::create(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        // Make sure the table exists so a fresh database can be read.
        let w = db.begin_write().map_err(|e| e.to_string())?;
        {
            w.open_table(ALL).map_err(|e| e.to_string())?;
        }
        w.commit().map_err(|e| e.to_string())?;
        Ok(DiskKv { db })
    }

    pub fn size_bytes(&self, path: &Path) -> u64 {
        std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
    }
}

impl Kv for DiskKv {
    fn get(&self, t: Table, key: &[u8]) -> Option<Vec<u8>> {
        let r = self.db.begin_read().ok()?;
        let tbl = r.open_table(ALL).ok()?;
        let got = tbl.get(k(t, key).as_slice()).ok()?;
        got.map(|v| v.value().to_vec())
    }

    fn put(&mut self, t: Table, key: &[u8], val: &[u8]) {
        if let Ok(w) = self.db.begin_write() {
            {
                if let Ok(mut tbl) = w.open_table(ALL) {
                    let _ = tbl.insert(k(t, key).as_slice(), val);
                }
            }
            let _ = w.commit();
        }
    }

    fn del(&mut self, t: Table, key: &[u8]) {
        if let Ok(w) = self.db.begin_write() {
            {
                if let Ok(mut tbl) = w.open_table(ALL) {
                    let _ = tbl.remove(k(t, key).as_slice());
                }
            }
            let _ = w.commit();
        }
    }

    fn scan(&self, t: Table, prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
        let Ok(r) = self.db.begin_read() else { return Vec::new() };
        let Ok(tbl) = r.open_table(ALL) else { return Vec::new() };
        let from = k(t, prefix);
        let Ok(iter) = tbl.range(from.as_slice()..) else { return Vec::new() };
        iter.flatten()
            .map(|(kk, vv)| (kk.value().to_vec(), vv.value().to_vec()))
            .take_while(|(kk, _)| kk.first() == Some(&(t as u8)) && kk[1..].starts_with(prefix))
            .map(|(kk, vv)| (kk[1..].to_vec(), vv))
            .collect()
    }
}

impl DiskKv {
    /// Write a whole block's changes in one transaction. Either the block lands
    /// or it does not; the chain is never left half-applied.
    pub fn commit_batch(&mut self, writes: Vec<(Table, Vec<u8>, Option<Vec<u8>>)>) -> Result<(), String> {
        let w = self.db.begin_write().map_err(|e| e.to_string())?;
        {
            let mut tbl = w.open_table(ALL).map_err(|e| e.to_string())?;
            for (t, key, val) in writes {
                match val {
                    Some(v) => tbl.insert(k(t, &key).as_slice(), v.as_slice()).map(|_| ()),
                    None => tbl.remove(k(t, &key).as_slice()).map(|_| ()),
                }
                .map_err(|e| e.to_string())?;
            }
        }
        w.commit().map_err(|e| e.to_string())
    }
}
