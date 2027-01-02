//! The search by meaning. A local model turns the name and the summary of a record into a vector, and a message that means
//! something similar gets a vector in the same direction. Each number of a vector has one byte here.

use anyhow::Result;
use rusqlite::{Connection, params};

use super::{Content, Place, Record, tables};
use crate::work::Change;

const MISSING: &str = "NOT is_deleted AND NOT EXISTS (
    SELECT 1 FROM memory_meanings AS known
    WHERE known.number = memory_records.number AND known.version = memory_records.version
) ORDER BY number LIMIT ?";
const KNOWN: &str = "
    SELECT number, meaning, project, clown FROM memory_meanings
    JOIN memory_records USING (number, version)
    JOIN memory_catalogs ON memory_catalogs.id = catalog
    WHERE NOT is_deleted
";

/// Its length does not matter, because only the order of the records counts.
#[derive(Clone, Debug)]
pub struct Meaning(Vec<u8>);

impl Meaning {
    pub fn new(numbers: &[f32]) -> Self {
        let largest = numbers.iter().fold(f32::MIN_POSITIVE, |largest, number| largest.max(number.abs()));
        let bytes = numbers.iter().map(|number| (number / largest * f32::from(i8::MAX)).round() as i8);
        Self(bytes.flat_map(i8::to_le_bytes).collect())
    }

    /// The cosine of the angle between both.
    fn likeness(&self, other: &[u8]) -> f64 {
        let (mut product, mut own, mut others) = (0, 0, 0);
        for (a, b) in self.0.iter().zip(other) {
            let (a, b) = (i64::from(a.cast_signed()), i64::from(b.cast_signed()));
            product += a * b;
            own += a * a;
            others += b * b;
        }
        product as f64 / ((own * others) as f64).sqrt().max(1.0)
    }
}

/// The records whose current version has no vector.
pub fn missing(database: &Connection, limit: u32) -> Result<Vec<Record>> {
    tables::records(database, MISSING, [limit])
}

pub fn keep(change: &Change, record: &Record, Meaning(bytes): &Meaning) -> Result<()> {
    change.execute(
        "INSERT OR REPLACE INTO memory_meanings (number, version, meaning) VALUES (?, ?, ?)",
        params![record.number, record.version, bytes],
    )?;
    Ok(())
}

/// The nearest records first.
pub fn search(
    database: &Connection,
    wanted: &Meaning,
    reads: impl Fn(&Place) -> bool,
    wants: impl Fn(&Content) -> bool,
    limit: usize,
) -> Result<Vec<Record>> {
    let mut find = database.prepare_cached(KNOWN)?;
    let mut rows = find.query([])?;
    let mut near: Vec<(f64, i64)> = Vec::new();
    while let Some(row) = rows.next()? {
        if reads(&tables::place(row)?) {
            near.push((wanted.likeness(row.get_ref(1)?.as_blob()?), row.get(0)?));
        }
    }
    near.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let records = near.into_iter().map(|(_, number)| tables::record(database, number));
    // A record that is gone is no failure.
    let known = records.filter_map(Result::transpose);
    known.filter(|record| record.as_ref().map_or(true, |record| wants(&record.content))).take(limit).collect()
}
