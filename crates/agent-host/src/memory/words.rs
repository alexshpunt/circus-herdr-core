//! The search by words. It compares only the start of each word, so that it finds the other forms of a word too. This
//! works for each language that puts its endings at the end, such as English and Russian.

use std::collections::HashSet;

use anyhow::Result;
use rusqlite::params;

use super::{Content, Place, Record, tables};
use crate::work::Change;

const WORD_CHARS: usize = 5;
/// The search needs more time for each word, and a message can have a whole log in it. Its beginning tells what it is about.
const MOST_WORDS: usize = 200;
/// The name, the summary and the text.
const SEARCH: &str = "
    SELECT rowid FROM memory_words WHERE memory_words MATCH ? ORDER BY bm25(memory_words, 2.0, 3.0, 1.0), rowid
";

fn words(text: &str) -> impl Iterator<Item = String> {
    let words = text.split(|letter: char| !letter.is_alphanumeric()).filter(|word| !word.is_empty());
    words.map(str::to_lowercase)
}

/// What to look for. The start of a short word has its ending too, so `test` finds `tests`, and `tests` finds `test`.
fn wanted(word: &str) -> Vec<String> {
    let letters: Vec<char> = word.chars().collect();
    let start = |count: usize| format!("\"{}\"", letters.iter().take(count).collect::<String>());
    match letters.len() {
        3 => vec![start(3) + "*"],
        4 => vec![start(4) + "*", start(3)],
        5 => vec![start(5), start(4)],
        _ => vec![start(WORD_CHARS)],
    }
}

/// Each word counts once, or a word that a long message repeats would cost a search each time.
fn any_of(text: &str) -> Option<String> {
    let mut known = HashSet::new();
    let new = words(text).flat_map(|word| wanted(&word)).filter(|word| known.insert(word.clone()));
    let new: Vec<_> = new.take(MOST_WORDS).collect();
    (!new.is_empty()).then(|| new.join(" OR "))
}

pub fn add(change: &Change, record: &Record) -> Result<()> {
    let line = |text: &str| {
        let starts = words(text).map(|word| word.chars().take(WORD_CHARS).collect::<String>());
        starts.collect::<Vec<_>>().join(" ")
    };
    let content = &record.content;
    change.execute(
        "INSERT INTO memory_words (rowid, name, summary, text) VALUES (?, ?, ?, ?)",
        params![record.number, line(&content.name), line(&content.summary), line(&content.text)],
    )?;
    Ok(())
}

pub fn search(
    database: &rusqlite::Connection,
    text: &str,
    reads: impl Fn(&Place) -> bool,
    wants: impl Fn(&Content) -> bool,
    limit: usize,
) -> Result<Vec<Record>> {
    let Some(any) = any_of(text) else {
        return Ok(Vec::new());
    };
    let mut find = database.prepare_cached(SEARCH)?;
    let mut rows = find.query([any])?;
    let mut found = Vec::new();
    while let Some(row) = rows.next()? {
        let record = tables::record(database, row.get(0)?)?;
        found.extend(record.filter(|record| reads(&record.place) && wants(&record.content)));
        if found.len() == limit {
            break;
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_message_searches_each_word_once_and_has_a_limit() {
        assert_eq!(any_of("Payment, payments: PAYMENT order").as_deref(), Some("\"payme\" OR \"order\" OR \"orde\""));
        let log: String = (0..5000).map(|line| format!("{line:06} ")).collect();
        assert!(any_of(&log).is_some_and(|any| any.split(" OR ").count() <= MOST_WORDS));
        assert_eq!(any_of("..."), None);
    }
}
