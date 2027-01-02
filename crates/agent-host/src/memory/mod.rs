//! What the agents know, for all their chats. A record is in a catalog, and a catalog belongs to a project or to the
//! global part. Every change keeps the version before it, so the user can undo what an agent did.
//!
//! Who can read and write what is decided by the caller, see [Rights].

mod bulk;
mod former;
mod links;
mod meaning;
mod remove;
mod rules;
mod tables;
mod words;

use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fmt::{self, Display, Formatter},
    sync::Arc,
};

use anyhow::Result;
use jiff::{Timestamp, ZonedDateTime, civil::Date};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use self::{
    bulk::{Counts, Import},
    meaning::Meaning,
    rules::{MAX_MOST, OwnRules, Rules},
    tables::MEMORY,
};
use crate::{
    list::Chat,
    work::{Change, New, Work},
};

const MAX_NAME_CHARS: usize = 100;
/// An agent gets many summaries at once.
const MAX_SUMMARY_CHARS: usize = 1000;
/// How many records of each search count for the candidates, and how much the first places weigh. Measured with 70 records
/// that belong to 30 messages.
const DEPTH: usize = 200;
/// How deep a record can stand in each list and still go to an agent without a check.
const NEAR: usize = 20;
const RANK_BASE: f64 = 20.0;

#[derive(Clone)]
pub struct Memory {
    work: Arc<Work>,
}

/// The part of the memory that a catalog belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Place {
    /// Each agent reads it.
    Global,
    /// By its row in the list. Only the agents that work in it read it.
    Project(String),
}

/// Which places the caller can use.
pub struct Rights<'a> {
    pub reads: &'a dyn Fn(&Place) -> bool,
    pub writes: &'a dyn Fn(&Place) -> bool,
}

/// Why the memory did not do it, in words for the caller. Nothing changed then.
#[derive(Debug)]
pub struct Refused(pub String);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Fact,
    /// What a book or an article says.
    Reading,
    /// How somebody understands the facts. It can be wrong while they are right.
    Interpretation,
    /// What happened on a day.
    Episode,
    Decision,
    /// What went wrong once, and how to do it right.
    Lesson,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum What {
    Added,
    Corrected,
    Moved,
    Deleted,
    Undone,
}

#[derive(Clone, Debug, Serialize)]
pub struct Catalog {
    pub id: String,
    #[serde(skip)]
    pub place: Place,
    pub name: String,
    pub description: String,
}

/// What a version of a record has.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Content {
    /// The ID of the catalog.
    pub catalog: String,
    pub name: String,
    pub summary: String,
    pub kind: Kind,
    /// The day that the record is about.
    pub date: Date,
    pub text: String,
    pub is_deleted: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Record {
    pub id: String,
    /// The agents name the record by it, such as `m12`.
    pub number: i64,
    pub version: i64,
    #[serde(skip)]
    pub place: Place,
    #[serde(flatten)]
    pub content: Content,
    /// The chat that stored it first. Nothing if it was the user.
    pub from: Option<Chat>,
    pub added: Timestamp,
}

/// One change of a record.
#[derive(Clone, Debug, Serialize)]
pub struct Step {
    pub number: i64,
    /// The version that it made.
    pub version: i64,
    pub time: Timestamp,
    pub what: What,
    /// Nothing if it was the user.
    pub by: Option<Chat>,
    pub now: Content,
    pub before: Option<Content>,
}

#[derive(Debug, Deserialize)]
pub struct Draft {
    pub catalog: String,
    /// The description of the catalog. A new catalog needs it.
    pub about: Option<String>,
    pub name: String,
    pub summary: String,
    pub kind: Kind,
    pub date: Option<Date>,
    #[serde(default)]
    pub text: String,
}

/// What a correction or a move changes. The rest stays.
#[derive(Debug, Default, Deserialize)]
pub struct Correction {
    pub catalog: Option<String>,
    pub about: Option<String>,
    pub name: Option<String>,
    pub summary: Option<String>,
    pub kind: Option<Kind>,
    pub date: Option<Date>,
    pub text: Option<String>,
}

/// The records that a record names, and those that name it.
#[derive(Debug, Default)]
pub struct Links {
    pub to: Vec<Record>,
    pub from: Vec<Record>,
}

/// A record in the version that the caller read.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Target {
    pub number: i64,
    pub version: i64,
}

impl Memory {
    pub fn new(work: Arc<Work>) -> Self {
        Self { work }
    }

    /// Only catalogs that have a record. An empty one is not worth a look.
    pub fn catalogs(&self) -> Result<Vec<(Catalog, i64)>> {
        self.work.read(tables::filled_catalogs)
    }

    /// Also an empty one, by its ID.
    pub fn catalog(&self, id: &str) -> Result<Catalog> {
        self.work.read(|database| tables::catalog(database, id))
    }

    /// All records that are not deleted, by the name.
    pub fn records(&self) -> Result<Vec<Record>> {
        self.work.read(|database| tables::records(database, "NOT is_deleted ORDER BY name, number", []))
    }

    /// Also a deleted one.
    pub fn record(&self, number: i64) -> Result<Option<Record>> {
        self.work.read(|database| tables::record(database, number))
    }

    /// Without the deleted ones.
    pub fn links(&self, record: &Record) -> Result<Links> {
        self.work.read(|database| links::of(database, record))
    }

    /// The changes of one record or of all, the newest first.
    pub fn steps(&self, number: Option<i64>, limit: u32) -> Result<Vec<Step>> {
        self.work.read(|database| tables::steps(database, number, limit))
    }

    /// The records with one of these words, the best one first.
    pub fn search(&self, text: &str, reads: impl Fn(&Place) -> bool, limit: usize) -> Result<Vec<Record>> {
        self.work.read(|database| words::search(database, text, reads, |_| true, limit))
    }

    /// The records that can help with a message, the likely ones first. Without a meaning, only the words count.
    pub fn candidates(
        &self,
        message: &str,
        meaning: Option<&Meaning>,
        reads: impl Fn(&Place) -> bool,
        rules: &Rules,
        limit: usize,
    ) -> Result<Vec<Record>> {
        let wants = |content: &Content| rules.allows(content);
        self.work.read(|database| {
            let by_words = words::search(database, message, &reads, wants, DEPTH)?;
            let by_meaning =
                meaning.map(|meaning| meaning::search(database, meaning, &reads, wants, DEPTH)).transpose()?;
            let mut scored: BTreeMap<i64, (f64, Record)> = BTreeMap::new();
            for found in [by_words, by_meaning.unwrap_or_default()] {
                for (rank, record) in (1..).zip(found) {
                    scored.entry(record.number).or_insert((0.0, record)).0 += 1.0 / (RANK_BASE + f64::from(rank));
                }
            }
            let mut scored: Vec<_> = scored.into_values().collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            Ok(scored.into_iter().take(limit).map(|(_, record)| record).collect())
        })
    }

    /// The records that nobody has to check: the nearest ones by words, which are also near by meaning if the meaning is
    /// known. In a measurement with 30 messages this left 66 wrong records of 118 and found 27 of 32 right ones.
    pub fn likely(
        &self,
        message: &str,
        meaning: Option<&Meaning>,
        reads: impl Fn(&Place) -> bool,
        rules: &Rules,
        limit: usize,
    ) -> Result<Vec<Record>> {
        let wants = |content: &Content| rules.allows(content);
        let (by_words, by_meaning) = self.work.read(|database| {
            let by_words = words::search(database, message, &reads, wants, NEAR)?;
            let by_meaning =
                meaning.map(|meaning| meaning::search(database, meaning, &reads, wants, NEAR)).transpose()?;
            Ok((by_words, by_meaning))
        })?;
        let numbers = |records: &[Record]| records.iter().map(|record| record.number).collect::<HashSet<_>>();
        let (near, alike) = (numbers(&by_words), by_meaning.as_deref().map(numbers));
        let is_likely = |number: &i64| {
            near.contains(number) && alike.as_ref().is_none_or(|alike: &HashSet<i64>| alike.contains(number))
        };
        let mut found = self.candidates(message, meaning, reads, rules, 2 * NEAR)?;
        found.retain(|record| is_likely(&record.number));
        found.truncate(limit);
        Ok(found)
    }

    pub fn has_records(&self) -> Result<bool> {
        self.work.read(|database| Ok(!tables::records(database, "NOT is_deleted LIMIT 1", [])?.is_empty()))
    }

    /// The records that the search by meaning does not know yet.
    pub fn without_meaning(&self, limit: u32) -> Result<Vec<Record>> {
        self.work.read(|database| meaning::missing(database, limit))
    }

    pub fn keep_meanings(&self, meanings: &[(Record, Meaning)]) -> Result<()> {
        self.work.change(&MEMORY, |change| {
            meanings.iter().try_for_each(|(record, meaning)| meaning::keep(change, record, meaning))
        })
    }

    pub fn add(&self, by: Option<&Chat>, rights: &Rights, place: &Place, draft: Draft) -> Result<Record> {
        self.work.change(&MEMORY, |change| {
            if !(rights.writes)(place) {
                return Err(Refused::closed().into());
            }
            let catalog = open_catalog(change, place, &draft.catalog, draft.about.as_deref())?;
            let mut content = Content {
                catalog: catalog.id,
                name: draft.name,
                summary: draft.summary,
                kind: draft.kind,
                date: draft.date.unwrap_or_else(|| ZonedDateTime::now().date()),
                text: draft.text,
                is_deleted: false,
            }
            .checked()?;
            content.text = links::Names::of(change, place)?.to_numbers(&content.text);
            refuse_twin(change, None, &content)?;
            let targets = links::targets(change, None, &content.text, rights)?;
            let New { id, version } = change.add();
            let record = Record {
                number: tables::next_number(change)?,
                id,
                version,
                place: place.clone(),
                content,
                from: by.cloned(),
                added: Timestamp::now(),
            };
            tables::insert(change, &record)?;
            keep(change, &record, What::Added, by, &targets)?;
            Ok(record)
        })
    }

    /// `to` moves the record to another place.
    pub fn correct(
        &self,
        by: Option<&Chat>,
        rights: &Rights,
        target: Target,
        to: Option<&Place>,
        new: Correction,
    ) -> Result<Record> {
        self.work.change(&MEMORY, |change| {
            let mut record = writable(change, rights, target.number)?;
            if record.content.is_deleted {
                return Err(Refused(format!("m{} is deleted. Undo that first", target.number)).into());
            }
            record.version = change.replace("memory_records", &record.id, target.version)?;
            let place = to.unwrap_or(&record.place).clone();
            if !(rights.writes)(&place) {
                return Err(Refused::closed().into());
            }

            let old = record.content.clone();
            let name = match new.catalog {
                Some(name) => name,
                None => tables::catalog(change, &old.catalog)?.name,
            };
            let mut content = Content {
                catalog: open_catalog(change, &place, &name, new.about.as_deref())?.id,
                name: new.name.unwrap_or_else(|| old.name.clone()),
                summary: new.summary.unwrap_or_else(|| old.summary.clone()),
                kind: new.kind.unwrap_or(old.kind),
                date: new.date.unwrap_or(old.date),
                text: new.text.unwrap_or_else(|| old.text.clone()),
                is_deleted: false,
            }
            .checked()?;
            content.text = links::Names::of(change, &place)?.to_numbers(&content.text);
            if content == old {
                return Err(Refused(format!("m{} has all this already", target.number)).into());
            }
            refuse_twin(change, Some(&record), &content)?;
            let targets = links::targets(change, Some(&record), &content.text, rights)?;
            let is_only_moved = Content { catalog: old.catalog.clone(), ..content.clone() } == old;
            (record.place, record.content) = (place, content);
            keep(change, &record, if is_only_moved { What::Moved } else { What::Corrected }, by, &targets)?;
            Ok(record)
        })
    }

    pub fn delete(&self, by: Option<&Chat>, rights: &Rights, target: Target) -> Result<Record> {
        self.work.change(&MEMORY, |change| {
            let mut record = writable(change, rights, target.number)?;
            if record.content.is_deleted {
                return Err(Refused(format!("m{} is deleted already", target.number)).into());
            }
            record.version = change.replace("memory_records", &record.id, target.version)?;
            record.content.is_deleted = true;
            let targets = links::stored(change, &record.id)?;
            keep(change, &record, What::Deleted, by, &targets)?;
            Ok(record)
        })
    }

    /// Takes back the change that made this version. It is a change too, so a second undo brings the first one back.
    pub fn undo(&self, by: Option<&Chat>, rights: &Rights, target: Target) -> Result<Record> {
        self.work.change(&MEMORY, |change| {
            let mut record = writable(change, rights, target.number)?;
            record.version = change.replace("memory_records", &record.id, target.version)?;
            match tables::version_before(change, &record.id, target.version)? {
                Some(content) => {
                    record.place = tables::catalog(change, &content.catalog)?.place;
                    record.content = content;
                }
                None => record.content.is_deleted = true,
            }
            if !(rights.writes)(&record.place) {
                return Err(Refused::closed().into());
            }
            // It had these links before, so they need no check.
            let targets = links::known(change, &record.content.text)?;
            keep(change, &record, What::Undone, by, &targets)?;
            Ok(record)
        })
    }

    pub fn change_catalog(
        &self,
        rights: &Rights,
        place: &Place,
        name: &str,
        new_name: Option<&str>,
        about: Option<&str>,
    ) -> Result<Catalog> {
        self.work.change(&MEMORY, |change| {
            if !(rights.writes)(place) {
                return Err(Refused::closed().into());
            }
            let found = tables::catalog_with(change, place, name)?;
            let mut catalog = found.ok_or_else(|| Refused(format!("There is no catalog {name}")))?;
            if let Some(new) = new_name {
                let new = checked_catalog(new)?;
                let twin = tables::catalog_with(change, place, &new)?.filter(|twin| twin.id != catalog.id);
                if twin.is_some() {
                    return Err(Refused(format!("There is a catalog {new} already")).into());
                }
                catalog.name = new;
            }
            if let Some(about) = about {
                catalog.description = line("The description of a catalog", about, MAX_SUMMARY_CHARS)?;
            }
            tables::save_catalog(change, &catalog)?;
            Ok(catalog)
        })
    }
}

impl Refused {
    fn closed() -> Self {
        Self("You can write only to the memory of your own project and to the global memory".to_owned())
    }

    /// The same for a record that is not there and for one that is closed.
    pub fn missing(number: i64) -> Self {
        Self(format!("There is no record m{number} that you can read"))
    }
}

impl Display for Refused {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for Refused {}

impl Content {
    fn checked(mut self) -> Result<Self> {
        self.name = line("The name", &self.name, MAX_NAME_CHARS)?;
        self.summary = line("The summary", &self.summary, MAX_SUMMARY_CHARS)?;
        Ok(self)
    }
}

/// Such as `fact`, for the database.
fn word(value: impl Serialize) -> Result<String> {
    match serde_json::to_value(value)? {
        Value::String(word) => Ok(word),
        other => anyhow::bail!("{other} is no word"),
    }
}

fn line(what: &str, text: &str, limit: usize) -> Result<String> {
    let text = text.trim();
    let why = if text.is_empty() {
        "is missing".to_owned()
    } else if text.contains(['\n', '\r']) {
        "must be one line".to_owned()
    } else if text.chars().count() > limit {
        format!("can have {limit} characters")
    } else {
        return Ok(text.to_owned());
    };
    Err(Refused(format!("{what} {why}")).into())
}

fn checked_catalog(name: &str) -> Result<String> {
    let name = line("The name of a catalog", name, MAX_NAME_CHARS)?;
    if name.contains(['/', '\\']) {
        return Err(Refused("A catalog has no catalogs in it, so its name cannot have a slash".to_owned()).into());
    }
    Ok(name)
}

/// The catalog with this name. A new one needs a description. An empty one takes a new description, because nobody sees the
/// old one any more.
fn open_catalog(change: &mut Change, place: &Place, name: &str, about: Option<&str>) -> Result<Catalog> {
    let name = checked_catalog(name)?;
    let found = tables::catalog_with(change, place, &name)?;
    if let Some(catalog) = &found
        && (about.is_none() || tables::has_records(change, &catalog.id)?)
    {
        return Ok(catalog.clone());
    }
    let Some(about) = about else {
        let all = tables::catalog_names(change, place)?;
        let known = if all.is_empty() { String::new() } else { format!(" The catalogs are {}.", all.join(", ")) };
        let how = "To make it, tell with --about what belongs into it.";
        return Err(Refused(format!("There is no catalog {name}. {how}{known}")).into());
    };
    let about = line("The description of a catalog", about, MAX_SUMMARY_CHARS)?;
    let Some(catalog) = found else { return tables::add_catalog(change, place, name, about) };
    let catalog = Catalog { name, description: about, ..catalog };
    tables::save_catalog(change, &catalog)?;
    Ok(catalog)
}

fn writable(database: &Connection, rights: &Rights, number: i64) -> Result<Record> {
    let record = tables::record(database, number)?.filter(|record| (rights.reads)(&record.place));
    let record = record.ok_or_else(|| Refused::missing(number))?;
    if (rights.writes)(&record.place) { Ok(record) } else { Err(Refused::closed().into()) }
}

/// Two chats often learn the same. An undo can make a twin, and that one can still change all but its name and place.
fn refuse_twin(database: &Connection, own: Option<&Record>, content: &Content) -> Result<()> {
    if own.is_some_and(|own| own.content.name == content.name && own.content.catalog == content.catalog) {
        return Ok(());
    }
    let name = content.name.to_lowercase();
    let all = tables::records(database, "NOT is_deleted AND catalog = ?", [&content.catalog])?;
    let is_twin =
        |record: &&Record| own.is_none_or(|own| own.id != record.id) && record.content.name.to_lowercase() == name;
    match all.iter().find(is_twin) {
        None => Ok(()),
        Some(Record { number, content: Content { summary, .. }, .. }) => Err(Refused(format!(
            "This catalog has a record with this name already, m{number}: {summary}. Correct that one, or take another name"
        ))
        .into()),
    }
}

/// Stores the new version with its links and its words.
fn keep(change: &Change, record: &Record, what: What, by: Option<&Chat>, targets: &[String]) -> Result<()> {
    tables::save(change, record, what, by)?;
    links::save(change, &record.id, targets)?;
    change.execute("DELETE FROM memory_words WHERE rowid = ?", params![record.number])?;
    if record.content.is_deleted { Ok(()) } else { words::add(change, record) }
}
