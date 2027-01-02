//! What the user chose for the lines about the work, for the extensions and for helpers. The file belongs to the
//! machine, as the history does.

use std::{
    collections::BTreeMap,
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::watch;

use super::models::small_model;
use crate::{
    list::Reads,
    memory::{OwnRules, Rules},
    profiles::Profile,
    stored::write_json,
};

const PART_SIZE: NonZeroUsize = NonZeroUsize::new(10).unwrap();
/// A line needs little thought.
const FIRST_EFFORT: &str = "low";

/// In place of a decision model: an agent gets no records by itself.
pub const NOBODY: &str = "nobody";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub summaries: Summaries,
    /// The user's instructions for all agents on this host.
    pub instructions: String,
    /// The names of the extensions that the user turned off.
    pub extensions_off: Vec<String>,
    /// In the order of the user.
    pub profiles: Vec<Profile>,
    /// Whether Pi asks the providers of its models for the limits of the account.
    pub provider_limits: bool,
    /// The IDs of the agents that work with [`crate::codemode`] in place of their own tools.
    pub codemode_agents: Vec<String>,
    /// Which chats an agent finds with `circus history`.
    pub agents_read: Reads,
    /// Whether an agent gets records of the memory with each message of the user, while there is a model for it. A chat
    /// can have its own choice in the list.
    pub memory_recall: bool,
    /// What picks the records of the memory for a message: a decision model by its ID, see `decisions.mjs`, or [NOBODY].
    /// Without a choice, this computer picks them itself and nothing goes to a service.
    pub memory_model: Option<String>,
    pub memory_rules: Rules,
    /// The projects with a choice of their own, by their rows in the list.
    pub memory_projects: BTreeMap<String, OwnRules>,
    /// The options of a new session by the ID of the agent and of the option. One that is not here keeps the value of the
    /// agent. The model and the effort are not here, because the user chooses them for each chat.
    pub agent_options: BTreeMap<String, BTreeMap<String, Value>>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            summaries: Summaries::default(),
            instructions: String::new(),
            extensions_off: Vec::new(),
            profiles: Vec::new(),
            provider_limits: true,
            codemode_agents: Vec::new(),
            agents_read: Reads::All,
            memory_recall: true,
            memory_model: None,
            memory_rules: Rules::default(),
            memory_projects: BTreeMap::new(),
            agent_options: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Summaries {
    pub enabled: bool,
    /// Without it, the host uses its own.
    pub prompt: Option<String>,
    /// A block with more calls gets a line for each part with this number of calls.
    pub part_size: NonZeroUsize,
    pub agents: BTreeMap<String, Choice>,
}

impl Default for Summaries {
    fn default() -> Self {
        Self { enabled: true, prompt: None, part_size: PART_SIZE, agents: BTreeMap::new() }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub model: String,
    pub effort: String,
    /// Stands in place of the common prompt.
    #[serde(default)]
    pub prompt: Option<String>,
}

pub struct SettingsFile {
    path: PathBuf,
    /// When the file changed last, as far as we know.
    changed: Mutex<Option<SystemTime>>,
    current: watch::Sender<Settings>,
}

fn read(path: &Path) -> Result<Settings> {
    let context = || format!("read {}", path.display());
    serde_json::from_str(&fs::read_to_string(path).with_context(context)?).with_context(context)
}

fn time_of(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|facts| facts.modified()).ok()
}

impl SettingsFile {
    pub fn open(path: &Path) -> Result<Self> {
        let settings = if path.exists() { read(path)? } else { Settings::default() };
        let changed = Mutex::new(time_of(path));
        Ok(Self { path: path.to_owned(), changed, current: watch::Sender::new(settings) })
    }

    /// An agent or the user can edit the file while the host runs. A file with a mistake changes nothing.
    fn look(&self) {
        let now = time_of(&self.path);
        let mut changed = self.changed.lock().expect("no code panics while it holds the time");
        if now.is_none() || now == *changed {
            return;
        }
        *changed = now;
        match read(&self.path) {
            Ok(settings) => {
                self.current.send_replace(settings);
            }
            Err(error) => eprintln!("The settings stay as they were: {error:#}"),
        }
    }

    pub fn get(&self) -> Settings {
        self.look();
        self.current.borrow().clone()
    }

    pub fn follow(&self) -> watch::Receiver<Settings> {
        self.current.subscribe()
    }

    pub fn set(&self, settings: Settings) -> Result<()> {
        let mut changed = self.changed.lock().expect("no code panics while it holds the time");
        write_json(&self.path, &settings)?;
        *changed = time_of(&self.path);
        self.current.send_replace(settings);
        Ok(())
    }

    pub fn set_instructions(&self, text: &str) -> Result<()> {
        self.set(Settings { instructions: text.to_owned(), ..self.get() })
    }

    pub fn forget_projects(&self, projects: &[String]) -> Result<()> {
        let mut settings = self.get();
        let count = settings.memory_projects.len();
        settings.memory_projects.retain(|project, _| !projects.contains(project));
        if settings.memory_projects.len() == count { Ok(()) } else { self.set(settings) }
    }

    /// Chooses a small model for an agent when it tells its models for the first time.
    pub fn learn(&self, agent: &str, options: &serde_json::Value) -> Result<()> {
        let mut settings = self.get();
        if settings.summaries.agents.contains_key(agent) {
            return Ok(());
        }
        let Some(model) = small_model(options) else {
            return Ok(());
        };
        let choice = Choice { model, effort: FIRST_EFFORT.to_owned(), prompt: None };
        settings.summaries.agents.insert(agent.to_owned(), choice);
        self.set(settings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edit_of_the_file_counts_at_once_and_a_broken_one_does_not() {
        let path = std::env::temp_dir().join(format!("circus-settings-{}.json", std::process::id()));
        let file = SettingsFile::open(&path).unwrap();
        file.set(Settings::default()).unwrap();
        let edit = |text: &str, second| {
            fs::write(&path, text).unwrap();
            let time = SystemTime::now() + std::time::Duration::from_secs(second);
            fs::File::options().write(true).open(&path).unwrap().set_modified(time).unwrap();
        };
        edit(r#"{ "extensions_off": ["board"] }"#, 1);
        assert_eq!(file.get().extensions_off, ["board"]);
        edit("{", 2);
        assert_eq!(file.get().extensions_off, ["board"]);
        fs::remove_file(&path).unwrap();
    }
}
