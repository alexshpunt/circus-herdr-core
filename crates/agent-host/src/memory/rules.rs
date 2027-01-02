//! How the memory picks the records for a message, as the user chose it for all projects or for one.

use serde::{Deserialize, Serialize};

use super::{Content, Kind};

const MOST: usize = 5;
/// More would fill the context of the agent with each message.
pub const MAX_MOST: usize = 20;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    /// At most so many records for a message.
    pub most: usize,
    pub strictness: Strictness,
    /// Which records the user prefers, in own words. Only a decision model can read them.
    pub wishes: String,
    /// The IDs of the catalogs that give no records. A new catalog gives them.
    pub catalogs_off: Vec<String>,
    pub kinds_off: Vec<Kind>,
}

/// How sure a decision model must be. Each model has a limit of its own, and this moves it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strictness {
    /// Fewer records, and fewer wrong ones.
    Sure,
    #[default]
    Normal,
    /// More records, and more wrong ones.
    More,
}

/// What one project has in place of the choice for all projects. The projects in it have the same.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OwnRules {
    /// As `memory_model` of the settings.
    pub model: Option<String>,
    #[serde(flatten)]
    pub rules: Rules,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            most: MOST,
            strictness: Strictness::default(),
            wishes: String::new(),
            catalogs_off: Vec::new(),
            kinds_off: Vec::new(),
        }
    }
}

impl Rules {
    pub(super) fn allows(&self, content: &Content) -> bool {
        !self.catalogs_off.contains(&content.catalog) && !self.kinds_off.contains(&content.kind)
    }
}
