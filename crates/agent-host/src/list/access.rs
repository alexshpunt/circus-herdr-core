//! Who can read the projects of the user. A private project closes itself and all that is in it to every agent outside
//! of it. The memory, the search and all copies ask only here.

use std::collections::HashMap;

use anyhow::Result;
use jiff::Timestamp;
use rusqlite::Row;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::List;
use crate::{
    history::{ClosedChat, Owner},
    keeper::{Helper, Keepers, Knock},
};

/// An answer to an agent has this text when [View::has_closed_to] says so. It is the same whether a private project has
/// what the agent looked for or not, and it names nothing.
pub const LEFT_OUT: &str = "Private projects were left out.";

/// The later one of two rows with the same chat counts: the one in the list, or else the one that was removed last.
const PLACES: &str = "
    SELECT id, parent, identity, private, 0 AS is_there, rev, 0 AS is_project, NULL AS name,
        NULL AS recall, NULL AS former
    FROM removed
    UNION ALL
    SELECT id, parent, identity, kind = 'project' AND COALESCE(fields ->> 'private' = 1, 0), 1, rev, kind = 'project',
        fields ->> 'name', fields ->> 'recall' = 'on', fields -> 'former'
    FROM rows
    ORDER BY is_there, rev
";

/// The project of all clowns that are in no other one. It has no row in the list, and an older host shows it to no agent.
pub const CLOWNS: &str = "clowns";
const PRIVATE_CLOWN: &str = "private-clown:";

/// The private place of the clown with this ID, above its chat. It is in [CLOWNS], and only what is in it can read it.
pub fn private_clown(id: &str) -> String {
    format!("{PRIVATE_CLOWN}{id}")
}

/// A chat of this computer.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Chat {
    pub agent: String,
    pub session: String,
}

/// The session that a chat had with another agent before.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Former {
    #[serde(flatten)]
    pub chat: Chat,
    /// When the chat went on with another agent. A session to which a chat comes back is there once for each time, and
    /// this tells which of its turns belong to which time. Nothing for a session that the chat left before it had this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until: Option<Timestamp>,
}

/// A chat of a clown, or of a run of its routines.
#[derive(Clone, Debug)]
pub struct ClownChat {
    pub chat: Chat,
    /// The row of the project of the clown, [CLOWNS], or [private_clown] of a clown that keeps its chat closed.
    pub project: String,
    /// For a former chat of the clown, its present one.
    pub present: Option<Chat>,
}

/// Who wants to read something.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Caller {
    /// Reads everything.
    User,
    /// Reads what an agent of its project can read, and always itself.
    Agent(Chat),
    /// Reads what an agent with a new chat in this project can read. The text is the row of the project.
    Inside(String),
    /// Counts as an agent of another project.
    Unknown,
}

/// Which chats the user lets the agents read. A private project stays closed with each of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reads {
    /// Only the own chat of the agent.
    Own,
    /// All chats in the project of the agent, and in the projects inside of it.
    Project,
    #[default]
    All,
}

/// Whether the caller can read it. Only `Open` is a yes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Open,
    Private,
    /// Nobody knows its project, so it can be in a private one.
    Unknown,
}

/// The projects as they are now. Make a new one for each request, because the user can move a chat at any time.
pub struct View {
    places: HashMap<String, Place>,
    chats: HashMap<String, String>,
    /// The owner of each helper.
    owners: HashMap<Chat, Chat>,
    /// The projects of clowns.
    homes: HashMap<Chat, String>,
    /// The present session of the chat of each former one.
    present: HashMap<Chat, Chat>,
}

/// A former session as the windows write it into the row of its chat.
#[derive(Deserialize)]
struct InRow {
    harness: String,
    session: String,
}

struct Place {
    parent: Option<String>,
    /// Nothing for a row that an older host removed, because it kept only the ID.
    is_private: Option<bool>,
    /// Whether the row is in the list now.
    is_there: bool,
    is_project: bool,
    name: Option<String>,
    /// Whether the agent of this chat gets records with each message of the user. Without a choice, the settings decide.
    recall: Option<bool>,
}

/// Where the agent of a chat works.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home<'a> {
    /// The row of the nearest project.
    Project(&'a str),
    /// The chat is in the list, but in no project.
    Alone,
    Unknown,
}

impl From<Knock> for Chat {
    fn from(Knock { agent, session, .. }: Knock) -> Self {
        Self { agent, session }
    }
}

impl Chat {
    /// How the windows name it in the list. The empty text is this computer.
    pub(super) fn identity(&self) -> String {
        json!(["", self.agent, self.session]).to_string()
    }

    /// Nothing for a chat of another computer.
    pub(super) fn of_identity(text: &str) -> Option<Self> {
        Self::on_machine("", text)
    }

    /// Nothing for a chat that is not on this machine.
    fn on_machine(machine: &str, identity: &str) -> Option<Self> {
        let (computer, agent, session): (String, String, String) = serde_json::from_str(identity).ok()?;
        (computer == machine).then_some(Self { agent, session })
    }
}

impl Caller {
    /// The agent that calls from this terminal.
    pub fn in_terminal(keepers: &Keepers, terminal: Option<&str>) -> Self {
        let chat = terminal.and_then(|terminal| keepers.session_in(terminal));
        chat.map_or(Self::Unknown, |chat| Self::Agent(chat.into()))
    }

    pub fn chat(&self) -> Option<&Chat> {
        match self {
            Self::Agent(chat) => Some(chat),
            Self::User | Self::Inside(_) | Self::Unknown => None,
        }
    }
}

impl List {
    /// A window can be away, and then a helper has no row in the list. So `helpers` of the keepers and `closed` of the
    /// history tell the owners.
    pub fn view(&self, helpers: Vec<Helper>, closed: Vec<ClosedChat>) -> Result<View> {
        let closed = closed.into_iter().filter_map(|chat| {
            let Owner { agent, session } = chat.about.owner?;
            Some((Chat { agent: chat.agent, session: chat.session }, Chat { agent, session }))
        });
        let helpers = helpers.into_iter().filter_map(|helper| Some((helper.session.into(), helper.owner?.into())));
        // A helper that works again counts as it is now.
        let owners = closed.chain(helpers).collect();
        self.file.with(|database| {
            let mut view = View {
                places: HashMap::new(),
                chats: HashMap::new(),
                owners,
                homes: HashMap::new(),
                present: HashMap::new(),
            };
            let mut find = database.prepare_cached(PLACES)?;
            let mut rows = find.query([])?;
            let mut former = Vec::new();
            while let Some(row) = rows.next()? {
                view.take(row, &mut former)?;
            }
            for (chat, of) in former {
                view.take_former(&chat, &of);
            }
            Ok(view)
        })
    }
}

impl View {
    /// `homes`: the chats of the clowns with the rows of the projects to which they are bound, or with [CLOWNS]. The list
    /// shows a clown apart from the projects, so its record tells the project, also when its chat has a row of its own.
    pub fn with_homes(mut self, homes: Vec<ClownChat>) -> Self {
        let clowns = Place {
            parent: None,
            is_private: Some(false),
            is_there: false,
            is_project: true,
            name: Some("Clowns".to_owned()),
            recall: None,
        };
        self.places.insert(CLOWNS.to_owned(), clowns);
        for ClownChat { chat, project, present } in homes {
            if let Some(present) = present {
                self.present.insert(chat.clone(), present);
            }
            if project.starts_with(PRIVATE_CLOWN) {
                // A private place of its own, above its chat and so above its helpers too.
                let closed = Place {
                    parent: Some(CLOWNS.to_owned()),
                    is_private: Some(true),
                    is_there: false,
                    is_project: false,
                    name: None,
                    recall: None,
                };
                self.places.insert(project.clone(), closed);
            }
            if project != CLOWNS {
                let row = self.chats.get(&chat.identity()).and_then(|row| self.places.get_mut(row));
                if let Some(row) = row {
                    row.parent = Some(project.clone());
                }
            }
            self.homes.insert(chat, project);
        }
        self
    }

    /// `former` gets the former sessions of the row, each with the identity of the row.
    fn take(&mut self, row: &Row, former: &mut Vec<(Chat, String)>) -> Result<()> {
        let id: String = row.get(0)?;
        let sessions: Option<String> = row.get(9)?;
        if let Some(identity) = row.get::<_, Option<String>>(2)? {
            self.chats.insert(identity.clone(), id.clone());
            // A window of a later version can write another list.
            let sessions = sessions.and_then(|sessions| serde_json::from_str::<Vec<InRow>>(&sessions).ok());
            let chats =
                sessions.into_iter().flatten().map(|InRow { harness, session }| Chat { agent: harness, session });
            former.extend(chats.map(|chat| (chat, identity.clone())));
        }
        let place = Place {
            parent: row.get(1)?,
            is_private: row.get(3)?,
            is_there: row.get(4)?,
            is_project: row.get(6)?,
            name: row.get(7)?,
            recall: row.get(8)?,
        };
        self.places.insert(id, place);
        Ok(())
    }

    /// The session counts as the chat with this identity now.
    fn take_former(&mut self, chat: &Chat, of: &str) {
        let Some(present) = Chat::of_identity(of).filter(|present| present != chat) else { return };
        if self.is_listed(chat) {
            return;
        }
        let row = self.chats[of].clone();
        self.chats.insert(chat.identity(), row);
        self.present.insert(chat.clone(), present);
    }

    /// `id` is the row of the project in the list.
    pub fn project(&self, caller: &Caller, id: &str) -> Access {
        self.access(caller, self.way_up(id))
    }

    pub fn chat(&self, caller: &Caller, chat: &Chat) -> Access {
        if caller.chat() == Some(chat) { Access::Open } else { self.access(caller, self.way_to(chat)) }
    }

    /// Whether the caller can read the chat when the user lets the agents read only so much.
    pub fn lets_read(&self, caller: &Caller, chat: &Chat, reads: Reads) -> bool {
        let is_within = match (reads, caller) {
            (Reads::All, _) | (_, Caller::User) => true,
            (_, Caller::Agent(own)) if own == chat || self.present.get(chat) == Some(own) => true,
            (Reads::Project, Caller::Agent(own)) => self
                .project_of(own)
                .is_some_and(|(project, _)| self.way_to(chat).is_some_and(|way| way.contains(&project))),
            _ => false,
        };
        is_within && self.chat(caller, chat) == Access::Open
    }

    /// The row of the nearest project around the chat, and its name.
    pub fn project_of(&self, chat: &Chat) -> Option<(&str, &str)> {
        let way = self.way_to(chat)?;
        let id = way.into_iter().find(|id| self.places[*id].is_project)?;
        Some((id, self.places[id].name.as_deref().unwrap_or_default()))
    }

    /// The rows of all projects around the chat, the nearest one first.
    pub fn projects_around(&self, chat: &Chat) -> Vec<String> {
        self.only_projects(self.way_to(chat))
    }

    /// The same for who wants to read something.
    pub fn projects_around_caller(&self, caller: &Caller) -> Vec<String> {
        match caller {
            Caller::Agent(chat) => self.projects_around(chat),
            Caller::Inside(project) => self.projects_above(project),
            Caller::User | Caller::Unknown => Vec::new(),
        }
    }

    /// The chats in the list that work on another machine, each with the row of its nearest project.
    pub fn chats_on(&self, machine: &str) -> Vec<(Chat, Option<String>)> {
        let there = self.chats.iter().filter(|(_, row)| self.places[*row].is_there);
        let chats = there.filter_map(|(identity, row)| {
            Some((Chat::on_machine(machine, identity)?, self.projects_above(row).into_iter().next()))
        });
        let mut chats: Vec<_> = chats.collect();
        // The same list gives the same answer.
        chats.sort_by(|(one, _), (other, _)| (&one.agent, &one.session).cmp(&(&other.agent, &other.session)));
        chats
    }

    /// The same for a project, which is the first one itself.
    pub fn projects_above(&self, id: &str) -> Vec<String> {
        self.only_projects(self.way_up(id))
    }

    fn only_projects(&self, way: Option<Vec<&str>>) -> Vec<String> {
        let way = way.unwrap_or_default().into_iter();
        way.filter(|id| self.places[*id].is_project).map(str::to_owned).collect()
    }

    pub fn has_private(&self, rows: &[String]) -> bool {
        rows.iter().any(|id| self.places.get(id).is_some_and(|place| place.is_private == Some(true)))
    }

    /// The project and those around it, the nearest one first. They end at a private one: what is in it does not get into
    /// the projects around it. The last one shares its tasks with all of them.
    pub fn shared_projects(&self, id: &str) -> Vec<&str> {
        let mut shared = Vec::new();
        for id in self.way_up(id).unwrap_or_default().into_iter().filter(|id| self.places[*id].is_project) {
            shared.push(id);
            if self.places[id].is_private == Some(true) {
                break;
            }
        }
        shared
    }

    /// The outermost project that shares with this one.
    pub fn whole_of<'a>(&'a self, id: &'a str) -> &'a str {
        self.shared_projects(id).last().copied().unwrap_or(id)
    }

    pub fn is_part_of(&self, id: &str, whole: &str) -> bool {
        id == whole || self.shared_projects(id).contains(&whole)
    }

    pub fn home_of(&self, chat: &Chat) -> Home<'_> {
        match self.way_to(chat) {
            None => Home::Unknown,
            Some(_) => self.project_of(chat).map_or(Home::Alone, |(id, _)| Home::Project(id)),
        }
    }

    pub fn name_of_project(&self, id: &str) -> Option<&str> {
        self.places.get(id)?.name.as_deref()
    }

    /// Whether the caller can read what the agents know about the project. An agent reads only the memory of the projects
    /// that belong together with its own. A narrow `reads` leaves the own project and those inside of it, because the
    /// memory is there for all chats of a project.
    pub fn lets_read_memory(&self, caller: &Caller, id: &str, reads: Reads) -> bool {
        let own = match caller {
            Caller::User => return true,
            Caller::Unknown => None,
            Caller::Agent(chat) => self.project_of(chat).map(|(own, _)| own),
            Caller::Inside(project) => Some(project.as_str()),
        };
        let is_within = own.is_some_and(|own| match reads {
            Reads::All => self.is_part_of(id, self.whole_of(own)),
            Reads::Own | Reads::Project => self.way_up(id).is_some_and(|way| way.contains(&own)),
        });
        is_within && self.project(caller, id) == Access::Open
    }

    /// The names of all projects around the chat. The nearest one is the first.
    pub fn projects_of(&self, chat: &Chat) -> Vec<&str> {
        let way = self.way_to(chat).unwrap_or_default();
        way.into_iter()
            .filter_map(|id| Some(&self.places[id]).filter(|place| place.is_project)?.name.as_deref())
            .collect()
    }

    /// The row and the name of each project in the list.
    pub fn projects(&self) -> impl Iterator<Item = (&str, &str)> {
        let there = self.places.iter().filter(|(_, place)| place.is_there && place.is_project);
        there.map(|(id, place)| (id.as_str(), place.name.as_deref().unwrap_or_default()))
    }

    /// The name of the chat, if it is in the list.
    pub fn name_of(&self, chat: &Chat) -> Option<&str> {
        self.places[self.chats.get(&chat.identity())?].name.as_deref()
    }

    /// What the user chose for this chat alone, see [Place::recall].
    pub fn recalls(&self, chat: &Chat) -> Option<bool> {
        self.places[self.chats.get(&chat.identity())?].recall
    }

    /// Whether the user turned the records on for a chat, also when the settings have them off.
    pub fn has_recall(&self) -> bool {
        self.places.values().any(|place| place.is_there && place.recall == Some(true))
    }

    /// Whether the list has or had a row for the chat.
    pub fn was_listed(&self, chat: &Chat) -> bool {
        self.chats.contains_key(&chat.identity())
    }

    pub fn is_listed(&self, chat: &Chat) -> bool {
        self.chats.get(&chat.identity()).is_some_and(|id| self.places[id].is_there)
    }

    /// Whether the answer to this caller must say [LEFT_OUT].
    pub fn has_closed_to(&self, caller: &Caller) -> bool {
        let mut private = self.places.iter().filter(|(_, place)| place.is_private == Some(true));
        private.any(|(id, _)| self.project(caller, id) != Access::Open)
    }

    fn access(&self, caller: &Caller, way: Option<Vec<&str>>) -> Access {
        let around = match caller {
            Caller::User => return Access::Open,
            Caller::Agent(chat) => self.way_to(chat),
            Caller::Inside(project) => self.way_up(project),
            Caller::Unknown => None,
        }
        .unwrap_or_default();
        let Some(way) = way else { return Access::Unknown };
        let mut private = way.into_iter().filter(|id| self.places[*id].is_private == Some(true));
        if private.all(|id| around.contains(&id)) { Access::Open } else { Access::Private }
    }

    /// The row of the chat, or of the nearest owner that has one, and all rows around it.
    fn way_to(&self, chat: &Chat) -> Option<Vec<&str>> {
        self.with_owners(chat).into_iter().find_map(|chat| {
            let home = self.homes.get(chat);
            let row = self.chats.get(&chat.identity()).filter(|_| home.is_none_or(|home| home != CLOWNS));
            row.or(home).map(|row| self.way_up(row))
        })?
    }

    /// The chat and the agents that started it, the nearest one first.
    pub fn with_owners<'a>(&'a self, chat: &'a Chat) -> Vec<&'a Chat> {
        let mut all = vec![chat];
        while let Some(owner) = self.owners.get(all[all.len() - 1]).filter(|owner| !all.contains(owner)) {
            all.push(owner);
        }
        all
    }

    /// The row and all rows around it. Nothing if one of them is not known.
    fn way_up<'a>(&'a self, id: &str) -> Option<Vec<&'a str>> {
        let (mut way, mut next) = (Vec::new(), Some(id));
        while let Some(id) = next {
            let (id, place) = self.places.get_key_value(id)?;
            // Rows that were removed at different times can make a circle.
            if place.is_private.is_none() || way.contains(&id.as_str()) {
                return None;
            }
            way.push(id.as_str());
            next = place.parent.as_deref();
        }
        Some(way)
    }
}
