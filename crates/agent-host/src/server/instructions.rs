//! The instructions of the user for the agents, for the windows and for `circus instructions`. Also what belongs to a
//! project, and its end.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post, put},
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Failure, Host, MAX_MESSAGE_BYTES,
    history::{self, Reader},
};
use crate::{
    clowns::Clowns,
    history::Conversation,
    instructions::{GLOBAL, Instructions, Part, Share, Text},
    list::{Caller, Chat, Home, List},
    memory::Memory,
    tasks::Tasks,
    waiting::waiting,
    work::Stale,
};

/// The type of the entry in a chat that its agent changed instructions. It has no text.
const ENTRY: &str = "instructions";
const IN_NO_PROJECT: &str = "Your chat is in no project. --global is for the instructions of all projects";
const ELSEWHERE: &str = "The instructions of your project are on the computer of your user, and you work on another machine. \
    Here you can only read them: circus instructions show. Tell your user what you want to change";

struct Shared {
    chats: history::Shared,
    instructions: Arc<Instructions>,
    memory: Memory,
    tasks: Arc<Tasks>,
}

pub fn router(
    host: Arc<Host>,
    list: Arc<List>,
    clowns: Arc<Clowns>,
    instructions: Arc<Instructions>,
    memory: Memory,
    tasks: Arc<Tasks>,
) -> Router {
    let shared = Arc::new(Shared { chats: history::Shared { host, list, clowns }, instructions, memory, tasks });
    Router::new()
        .route("/instructions", get(tell_all))
        .route("/instructions/show", post(show))
        .route("/instructions/steps", post(tell_steps))
        .route("/instructions/change", post(change))
        .route("/instructions/undo", post(undo))
        .route("/instructions/share", post(share))
        .route("/instructions/brought", put(bring))
        .route("/projects/contents", post(tell_contents))
        .route("/projects/delete", post(delete))
        .layer(DefaultBodyLimit::max(MAX_MESSAGE_BYTES))
        .with_state(shared)
}

/// Who asks, and for which text.
#[derive(Deserialize)]
struct Wanted {
    /// The terminal of the agent.
    terminal: Option<String>,
    /// A window asks for its user.
    #[serde(default)]
    user: bool,
    place: Option<Place>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Place {
    Global,
    /// The project of the agent.
    Own,
    /// By its row in the list. Only for a window.
    Row(String),
}

#[derive(Deserialize)]
struct WantedText {
    #[serde(flatten)]
    of: Wanted,
    /// An older one.
    version: Option<i64>,
}

#[derive(Deserialize)]
struct WantedChange {
    #[serde(flatten)]
    of: Wanted,
    /// The one that the caller read. 0 for a place without a text.
    version: i64,
    #[serde(flatten)]
    edit: Edit,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Edit {
    Whole {
        text: String,
    },
    /// `old` must be there once.
    Part {
        old: String,
        new: String,
    },
}

#[derive(Deserialize)]
struct WantedUndo {
    #[serde(flatten)]
    of: Wanted,
    /// The version that the change made.
    version: i64,
}

/// The chats of the user on another machine.
#[derive(Deserialize)]
struct WantedShare {
    /// As the list names it.
    machine: String,
    /// The rows of the projects in which a chat begins there. The list does not have the chat yet.
    #[serde(default)]
    projects: Vec<String>,
}

/// Rows of projects in the list.
#[derive(Deserialize)]
struct Projects {
    projects: Vec<String>,
}

type Told = Result<Json<Value>, Failure>;

async fn told(work: impl FnOnce() -> Result<Value, Failure> + Send + 'static) -> Told {
    waiting(work).await.map(Json)
}

async fn tell_all(State(shared): State<Arc<Shared>>) -> Told {
    told(move || Ok(json!({ "instructions": shared.instructions.texts()? }))).await
}

async fn show(State(shared): State<Arc<Shared>>, Json(wanted): Json<WantedText>) -> Told {
    told(move || shared.show(&wanted)).await
}

async fn tell_steps(State(shared): State<Arc<Shared>>, Json(wanted): Json<Wanted>) -> Told {
    told(move || {
        let reader = shared.reader(&wanted)?;
        let place = shared.place_of(&reader, wanted.place.as_ref())?;
        Ok(json!({ "project": name_of(&reader, &place), "steps": shared.instructions.steps(&place)? }))
    })
    .await
}

async fn change(State(shared): State<Arc<Shared>>, Json(wanted): Json<WantedChange>) -> Told {
    told(move || {
        shared.write(&wanted.of, |instructions, by, place| {
            let text = match wanted.edit {
                Edit::Whole { text } => text,
                Edit::Part { old, new } => {
                    let Text { version, text, .. } = instructions.text(place)?;
                    // With an outdated version, the change tells that.
                    let is_present = version == wanted.version;
                    if is_present && (old.is_empty() || text.matches(&old).count() != 1) {
                        return Err(Failure::refused("The old text must be in the instructions exactly once"));
                    }
                    text.replacen(&old, &new, 1)
                }
            };
            instructions.change(by, place, wanted.version, &text).map_err(failure)
        })
    })
    .await
}

async fn undo(State(shared): State<Arc<Shared>>, Json(wanted): Json<WantedUndo>) -> Told {
    told(move || {
        shared
            .write(&wanted.of, |instructions, by, place| instructions.undo(by, place, wanted.version).map_err(failure))
    })
    .await
}

/// What an interface brings to the host of the machine, so that the chats there have the instructions of their projects.
async fn share(State(shared): State<Arc<Shared>>, Json(wanted): Json<WantedShare>) -> Told {
    told(move || {
        if wanted.machine.is_empty() {
            return Err(Failure::refused("The chats of this computer need no share"));
        }
        Ok(json!(shared.instructions.share(&wanted.machine, &wanted.projects)?))
    })
    .await
}

/// The same on that machine.
async fn bring(State(shared): State<Arc<Shared>>, Json(share): Json<Share>) -> Told {
    told(move || {
        shared.instructions.bring(&share)?;
        Ok(json!({}))
    })
    .await
}

/// What the user loses with these projects, so that a question can name it.
async fn tell_contents(State(shared): State<Arc<Shared>>, Json(Projects { projects }): Json<Projects>) -> Told {
    told(move || {
        let (mut tasks, mut records, mut instructions) = (0, 0, 0);
        for project in &projects {
            tasks += shared.tasks.count_of(project)?;
            records += shared.memory.count_of(project)?;
            instructions += i64::from(!shared.instructions.text(project)?.text.trim().is_empty());
        }
        Ok(json!({ "tasks": tasks, "records": records, "instructions": instructions }))
    })
    .await
}

/// The window removes the rows after it. If it fails between two parts, the same request takes the rest.
async fn delete(State(shared): State<Arc<Shared>>, Json(Projects { projects }): Json<Projects>) -> Told {
    told(move || {
        if projects.iter().any(|project| project.is_empty() || project == GLOBAL) {
            return Err(Failure::refused("This is no project"));
        }
        shared.tasks.remove_projects(&projects)?;
        shared.memory.remove_projects(&projects)?;
        shared.chats.host.settings.forget_projects(&projects)?;
        shared.instructions.remove(&projects)?;
        Ok(json!({}))
    })
    .await
}

impl Shared {
    fn reader(&self, wanted: &Wanted) -> Result<Reader> {
        let mut reader = self.chats.reader(wanted.terminal.as_deref())?;
        if wanted.user {
            reader.caller = Caller::User;
        }
        Ok(reader)
    }

    fn show(&self, wanted: &WantedText) -> Result<Value, Failure> {
        let reader = self.reader(&wanted.of)?;
        if wanted.of.place.is_none()
            && let Some(chat) = reader.caller.chat()
        {
            let own = own_project(&reader);
            let mut parts = self.instructions.for_chat(Some(chat), None)?;
            let missing = |parts: &[Part], place: &str| !parts.iter().any(|part| part.text.place == place);
            // Those without a text too: a change needs to know that there is none.
            if missing(&parts, GLOBAL) {
                parts.insert(0, Part::for_all(self.instructions.text(GLOBAL)?));
            }
            if let Some(own) = own.filter(|own| missing(&parts, own)) {
                parts.push(Part { text: self.instructions.text(own)?, name: name_of(&reader, own), is_brought: false });
            }
            let told: Vec<_> = parts.iter().map(|part| tell_part(&reader, part)).collect();
            return Ok(json!({ "instructions": told }));
        }
        let place = self.place_of(&reader, wanted.of.place.as_ref())?;
        let mut text = self.instructions.text(&place)?;
        if let Some(version) = wanted.version.filter(|version| *version != text.version) {
            let old = self.instructions.steps(&place)?.into_iter().find(|step| step.version == version);
            let old = old.ok_or_else(|| Failure::refused(format!("These instructions have no version {version}")))?;
            text = Text { version, text: old.text, ..text };
        }
        Ok(json!({ "instructions": [tell(&reader, &text)] }))
    }

    fn write(
        &self,
        wanted: &Wanted,
        change: impl FnOnce(&Instructions, Option<&Chat>, &str) -> Result<Text, Failure>,
    ) -> Result<Value, Failure> {
        let reader = self.reader(wanted)?;
        if reader.caller == Caller::Unknown {
            return Err(Failure::refused("You are not in a chat of Circus, so nothing is stored"));
        }
        let place = self.place_of(&reader, wanted.place.as_ref())?;
        let by = reader.caller.chat();
        let text = change(&self.instructions, by, &place)?;
        if let Some(chat) = by {
            self.note(chat, &text);
        }
        Ok(tell(&reader, &text))
    }

    /// An agent changes only what is for it: the text of its own project and the one for all.
    fn place_of(&self, reader: &Reader, place: Option<&Place>) -> Result<String, Failure> {
        match place {
            Some(Place::Global) => Ok(GLOBAL.to_owned()),
            Some(Place::Row(row)) if reader.caller == Caller::User => Ok(row.clone()),
            Some(Place::Row(_)) => Err(Failure::refused("You can use only the instructions of your own project")),
            None | Some(Place::Own) => match own_project(reader) {
                Some(own) => Ok(own.to_owned()),
                None => {
                    let chat = reader.caller.chat();
                    let is_elsewhere = chat.map(|chat| self.instructions.is_placed_elsewhere(&reader.view, chat));
                    let is_elsewhere = is_elsewhere.transpose()?.unwrap_or_default();
                    Err(Failure::refused(if is_elsewhere { ELSEWHERE } else { IN_NO_PROJECT }))
                }
            },
        }
    }

    /// The chat shows the change with an Undo. The text is stored already, so a failure here must not look like one.
    fn note(&self, chat: &Chat, Text { place, version, .. }: &Text) {
        let of = Conversation { agent: &chat.agent, session: &chat.session };
        if let Err(error) = self.chats.host.keep_entry(of, ENTRY, &json!({ "place": place, "version": version })) {
            println!("{} does not show a change of the instructions: {error:#}", chat.session);
        }
    }
}

fn own_project(reader: &Reader) -> Option<&str> {
    match reader.view.home_of(reader.caller.chat()?) {
        Home::Project(id) => Some(id),
        Home::Alone | Home::Unknown => None,
    }
}

fn name_of(reader: &Reader, place: &str) -> Option<String> {
    (place != GLOBAL).then(|| reader.view.name_of_project(place).unwrap_or_default().to_owned())
}

fn tell(reader: &Reader, text: &Text) -> Value {
    tell_part(reader, &Part { text: text.clone(), name: name_of(reader, &text.place), is_brought: false })
}

fn tell_part(reader: &Reader, Part { text, name, is_brought }: &Part) -> Value {
    let mut told = json!(text);
    told["project"] = json!(name);
    told["is_own"] = json!(own_project(reader) == Some(&*text.place));
    told["is_brought"] = json!(is_brought);
    told
}

/// Another agent can have changed the text first.
fn failure(error: anyhow::Error) -> Failure {
    let Some(stale) = error.downcast_ref::<Stale>() else { return error.into() };
    let now = stale.current.map(|version| format!(" Their version is now {version}.")).unwrap_or_default();
    let message = format!(
        "The instructions changed after you read them, so nothing is stored.{now} Read them again: circus instructions show"
    );
    Failure { status: StatusCode::CONFLICT, message }
}
