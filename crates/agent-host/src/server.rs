//! The HTTP side of the host: the journal as a live stream, and messages to agents.

mod branch;
mod calls;
mod closing;
pub mod clowns;
pub mod commands;
mod deleting;
mod done;
mod entries;
mod files;
mod helpers;
pub mod history;
mod installs;
pub mod instructions;
pub mod list;
pub mod listeners;
pub mod mcp;
pub mod memory;
pub mod recall;
pub mod recordings;
mod registered;
pub mod routines;
pub mod runs;
pub mod tasks;
mod terminals;
mod titles;

use std::{
    env, fs, io,
    path::PathBuf,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
};

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{
        ConnectInfo, DefaultBodyLimit, Path, Query, State,
        connect_info::{Connected, IntoMakeServiceWithConnectInfo},
    },
    http::{HeaderMap, StatusCode},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{delete, get, post, put},
    serve::IncomingStream,
};
use futures_util::{future, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::{net::TcpListener, sync::Mutex, task::spawn_blocking};
use uuid::Uuid;

pub(crate) use files::from_home;

use crate::{
    agents::AgentSpec,
    connection::{Connection, OWN_REQUEST},
    extensions::{Extensions, Interface, Told, brought::Brought},
    history::{Conversation, Found, Kept, Message, Page, Search, Store},
    journal::{Journal, Line},
    keeper::{Door, Knock},
    name::Name,
    platform,
    registered::{Places, Registered},
    schema::Schema,
    summaries::{DEFAULT_PROMPT, Settings, SettingsFile},
    tasks::{Refused, Why},
    waiting::waiting,
    work::Stale,
};

const LAST_EVENT_HEADER: &str = "last-event-id";
/// Names the journal. A reader learns from it that the host restarted, and that its last line is of another journal.
const JOURNAL_HEADER: &str = "circus-journal";
/// The first number from which the journal has all lines. A reader that comes back with an older one missed some.
const JOURNAL_FIRST_HEADER: &str = "circus-journal-first";
/// The comment after the last line that was there before the reader.
const CAUGHT_UP: &str = "caught up";

pub struct Host {
    /// First those of the product. The ones of the user can change at any time.
    agents: RwLock<Vec<Arc<Slot>>>,
    /// Empty if only the agents of the product can run.
    registered: Option<Source>,
    /// The agents have copies of it.
    extensions: Extensions,
    journal: Arc<Journal>,
    schema: Arc<Schema>,
    store: Arc<Store>,
    settings: Arc<SettingsFile>,
}

/// Where the agents come from that are not of the product, and what the host adds to each one.
struct Source {
    places: Arc<Places>,
    extend: Box<dyn Fn(Registered) -> AgentSpec + Send + Sync>,
}

/// One agent that the host can run. The lock also stops two starts of the same agent at once.
struct Slot {
    spec: AgentSpec,
    connection: Mutex<Option<Arc<Connection>>>,
}

#[derive(Serialize)]
struct AgentState<'a> {
    #[serde(flatten)]
    spec: &'a AgentSpec,
    running: bool,
    /// Whether its sessions work on after the end of the host.
    kept: bool,
}

impl Host {
    pub fn new(
        specs: Vec<AgentSpec>,
        extensions: Extensions,
        journal: Arc<Journal>,
        schema: Arc<Schema>,
        store: Arc<Store>,
        settings: Arc<SettingsFile>,
    ) -> Self {
        let agents = RwLock::new(specs.into_iter().map(Slot::new).collect());
        Self { agents, registered: None, extensions, journal, schema, store, settings }
    }

    /// Also runs the agents of the user. `extend` makes one from its description.
    pub fn with_registered(
        mut self,
        places: Arc<Places>,
        extend: impl Fn(Registered) -> AgentSpec + Send + Sync + 'static,
    ) -> Self {
        self.registered = Some(Source { places, extend: Box::new(extend) });
        self.read_registered();
        self
    }

    fn agents(&self) -> Vec<Arc<Slot>> {
        self.agents.read().expect("no code panics while it holds the agents").clone()
    }

    /// For the end of the host. What has a keeper works on.
    pub async fn leave_all(&self) {
        future::join_all(self.agents().iter().map(|slot| slot.leave())).await;
    }

    /// Opens each session with a message from its terminal, until the host ends. The session then asks for it.
    pub async fn answer_door(&self, mut door: Door) {
        loop {
            let knock = door.next().await;
            if let Err(failure) = self.open_session(&knock).await {
                println!("{} waits: {}", knock.session, failure.message);
            }
        }
    }

    async fn open_session(&self, knock: &Knock) -> Result<(), Failure> {
        let connection = self.running(self.slot(&knock.agent)?).await?;
        connection.send(json!({
            "jsonrpc": "2.0",
            "id": format!("{OWN_REQUEST}open/{}", Uuid::now_v7()),
            "method": "session/resume",
            "params": { "sessionId": knock.session, "cwd": knock.folder, "mcpServers": [] },
        }))?;
        Ok(())
    }

    /// Writes what the chats told a moment ago, so that a reader of the file misses nothing.
    fn save_all(&self) {
        for connection in self.agents().iter().filter_map(|slot| slot.connection_now()) {
            connection.save();
        }
    }

    fn later_records(&self, agent: &str, session: &str) -> Option<String> {
        self.slot(agent).ok()?.connection_now()?.later_records(session)
    }

    fn slot(&self, id: &str) -> Result<Arc<Slot>, Failure> {
        let find = || self.agents().into_iter().find(|slot| slot.spec.id == id);
        // The user can have added it to the file a moment ago.
        find()
            .or_else(|| {
                self.read_registered();
                find()
            })
            .ok_or_else(|| Failure::unknown_agent(id))
    }

    /// The running agent. Starts it if it does not run.
    async fn running(&self, slot: Arc<Slot>) -> Result<Arc<Connection>> {
        let mut current = slot.connection.lock().await;
        if let Some(connection) = current.as_ref().filter(|connection| connection.is_alive()) {
            return Ok(connection.clone());
        }

        let started = Connection::start(
            slot.spec.clone(),
            self.journal.clone(),
            self.schema.clone(),
            self.store.clone(),
            self.settings.clone(),
        )
        .await?;
        *current = Some(started.clone());
        Ok(started)
    }
}

impl Slot {
    fn new(spec: AgentSpec) -> Arc<Self> {
        Arc::new(Self { spec, connection: Mutex::default() })
    }

    /// Does not wait for an agent that starts.
    fn connection_now(&self) -> Option<Arc<Connection>> {
        self.connection.try_lock().ok()?.clone()
    }

    async fn leave(&self) {
        if let Some(connection) = self.connection.lock().await.take() {
            connection.leave().await;
        }
    }

    async fn stop(&self) {
        if let Some(connection) = self.connection.lock().await.take() {
            connection.stop().await;
        }
    }

    async fn state(&self) -> AgentState<'_> {
        let running = self.connection.lock().await.as_ref().is_some_and(|connection| connection.is_alive());
        AgentState { spec: &self.spec, running, kept: self.spec.keepers.is_some() }
    }
}

/// A message can carry several pictures. The default limit of 2 MB is less than two screenshots.
const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

pub fn router(host: Arc<Host>) -> Router {
    Router::new()
        .route("/agents", get(list_agents))
        .route("/agents/{id}/messages", post(send_message))
        .route("/agents/{id}/context", get(tell_context))
        .route("/agents/{id}/history", post(tell_history))
        .route("/agents/{id}/stop", post(stop_agent))
        .route("/branch", get(branch::tell))
        .route("/calls", post(calls::show))
        .route("/chats/closed", get(closing::tell).post(deleting::close))
        .route("/chats/closed/sizes", get(deleting::sizes))
        .route("/chats/deleted", get(deleting::state).post(deleting::delete))
        .route("/chats/done", get(done::list).post(done::mark))
        .route("/chats/forks", get(deleting::forks))
        .route("/blocks", post(tell_blocks))
        .route("/entries", get(entries::list).post(entries::add))
        .route("/extensions", get(tell_extensions).put(bring_extensions))
        .route("/files", get(files::describe))
        .route("/files/content", get(files::read))
        .route("/files/names", get(files::names))
        .route("/folders", get(list_folders))
        .route("/helpers", get(helpers::list).post(helpers::start))
        .route("/helpers/closed", get(closing::list).post(closing::close))
        .route("/helpers/{session}/give-back", post(helpers::give_back))
        .route("/journal", get(stream_journal))
        .route("/notices", post(calls::give_notice))
        .route("/search", post(search))
        .route("/sessions/{session}/terminal", get(terminals::of_session))
        .route("/settings", get(tell_settings).put(change_settings))
        .route("/registered", get(registered::list))
        .route("/registered/{agent}", put(registered::save).delete(registered::remove))
        .route("/registry", get(registered::offers))
        .route("/registry/{agent}", post(registered::add))
        .route("/installs", get(installs::list))
        .route("/installs/{agent}", post(installs::start))
        .route("/shells", get(terminals::list_shells).post(terminals::start_shell))
        .route("/shells/{id}", delete(terminals::end_shell))
        .route("/terminals/{id}/attach", post(terminals::attach))
        .route("/terminals/{id}/chat", get(terminals::chat))
        .route("/terminals/{id}/output", get(terminals::output))
        .route("/titles", post(titles::rename))
        .layer(DefaultBodyLimit::max(MAX_MESSAGE_BYTES))
        .with_state(host)
}

impl Connected<IncomingStream<'_, platform::Listener>> for Interface {
    fn connect_info(_: IncomingStream<'_, platform::Listener>) -> Self {
        Self::default()
    }
}

/// The tests reach the host over TCP.
impl Connected<IncomingStream<'_, TcpListener>> for Interface {
    fn connect_info(_: IncomingStream<'_, TcpListener>) -> Self {
        Self::default()
    }
}

/// Makes the routes know from which connection a request comes.
pub fn service(router: Router) -> IntoMakeServiceWithConnectInfo<Router, Interface> {
    router.into_make_service_with_connect_info()
}

/// Each window asks for this at its start, when it loads its halves of the extensions.
async fn list_agents(State(host): State<Arc<Host>>) -> Response {
    host.extensions.read_again();
    host.read_registered();
    let agents = host.agents();
    let states = future::join_all(agents.iter().map(|slot| slot.state())).await;
    Json(states).into_response()
}

async fn send_message(
    State(host): State<Arc<Host>>,
    Path(id): Path<String>,
    Json(message): Json<Value>,
) -> Result<StatusCode, Failure> {
    let connection = host.running(host.slot(&id)?).await?;
    host.reopen(&id, &message).await?;
    host.begin_task(&id, &message);
    connection.send(message)?;
    Ok(StatusCode::ACCEPTED)
}

#[derive(Deserialize)]
struct PageRequest {
    session: String,
    /// The start of the part that the interface has. Without it, the answer is the last part.
    before: Option<String>,
}

/// Answers from our own history, so it does not start the agent and does not wait for one that starts.
async fn tell_history(
    State(host): State<Arc<Host>>,
    Path(id): Path<String>,
    Json(PageRequest { session, before }): Json<PageRequest>,
) -> Result<Json<Page>, Failure> {
    // The user can have removed the agent. Its chats keep their messages.
    let connection = host.slot(&id).ok().and_then(|slot| slot.connection_now());

    let store = host.store.clone();
    let page = spawn_blocking(move || match connection {
        Some(connection) => connection.page(&session, before.as_deref()),
        None => {
            let of = Conversation { agent: &id, session: &session };
            store.page(of, before.as_deref())
        }
    });
    let page = page.await.expect("no code panics while it reads a page")?;
    Ok(Json(page))
}

#[derive(Deserialize)]
struct ContextRequest {
    session: String,
}

/// Goes only to the window that asks, because the report has the whole conversation. An agent that does not run
/// stays as it is.
async fn tell_context(
    State(host): State<Arc<Host>>,
    Path(id): Path<String>,
    Query(ContextRequest { session }): Query<ContextRequest>,
) -> Result<Json<Option<Value>>, Failure> {
    let Some(connection) = host.slot(&id)?.connection_now() else {
        return Ok(Json(None));
    };
    // A window that leaves must not leave the file of the report behind.
    let report = tokio::spawn(async move { connection.context(&session).await });
    Ok(Json(report.await.expect("no code panics while it asks for the context")?))
}

#[derive(Deserialize)]
struct BlocksRequest {
    language: Name,
    sessions: Vec<SessionName>,
}

#[derive(Deserialize, Serialize)]
struct SessionName {
    agent: String,
    session: String,
}

#[derive(Serialize)]
struct SessionBlocks {
    #[serde(flatten)]
    of: SessionName,
    messages: Vec<Message>,
}

/// Looks through many chats at once, and none of them has to run.
async fn tell_blocks(
    State(host): State<Arc<Host>>,
    Json(BlocksRequest { language, sessions }): Json<BlocksRequest>,
) -> Result<Json<Vec<SessionBlocks>>, Failure> {
    let blocks = spawn_blocking(move || {
        host.save_all();
        let blocks_of = |of: SessionName| {
            let conversation = Conversation { agent: &of.agent, session: &of.session };
            let messages = host.store.blocks(conversation, &language)?;
            Ok(SessionBlocks { of, messages })
        };
        sessions.into_iter().map(blocks_of).collect::<Result<_>>()
    });
    Ok(Json(blocks.await.expect("no code panics while it reads the blocks")?))
}

/// Ends a search when nobody waits for its answer any more: with each letter the interface asks again.
struct Cancel(Arc<AtomicBool>);

impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

/// Reads only our own history, so none of the chats has to run.
async fn search(State(host): State<Arc<Host>>, Json(search): Json<Search>) -> Result<Json<Vec<Found>>, Failure> {
    let cancel = Cancel(Arc::default());
    let is_cancelled = cancel.0.clone();
    let found = spawn_blocking(move || {
        host.save_all();
        host.store.search(&search, &is_cancelled)
    });
    Ok(Json(found.await.expect("no code panics while it searches")?))
}

#[derive(Deserialize)]
struct Version {
    /// An interface from before the versions names none, so it counts as the oldest.
    #[serde(default)]
    version: u64,
}

async fn tell_extensions(State(host): State<Arc<Host>>) -> Json<Vec<Told>> {
    Json(host.extensions.tell())
}

/// An interface with extensions of its own sends all of them after it connects.
async fn bring_extensions(
    State(host): State<Arc<Host>>,
    ConnectInfo(interface): ConnectInfo<Interface>,
    Query(Version { version }): Query<Version>,
    Json(brought): Json<Vec<Brought>>,
) -> Result<StatusCode, Failure> {
    host.extensions.bring(&brought, &interface, version)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn stop_agent(State(host): State<Arc<Host>>, Path(id): Path<String>) -> Result<StatusCode, Failure> {
    host.slot(&id)?.stop().await;
    Ok(StatusCode::NO_CONTENT)
}

async fn tell_settings(State(host): State<Arc<Host>>) -> Json<Value> {
    Json(json!({ "settings": host.settings.get(), "defaultPrompt": DEFAULT_PROMPT }))
}

async fn change_settings(
    State(host): State<Arc<Host>>,
    Json(mut wanted): Json<Map<String, Value>>,
) -> Result<StatusCode, Failure> {
    let now = host.settings.get();
    // A window from before this switch does not send it, and must not turn it on again.
    wanted.entry("memory_recall").or_insert(json!(now.memory_recall));
    wanted.entry("instructions").or_insert_with(|| json!(now.instructions));
    let settings: Settings =
        serde_json::from_value(Value::Object(wanted)).map_err(|error| Failure::refused(error.to_string()))?;
    let is_outdated = match host.instructions() {
        Some(instructions) => {
            let sent = settings.instructions.clone();
            waiting(move || instructions.is_outdated(&sent)).await?
        }
        None => false,
    };
    // A window sends all settings as it read them, and the user can have chosen another model or other rules for the
    // memory since then.
    // The same with the instructions, which an agent can have changed, also in this moment.
    let now = host.settings.get();
    let instructions = if is_outdated { now.instructions } else { settings.instructions };
    let Settings { memory_model, memory_rules, memory_projects, .. } = now;
    host.settings.set(Settings { memory_model, memory_rules, memory_projects, instructions, ..settings })?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct FoldersRequest {
    /// A folder in the home of the user.
    within: PathBuf,
}

/// Where a chat can start. An interface on another machine does not know the home of the user here.
async fn list_folders(Query(FoldersRequest { within }): Query<FoldersRequest>) -> Json<Value> {
    let home = env::home_dir().unwrap_or_default();
    // Without this folder there is nothing to offer.
    let entries = fs::read_dir(home.join(within)).into_iter().flatten().flatten();
    let folders = entries.filter(|entry| entry.path().is_dir());
    let mut names: Vec<_> = folders.filter_map(|folder| folder.file_name().into_string().ok()).collect();
    names.retain(|name| !name.starts_with('.'));
    names.sort();
    Json(json!({ "home": home, "folders": names }))
}

#[derive(Deserialize)]
struct JournalRequest {
    #[serde(default = "with_native")]
    native: bool,
}

fn with_native() -> bool {
    true
}

/// Sends the journal and then each new line, with a comment between them. A reader that connects again continues
/// after its last line.
async fn stream_journal(
    State(host): State<Arc<Host>>,
    Query(JournalRequest { native }): Query<JournalRequest>,
    headers: HeaderMap,
) -> impl IntoResponse {
    let last_seen = headers.get(LAST_EVENT_HEADER).and_then(|value| value.to_str().ok()?.parse().ok()).unwrap_or(0);

    let reader = host.journal.read_after(last_seen);
    let first = reader.first();
    let reader = if native { reader } else { reader.without_native() };
    // An error ends the stream, and its reader connects again.
    let events = stream::try_unfold((reader, true), async |(mut reader, is_past)| {
        if is_past {
            let line = reader.next_past().await?;
            let event = line.as_ref().map_or_else(|| Event::default().comment(CAUGHT_UP), to_event);
            return io::Result::Ok(Some((event, (reader, line.is_some()))));
        }
        let line = reader.next().await?;
        Ok(line.map(|line| (to_event(&line), (reader, false))))
    });
    let events = Sse::new(events).keep_alive(KeepAlive::default());
    let journal = [(JOURNAL_HEADER, host.journal.name()), (JOURNAL_FIRST_HEADER, first.to_string())];
    (journal, events)
}

fn to_event(line: &Line) -> Event {
    Event::default().id(line.seq.to_string()).data(&line.json)
}

struct Failure {
    status: StatusCode,
    message: String,
}

impl Failure {
    fn unknown_agent(id: &str) -> Self {
        Self { status: StatusCode::NOT_FOUND, message: format!("There is no agent {id}") }
    }
}

impl From<anyhow::Error> for Failure {
    fn from(error: anyhow::Error) -> Self {
        let status = match error.downcast_ref::<Refused>().map(|refused| refused.why) {
            Some(Why::Wrong) => StatusCode::BAD_REQUEST,
            Some(Why::Missing) => StatusCode::NOT_FOUND,
            Some(Why::Stale) => StatusCode::CONFLICT,
            None if error.is::<Stale>() || error.is::<Kept>() => StatusCode::CONFLICT,
            None if error.is::<crate::instructions::Refused>() => StatusCode::BAD_REQUEST,
            None if error.is::<crate::memory::Refused>() || error.is::<crate::mcp::Refused>() => {
                StatusCode::BAD_REQUEST
            }
            None => StatusCode::BAD_GATEWAY,
        };
        Self { status, message: format!("{error:#}") }
    }
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        (self.status, self.message).into_response()
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Context;

    use super::*;

    #[test]
    fn a_save_from_an_old_version_is_a_conflict() {
        let stale = Err::<(), _>(Stale { id: "note".to_owned(), current: Some(2) }).context("save the note");
        let failure = Failure::from(stale.unwrap_err());
        assert_eq!(failure.status, StatusCode::CONFLICT);
        assert_eq!(failure.message, "save the note: note changed meanwhile. Its version is now 2");
    }
}
