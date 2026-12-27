//! Append-only JSONL session files: `<data_dir>/sessions/<id>.jsonl`.
//!
//! Line 1 is a header record, followed by message and model records. Each record is
//! written with a single `write_all`, newline included, so a crash can only
//! leave an unterminated tail; readers ignore it and `resume` truncates it.
//! Writes are tiny page-cache appends and are deliberately synchronous.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::compact::{self, Compaction};
use crate::{ContentBlock, Message, ModelRef, Role};

const FORMAT_VERSION: u32 = 1;

/// Result given to a tool call that was running when the process died.
const INTERRUPTED: &str =
    "interrupted: the session ended before this call returned. It may have taken effect.";

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("session i/o error: {0}")]
    Io(#[from] io::Error),
    #[error("corrupt session record on line {line}: {source}")]
    Corrupt {
        line: usize,
        source: serde_json::Error,
    },
    #[error("session file has no header record")]
    MissingHeader,
    #[error("session file has no saved model and cannot be resumed")]
    MissingModel,
    #[error("unexpected header record on line {0}")]
    UnexpectedHeader(usize),
    #[error(
        "earlier messages are missing from the file, so resuming will load the full conversation"
    )]
    Incomplete,
    #[error("invalid session id {0:?}")]
    InvalidId(String),
    #[error("cannot locate data dir: neither XDG_DATA_HOME nor HOME is set")]
    NoDataDir,
}

/// Identity of a conversation: the session file name and the provider cache key.
///
/// Only canonical UUIDv7 strings are allowed, so an id can never
/// escape the sessions directory.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct SessionId(String);

impl SessionId {
    /// A fresh UUIDv7. Its leading timestamp keeps ids sortable by creation time.
    pub fn new() -> Self {
        Self(uuid::Uuid::now_v7().hyphenated().to_string())
    }

    /// Validate an externally supplied id (for example from `--resume`).
    /// Only the canonical lowercase hyphenated UUIDv7 form is accepted.
    pub fn parse(s: &str) -> Result<Self, SessionError> {
        match uuid::Uuid::try_parse(s) {
            Ok(u) if u.get_version_num() == 7 && u.hyphenated().to_string() == s => {
                Ok(Self(s.to_string()))
            }
            _ => Err(SessionError::InvalidId(s.to_string())),
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Default for SessionId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl TryFrom<String> for SessionId {
    type Error = SessionError;

    fn try_from(s: String) -> Result<Self, SessionError> {
        Self::parse(&s)
    }
}

impl From<SessionId> for String {
    fn from(id: SessionId) -> String {
        id.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionHeader {
    pub version: u32,
    pub id: SessionId,
    /// Unix seconds.
    pub created_at: u64,
    pub cwd: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Session {
    pub header: SessionHeader,
    /// Always replayable: a tool call whose result never reached the file has
    /// an error result here.
    pub messages: Vec<Message>,
    /// The model's history if the session was compacted. `messages` still has
    /// the whole conversation.
    pub compacted: Option<Vec<Message>>,
    /// Last model selected in this session.
    pub model: ModelRef,
    /// When the file was last written, if the system can tell.
    pub last_active: Option<SystemTime>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Record {
    Header(SessionHeader),
    Message(Message),
    Model(ModelRef),
    Compaction(Compaction),
}

/// Borrowing twin of `Record` with the same wire format, to avoid cloning on write.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum RecordRef<'a> {
    Header(&'a SessionHeader),
    Message(&'a Message),
    Model(&'a ModelRef),
    Compaction(&'a Compaction),
}

pub struct SessionStore {
    dir: PathBuf,
}

impl SessionStore {
    /// Store rooted at an explicit directory (created lazily).
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// `$XDG_DATA_HOME/mot/sessions`, else `~/.local/share/mot/sessions`.
    pub fn default_location() -> Result<Self, SessionError> {
        let base = match std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            Some(x) => PathBuf::from(x),
            None => PathBuf::from(std::env::var_os("HOME").ok_or(SessionError::NoDataDir)?)
                .join(".local/share"),
        };
        Ok(Self::new(base.join("mot").join("sessions")))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn path(&self, id: &SessionId) -> PathBuf {
        self.dir.join(format!("{id}.jsonl"))
    }

    /// Start session `id` and write its header. Fails if the file exists.
    pub fn create(&self, id: &SessionId, cwd: &Path) -> Result<SessionWriter, SessionError> {
        fs::create_dir_all(&self.dir)?;
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut options = OpenOptions::new();
        options.create_new(true).append(true);
        // Transcripts can contain secrets, so only the user may read them.
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.open(self.path(id))?;
        let header = SessionHeader {
            version: FORMAT_VERSION,
            id: id.clone(),
            created_at,
            cwd: cwd.to_string_lossy().into_owned(),
        };
        let mut writer = SessionWriter {
            file,
            model: None,
            incomplete: false,
        };
        writer.write_record(&RecordRef::Header(&header))?;
        Ok(writer)
    }

    pub fn load(&self, id: &SessionId) -> Result<Session, SessionError> {
        let text = fs::read_to_string(self.path(id))?;
        let mut session = parse(&text)?.0;
        session.last_active = last_modified(&self.path(id));
        Ok(session)
    }

    /// Load a session and reopen it for appending, dropping any torn tail.
    pub fn resume(&self, id: &SessionId) -> Result<(Session, SessionWriter), SessionError> {
        let path = self.path(id);
        let text = fs::read_to_string(&path)?;
        let (mut session, valid_len) = parse(&text)?;
        session.last_active = last_modified(&path);
        let file = OpenOptions::new().append(true).open(&path)?;
        if valid_len < text.len() {
            file.set_len(valid_len as u64)?;
        }
        let writer = SessionWriter {
            file,
            model: Some(session.model.clone()),
            incomplete: false,
        };
        Ok((session, writer))
    }

    /// Remove a session file. A file that is already gone is not an error.
    pub fn delete(&self, id: &SessionId) -> Result<(), SessionError> {
        match fs::remove_file(self.path(id)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    /// Session ids, newest first. Empty if the directory does not exist yet.
    pub fn list(&self) -> Result<Vec<String>, SessionError> {
        let entries = match fs::read_dir(&self.dir) {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut ids = Vec::new();
        for entry in entries {
            let name = entry?.file_name();
            if let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".jsonl")) {
                ids.push(id.to_string());
            }
        }
        ids.sort_unstable_by(|a, b| b.cmp(a));
        Ok(ids)
    }
}

/// Appends to one session file. It knows nothing about the session's identity;
/// the caller picks the `SessionId` when it calls `SessionStore::create`.
pub struct SessionWriter {
    file: File,
    model: Option<ModelRef>,
    /// A write failed, so the file may lack messages the conversation has.
    incomplete: bool,
}

impl SessionWriter {
    pub fn append(&mut self, message: &Message) -> Result<(), SessionError> {
        if self.model.is_none() {
            return Err(SessionError::MissingModel);
        }
        self.write_record(&RecordRef::Message(message))
    }

    /// Record that a summary replaced all but the last messages written so far.
    /// Refused after a failed write: counting back over a gap would cut in the
    /// wrong place on resume.
    pub fn append_compaction(&mut self, compaction: &Compaction) -> Result<(), SessionError> {
        if self.incomplete {
            return Err(SessionError::Incomplete);
        }
        self.write_record(&RecordRef::Compaction(compaction))
    }

    /// Append the model selection only when it changes.
    pub fn remember_model(&mut self, model: &ModelRef) -> Result<(), SessionError> {
        if self.model.as_ref() != Some(model) {
            self.write_record(&RecordRef::Model(model))?;
            self.model = Some(model.clone());
        }
        Ok(())
    }

    fn write_record(&mut self, record: &RecordRef<'_>) -> Result<(), SessionError> {
        let mut line = serde_json::to_vec(record).map_err(|e| SessionError::Io(e.into()))?;
        line.push(b'\n');
        self.file
            .write_all(&line)
            .inspect_err(|_| self.incomplete = true)?;
        Ok(())
    }
}

fn last_modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Parse complete lines; returns the session and the byte length of the
/// valid prefix (everything before an unterminated final line).
fn parse(text: &str) -> Result<(Session, usize), SessionError> {
    let mut header: Option<SessionHeader> = None;
    let mut messages: Vec<Message> = Vec::new();
    let mut compacted: Option<Vec<Message>> = None;
    let mut model = None;
    let mut valid_len = 0;
    for (i, line) in text.split_inclusive('\n').enumerate() {
        if !line.ends_with('\n') {
            break;
        }
        valid_len += line.len();
        if line.trim().is_empty() {
            continue;
        }
        let line_no = i + 1;
        let record: Record =
            serde_json::from_str(line).map_err(|source| SessionError::Corrupt {
                line: line_no,
                source,
            })?;
        match record {
            Record::Header(h) if header.is_none() => header = Some(h),
            Record::Header(_) => return Err(SessionError::UnexpectedHeader(line_no)),
            Record::Message(m) => {
                if header.is_none() {
                    return Err(SessionError::MissingHeader);
                }
                if let Some(view) = &mut compacted {
                    view.push(m.clone());
                }
                messages.push(m);
            }
            Record::Model(m) => {
                if header.is_none() {
                    return Err(SessionError::MissingHeader);
                }
                model = Some(m);
            }
            Record::Compaction(c) => {
                if header.is_none() {
                    return Err(SessionError::MissingHeader);
                }
                // `kept` was counted with interrupted calls already answered.
                messages = answer_interrupted_calls(messages);
                let view = compacted.map_or_else(|| messages.clone(), answer_interrupted_calls);
                compacted = Some(compact::apply(view, &c));
            }
        }
    }
    let header = header.ok_or(SessionError::MissingHeader)?;
    let model = model.ok_or(SessionError::MissingModel)?;
    Ok((
        Session {
            header,
            messages: answer_interrupted_calls(messages),
            compacted: compacted.map(answer_interrupted_calls),
            model,
            last_active: None,
        },
        valid_len,
    ))
}

/// Messages are saved as they complete, so a crash while tools run leaves calls
/// without results, which providers reject. Give those an error result. The
/// file is not changed: the same repair happens on every load.
fn answer_interrupted_calls(messages: Vec<Message>) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut messages = messages.into_iter().peekable();
    while let Some(message) = messages.next() {
        let mut missing: Vec<String> = message
            .content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect();
        out.push(message);
        if missing.is_empty() {
            continue;
        }
        let mut results = messages
            .next_if(|m| m.role == Role::Tool)
            .unwrap_or_else(|| Message::new(Role::Tool, Vec::new()));
        missing.retain(|id| {
            !results.content.iter().any(
                |b| matches!(b, ContentBlock::ToolResult { tool_use_id, .. } if tool_use_id == id),
            )
        });
        results
            .content
            .extend(missing.into_iter().map(|id| ContentBlock::ToolResult {
                tool_use_id: id,
                output: INTERRUPTED.into(),
                is_error: true,
                images: Vec::new(),
            }));
        out.push(results);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::{ContentBlock, Role};
    use serde_json::json;

    fn sample() -> Vec<Message> {
        vec![
            Message::user("list files"),
            Message::assistant(vec![
                ContentBlock::Thinking {
                    thinking: "need ls".into(),
                    signature: Some("sig".into()),
                },
                ContentBlock::Text {
                    text: "sure — ünïcode \"quoted\"\nnewline".into(),
                },
                ContentBlock::ToolUse {
                    id: "t1".into(),
                    name: "bash".into(),
                    input: json!({"cmd":"ls","nested":{"a":[1,2,3]}}),
                },
            ]),
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    tool_use_id: "t1".into(),
                    output: "a\nb".into(),
                    is_error: true,
                    images: Vec::new(),
                }],
            ),
        ]
    }

    #[test]
    fn round_trip_preserves_header_and_messages() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path().join("sessions"));
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/work/proj")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        let msgs = sample();
        for m in &msgs {
            w.append(m).unwrap();
        }

        let s = store.load(&id).unwrap();
        assert_eq!(s.messages, msgs);
        assert_eq!(s.header.id, id);
        assert_eq!(s.header.cwd, "/work/proj");
        assert_eq!(s.header.version, FORMAT_VERSION);

        // One JSON object per line: header, model, then messages.
        let raw = fs::read_to_string(store.dir().join(format!("{id}.jsonl"))).unwrap();
        assert_eq!(raw.lines().count(), 2 + msgs.len());
        assert!(raw.ends_with('\n'));
    }

    #[cfg(unix)]
    #[test]
    fn session_files_are_private_to_the_user() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        store.create(&id, Path::new("/p")).unwrap();

        let meta = fs::metadata(store.path(&id)).unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
    }

    #[test]
    fn sessions_without_a_model_cannot_be_resumed() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut writer = store.create(&id, Path::new("/p")).unwrap();
        let message = Message::user("old message");
        assert!(matches!(
            writer.append(&message),
            Err(SessionError::MissingModel)
        ));
        writer.write_record(&RecordRef::Message(&message)).unwrap();
        drop(writer);
        assert!(matches!(store.resume(&id), Err(SessionError::MissingModel)));
    }

    #[test]
    fn resume_appends_after_existing_messages() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/p")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        w.append(&Message::user("one")).unwrap();
        drop(w);

        let (s, mut w) = store.resume(&id).unwrap();
        assert_eq!(s.header.id, id);
        assert_eq!(s.messages.len(), 1);
        w.append(&Message::user("two")).unwrap();

        let s = store.load(&id).unwrap();
        let texts: Vec<_> = s.messages.iter().map(|m| m.text_content()).collect();
        assert_eq!(texts, ["one", "two"]);
    }

    #[test]
    fn a_call_interrupted_by_a_crash_gets_an_error_result_on_every_load() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/p")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        // The crash came after the call was saved and before its result was.
        for m in &sample()[..2] {
            w.append(m).unwrap();
        }
        drop(w);

        let check = |messages: &[Message]| {
            assert_eq!(messages[2].role, Role::Tool);
            assert!(matches!(
                &messages[2].content[..],
                [ContentBlock::ToolResult { tool_use_id, is_error: true, .. }] if tool_use_id == "t1"
            ));
        };
        let (s, mut w) = store.resume(&id).unwrap();
        assert_eq!(s.messages.len(), 3);
        check(&s.messages);

        // The result stays next to its call once the session moves on.
        w.append(&Message::user("go on")).unwrap();
        let s = store.load(&id).unwrap();
        assert_eq!(s.messages.len(), 4);
        check(&s.messages);
        assert_eq!(s.messages[3].text_content(), "go on");
    }

    #[test]
    fn compactions_replay_to_the_view_the_model_had() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/p")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        let mut all = vec![Message::project_context("rules")];
        w.append(&all[0]).unwrap();
        let mut live = all.clone();
        for round in 0..2 {
            for i in 0..4 {
                let m = Message::user(format!("{round}-{i}"));
                w.append(&m).unwrap();
                all.push(m.clone());
                live.push(m);
            }
            let c = Compaction {
                summary: format!("summary {round}"),
                kept: 2,
            };
            w.append_compaction(&c).unwrap();
            live = compact::apply(live, &c);
        }
        let last = Message::user("after");
        w.append(&last).unwrap();
        all.push(last.clone());
        live.push(last);

        let s = store.load(&id).unwrap();
        assert_eq!(s.messages, all);
        assert_eq!(s.compacted.unwrap(), live);
        assert_eq!(live.len(), 5); // rules, summary, two kept, one newer
    }

    #[test]
    fn a_compaction_is_not_recorded_after_a_failed_write() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/p")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        w.append(&Message::user("a")).unwrap();
        let read_only = File::open(store.path(&id)).unwrap();
        let file = std::mem::replace(&mut w.file, read_only);
        assert!(w.append(&Message::user("lost")).is_err());
        w.file = file;
        w.append(&Message::user("b")).unwrap();

        let c = Compaction {
            summary: "s".into(),
            kept: 2,
        };
        assert!(matches!(
            w.append_compaction(&c),
            Err(SessionError::Incomplete)
        ));
        let s = store.load(&id).unwrap();
        assert_eq!(s.messages.len(), 2);
        assert_eq!(s.compacted, None);
    }

    #[test]
    fn torn_tail_is_ignored_on_load_and_truncated_on_resume() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/p")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        w.append(&Message::user("kept")).unwrap();
        drop(w);
        let path = store.dir().join(format!("{id}.jsonl"));
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(br#"{"type":"message","message":{"role":"us"#)
            .unwrap();
        drop(f);

        assert_eq!(store.load(&id).unwrap().messages.len(), 1);

        let (_, mut w) = store.resume(&id).unwrap();
        w.append(&Message::user("after")).unwrap();
        let s = store.load(&id).unwrap();
        let texts: Vec<_> = s.messages.iter().map(|m| m.text_content()).collect();
        assert_eq!(texts, ["kept", "after"]);
    }

    #[test]
    fn corrupt_middle_line_is_an_error_with_line_number() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        let mut w = store.create(&id, Path::new("/p")).unwrap();
        w.remember_model(&ModelRef::new("test", "model")).unwrap();
        w.append(&Message::user("a")).unwrap();
        drop(w);
        let path = store.dir().join(format!("{id}.jsonl"));
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(b"not json\n").unwrap();
        f.write_all(b"{\"type\":\"message\",\"message\":{\"role\":\"user\",\"content\":[]}}\n")
            .unwrap();
        drop(f);

        assert!(matches!(
            store.load(&id),
            Err(SessionError::Corrupt { line: 4, .. })
        ));
    }

    #[test]
    fn only_canonical_uuidv7_ids_parse() {
        let v4 = "67e55044-10b1-426f-9247-bb680e5fe0c8";
        let upper = SessionId::new().as_str().to_uppercase();
        for bad in [
            "",
            "../x",
            "a/b",
            "a.b",
            "x\0",
            "abc-123",
            "0190a1b2c3d4-ab12",
            v4,
            upper.as_str(),
        ] {
            assert!(
                matches!(SessionId::parse(bad), Err(SessionError::InvalidId(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn new_ids_are_uuidv7() {
        let id = SessionId::new();
        let uuid = uuid::Uuid::parse_str(id.as_str()).unwrap();
        assert_eq!(uuid.get_version_num(), 7);
    }

    #[test]
    fn list_is_newest_first_and_empty_when_dir_missing() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path().join("nope"));
        assert!(store.list().unwrap().is_empty());

        let store = SessionStore::new(dir.path());
        let ids = [
            "01900000-0000-7000-8000-000000000001",
            "01900000-0000-7000-8000-000000000003",
            "01900000-0000-7000-8000-000000000002",
        ];
        for id in ids {
            fs::write(dir.path().join(format!("{id}.jsonl")), "").unwrap();
        }
        fs::write(dir.path().join("ignored.txt"), "").unwrap();
        assert_eq!(store.list().unwrap(), [ids[1], ids[2], ids[0]]);
    }

    #[test]
    fn delete_removes_the_file_and_tolerates_a_missing_one() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path());
        let id = SessionId::new();
        store.create(&id, Path::new("/p")).unwrap();
        assert_eq!(store.list().unwrap(), [id.to_string()]);
        store.delete(&id).unwrap();
        assert!(store.list().unwrap().is_empty());
        store.delete(&id).unwrap();
    }

    #[test]
    fn new_ids_round_trip_through_parse() {
        let a = SessionId::new();
        assert_eq!(SessionId::parse(a.as_str()).unwrap(), a);
        assert_eq!(a.to_string(), a.as_str());
    }
}
