//! The event loop: terminal input, agent events and frame timing in one
//! `select!`, so typing never waits on the backend.

use std::io;
use std::time::{Duration, Instant};

use crossterm::event::{Event, EventStream, KeyEventKind};
use futures_util::StreamExt;
use mot_core::{AgentEvent, ModelInfo, ToolSpec};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::sync::oneshot;
use tokio::time::{MissedTickBehavior, interval};

use crate::inline::InlineRenderer;
use crate::login::AuthReply;
use crate::mcp::McpReply;
use crate::render::Offscreen;
use crate::state::{AppState, Effect};
use crate::terminal::TerminalGuard;
use crate::transcript::ViewCache;
use crate::{McpEntry, TuiConfig, UiCommand};

/// ~60 fps.
const FRAME: Duration = Duration::from_millis(16);
/// Agent events handled per wakeup before the loop gets a chance to draw.
const EVENT_BATCH: usize = 256;
/// How often the welcome line re-checks servers that are still connecting.
const MCP_REFRESH: Duration = Duration::from_millis(400);

type Reply<T> = Option<oneshot::Receiver<T>>;

/// Resolve when the reply arrives; never when there is nothing pending.
async fn reply<T>(rx: &mut Reply<T>) -> Result<T, oneshot::error::RecvError> {
    match rx {
        Some(rx) => rx.await,
        None => std::future::pending().await,
    }
}

/// Await a backend reply off the main loop and hand it back, tagged with the
/// request it answers. A dropped channel becomes [`AuthReply::Dropped`].
fn forward<T: Send + 'static, R: Send + 'static>(
    rx: oneshot::Receiver<T>,
    req: u64,
    tx: &UnboundedSender<(u64, R)>,
    dropped: R,
    map: fn(T) -> R,
) {
    let tx = tx.clone();
    tokio::spawn(async move {
        let reply = rx.await.map_or(dropped, map);
        let _ = tx.send((req, reply));
    });
}

/// Draw one frame: wipe the screen first if `/clear` asked for it, then write
/// the transcript lines that became final and redraw the live area.
fn draw_frame(
    renderer: &mut InlineRenderer<io::Stdout>,
    offscreen: &mut Offscreen,
    state: &mut AppState,
    cache: &mut ViewCache,
    size: (u16, u16),
    now: Instant,
    settle_all: bool,
) -> io::Result<()> {
    if std::mem::take(&mut state.needs_screen_clear) {
        renderer.clear_screen()?;
    }
    let frame = offscreen.render(state, cache, size.0, size.1, now, settle_all);
    renderer.present(&frame.scrollback, frame.buffer, frame.cursor)
}

/// Run the interface until the user quits. Returns when the terminal has
/// been restored.
pub async fn run(
    config: TuiConfig,
    mut events: UnboundedReceiver<AgentEvent>,
    commands: UnboundedSender<UiCommand>,
) -> io::Result<()> {
    let _guard = TerminalGuard::enter()?;
    // An ioctl, not a query to the terminal: it works in any pty.
    let mut size = crossterm::terminal::size().unwrap_or((80, 24));
    let mut renderer = InlineRenderer::new(io::stdout(), size.0);
    let mut offscreen = Offscreen::default();

    let mut state = AppState::new(&config);
    let mut cache = ViewCache::default();
    let mut input = EventStream::new();
    let mut tick = interval(FRAME);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let mut models_rx: Reply<Result<Vec<ModelInfo>, String>> = None;
    let mut tools_rx: Reply<Vec<ToolSpec>> = None;
    let (auth_tx, mut auth_rx) = unbounded_channel::<(u64, AuthReply)>();
    let mut clear_rx: Reply<String> = None;
    // The welcome line's view of the MCP servers: asked for once at startup,
    // then again while any server is still connecting.
    let mut mcp_welcome_rx: Reply<Vec<McpEntry>> = None;
    let mut mcp_welcome_next: Option<Instant> = Some(Instant::now());
    let (mcp_tx, mut mcp_rx) = unbounded_channel::<(u64, McpReply)>();

    let mut dirty = true;
    let mut last_draw = Instant::now() - FRAME;
    let mut last_spinner = 0usize;

    loop {
        if dirty && last_draw.elapsed() >= FRAME {
            let now = Instant::now();
            draw_frame(
                &mut renderer,
                &mut offscreen,
                &mut state,
                &mut cache,
                size,
                now,
                false,
            )?;
            dirty = false;
            last_draw = now;
        }
        if state.should_quit {
            break;
        }

        let mut effects: Vec<Effect> = Vec::new();
        tokio::select! {
            biased;
            ev = input.next() => match ev {
                Some(Ok(ev)) => {
                    dirty = true;
                    match ev {
                        Event::Key(k) if k.kind != KeyEventKind::Release => {
                            effects = state.handle_key(k);
                        }
                        Event::Paste(text) => state.handle_paste(&text),
                        Event::Resize(w, h) => {
                            size = (w, h);
                            renderer.resize(w);
                        }
                        _ => {}
                    }
                }
                Some(Err(e)) => return Err(e),
                None => break,
            },
            ev = events.recv() => match ev {
                Some(ev) => {
                    state.apply(ev);
                    // Coalesce a burst of tokens into one frame.
                    for _ in 0..EVENT_BATCH {
                        match events.try_recv() {
                            Ok(ev) => state.apply(ev),
                            Err(_) => break,
                        }
                    }
                    dirty = true;
                }
                None => break, // backend is gone
            },
            r = reply(&mut models_rx) => {
                models_rx = None;
                state.models_loaded(r.unwrap_or_else(|_| Err("backend stopped".into())));
                dirty = true;
            }
            r = reply(&mut tools_rx) => {
                tools_rx = None;
                state.tools_loaded(r.unwrap_or_default());
                dirty = true;
            }
            r = reply(&mut clear_rx) => {
                clear_rx = None;
                if let Ok(id) = r {
                    state.session_cleared(id);
                    dirty = true;
                }
            }
            Some((req, r)) = auth_rx.recv() => {
                effects.extend(state.auth_reply(req, r));
                dirty = true;
            }
            r = reply(&mut mcp_welcome_rx) => {
                mcp_welcome_rx = None;
                if let Ok(entries) = r
                    && state.mcp_loaded(entries)
                {
                    mcp_welcome_next = Some(Instant::now() + MCP_REFRESH);
                }
                dirty = true;
            }
            Some((req, r)) = mcp_rx.recv() => {
                state.mcp_reply(req, r);
                dirty = true;
            }
            _ = tick.tick() => {
                let now = Instant::now();
                dirty |= state.tick(now);
                effects.extend(state.mcp_poll(now));
                if mcp_welcome_rx.is_none() && mcp_welcome_next.is_some_and(|t| now >= t) {
                    mcp_welcome_next = None;
                    let (tx, rx) = oneshot::channel();
                    if commands.send(UiCommand::ListMcp { reply: tx }).is_ok() {
                        mcp_welcome_rx = Some(rx);
                    }
                }
                if state.is_animating() {
                    let frame = cache.frame(now);
                    if frame != last_spinner {
                        last_spinner = frame;
                        dirty = true;
                    }
                }
            }
        }

        // The context window comes from the model list, fetched once the
        // first request has completed.
        if models_rx.is_none() && state.stats.latest_in.is_some() && state.wants_window() {
            effects.push(Effect::RequestModels);
        }
        for effect in effects {
            let sent = match effect {
                Effect::Submit(text) => commands.send(UiCommand::Submit(text)),
                Effect::ActivateSkill { name, input } => {
                    commands.send(UiCommand::ActivateSkill { name, input })
                }
                Effect::Compact { focus } => commands.send(UiCommand::Compact { focus }),
                Effect::Cancel => commands.send(UiCommand::Cancel),
                Effect::SetModel(id) => commands.send(UiCommand::SetModel(id)),
                Effect::SetThinking(level) => commands.send(UiCommand::SetThinking(level)),
                Effect::Clear => {
                    let (tx, rx) = oneshot::channel();
                    clear_rx = Some(rx);
                    commands.send(UiCommand::Clear { reply: tx })
                }
                Effect::RequestModels => {
                    let (tx, rx) = oneshot::channel();
                    models_rx = Some(rx);
                    commands.send(UiCommand::ListModels { reply: tx })
                }
                Effect::RequestTools => {
                    let (tx, rx) = oneshot::channel();
                    tools_rx = Some(rx);
                    commands.send(UiCommand::ListTools { reply: tx })
                }
                Effect::AuthStatus { req } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Status);
                    commands.send(UiCommand::AuthStatus { reply: tx })
                }
                Effect::SaveApiKey {
                    req,
                    provider,
                    new_kind,
                    base_url,
                    key,
                } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Entries);
                    commands.send(UiCommand::SaveApiKey {
                        provider,
                        new_kind,
                        base_url,
                        key,
                        reply: tx,
                    })
                }
                Effect::AddKeyless {
                    req,
                    provider,
                    kind,
                    base_url,
                } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Entries);
                    commands.send(UiCommand::AddKeyless {
                        provider,
                        kind,
                        base_url,
                        reply: tx,
                    })
                }
                Effect::BeginOAuth {
                    req,
                    provider,
                    new_kind,
                } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Oauth);
                    commands.send(UiCommand::BeginOAuth {
                        provider,
                        new_kind,
                        reply: tx,
                    })
                }
                Effect::AwaitOAuth {
                    req,
                    provider,
                    new_kind,
                    start,
                } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Entries);
                    commands.send(UiCommand::AwaitOAuth {
                        provider,
                        new_kind,
                        start,
                        reply: tx,
                    })
                }
                Effect::CancelOAuth => commands.send(UiCommand::CancelOAuth),
                Effect::CompleteOAuth {
                    req,
                    provider,
                    new_kind,
                    start,
                    pasted,
                } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Entries);
                    commands.send(UiCommand::CompleteOAuth {
                        provider,
                        new_kind,
                        start,
                        pasted,
                        reply: tx,
                    })
                }
                Effect::Logout { req, provider } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &auth_tx, AuthReply::Dropped, AuthReply::Entries);
                    commands.send(UiCommand::Logout {
                        provider,
                        reply: tx,
                    })
                }
                Effect::McpList { req } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &mcp_tx, McpReply::Dropped, McpReply::List);
                    commands.send(UiCommand::ListMcp { reply: tx })
                }
                Effect::McpAction { req, name, action } => {
                    let (tx, rx) = oneshot::channel();
                    forward(rx, req, &mcp_tx, McpReply::Dropped, McpReply::Done);
                    commands.send(UiCommand::McpAction {
                        name,
                        action,
                        reply: tx,
                    })
                }
                Effect::Quit => Ok(()), // `should_quit` ends the loop
            };
            if sent.is_err() {
                state.push_notice("The backend stopped responding.", true);
                dirty = true;
            }
        }
    }
    // Everything still live becomes final, then the live area goes away so
    // the shell continues right below the transcript.
    draw_frame(
        &mut renderer,
        &mut offscreen,
        &mut state,
        &mut cache,
        size,
        Instant::now(),
        true,
    )?;
    renderer.finish()
}
