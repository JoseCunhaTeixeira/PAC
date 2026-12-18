import {
  type ReactNode,
  useCallback,
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { Link } from "react-router-dom";
import { API, fetchJson, messageOf, Refused, sent } from "./api";
import { mergedEvents } from "./chatEvents";
import { follow } from "./components/jobs";
import {
  ArrowDownIcon,
  ArrowRightIcon,
  CheckIcon,
  ChevronIcon,
  CrossIcon,
  PlusIcon,
  SendIcon,
  SlidersIcon,
  SparklesIcon,
  StopIcon,
  TrashIcon,
} from "./kit/icons";
import { atBottom } from "./kit/following";
import { PageHero } from "./kit/kit";
import { useJson } from "./kit/useJson";
import { QuestionDialog } from "./QuestionDialog";
import { answeringOf, answerText } from "./question";
import { complete, useSettingsPopup } from "./components/agentSettings";
import { stepLabel } from "./components/agentSteps";
import { usePageTitle } from "./kit/pageTitle";
import { readStored, writeStored } from "./kit/stored";
import "./ChatPage.css";
import type {
  SchemaAgentSettings as AgentSettings,
  SchemaAgentStatus as AgentStatus,
  SchemaAnswering as Answering,
  SchemaChatEvent as ChatEvent,
  SchemaInvertedRun as InvertedRun,
  SchemaNewSession as NewSession,
  SchemaQuestion as Question,
  SchemaSessionEvents as SessionEvents,
  SchemaSessionInfo as SessionInfo,
  SchemaTokens as Tokens,
} from "./schema";
import { plural } from "./kit/numbers";

// How long the check of the agent may take, in seconds, as the backend's (CHECK_S): the badge
// counts it down.
const CHECK_S = 60;
// What a conversation cleared under the page says: the settings changed elsewhere.
const CLEARED =
  "Settings changed. The conversations were cleared. A line goes on where it stopped when you ask again.";

// The conversation this tab shows, to find it again when the page comes back.
const SESSION_KEY = "pac.agent.session";

function remembered(): string | null {
  return readStored<string>(SESSION_KEY) ?? null;
}

function remember(id: string | null) {
  writeStored(SESSION_KEY, id);
}

/** "14:32", or "26 Sept" for another day. */
function when(iso: string): string {
  const date = new Date(iso);
  const today = new Date().toDateString() === date.toDateString();
  return today
    ? date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })
    : date.toLocaleDateString("en-GB", { day: "numeric", month: "short" });
}

// A tool call the agent made. PACo's loop reports it as "-> name(arguments)", its arguments the
// JSON object the model sent, followed by " refused: why" when it left the call unmade; a line
// "failed: why" follows a call that failed.
interface Step {
  tool: string;
  args: string;
  state: "done" | "refused" | "failed";
  note: string | null;
}

// Steps that read the same, merged: how many, and the latest of them.
interface StepGroup {
  step: Step;
  count: number;
}

// A question, the steps taken for it, the assistant's question it ended on (its file in the
// processing folder), and the answer, the error, or the stop, with the runs its tools read
// inverted.
interface Turn {
  key: number;
  question: string | null;
  steps: Step[];
  asked: string | null;
  answer: string | null;
  tokens: Tokens | null;
  error: string | null;
  stopped: string | null;
  runs: InvertedRun[];
}

// A running tool's progress, as PACo reports it: "<tool>: 3 of 4 windows".
interface Progress {
  tool: string;
  text: string;
  fraction: number | null;
}

// Requests to start from.
const EXAMPLES = [
  "Which profiles can I process?",
  "Process a profile step by step",
  "What does a dispersion image show?",
  "How do I pick a dispersion curve by hand?",
  "Invert the last run's curves into soils",
];

const CALL = /^-> (\w+)\((.*)\)(?: refused: (.*))?$/s;

// Why PACo's loop left a call unmade, in the user's words.
const NOT_RUN: Record<string, string> = {
  "made already": "made already in this answer",
  "the same call just failed": "it had just failed",
};

// How often a conversation answering is asked for what it said since.
const FOLLOW_EVERY_MS = 1_000;

export default function ChatPage() {
  usePageTitle("AI agent");
  const [status, setStatus] = useState<AgentStatus | null>(null);
  const [checkLeftS, setCheckLeftS] = useState(CHECK_S);
  const [session, setSession] = useState<string | null>(null);
  const [sessions, setSessions] = useState<SessionInfo[]>([]);
  const [events, setEvents] = useState<ChatEvent[]>([]);
  // The messages sent behind the answer running, answered after it, in order.
  const [queued, setQueued] = useState<string[]>([]);
  // The message just sent, drawn at once as its turn until the conversation's next read holds it
  // (in its turn, or queued behind the answer running): the turn before it no longer drawn as
  // running meanwhile.
  const [justSent, setJustSent] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // A message on its way: the question it answers no longer waits.
  const [sending, setSending] = useState(false);
  // The question the choosing page was opened for (its file), until it closes.
  const [openFor, setOpenFor] = useState<string | null>(null);
  const [stopping, setStopping] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [closed, setClosed] = useState(false);
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [unfolded, setUnfolded] = useState<ReadonlySet<number>>(new Set());
  const [listOpen, setListOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const pollRef = useRef<(() => void) | null>(null);
  // The events shown, which the next poll asks after: each taken once, in order (mergedEvents).
  const heldRef = useRef<ChatEvent[]>([]);
  const hold = useCallback((held: ChatEvent[]) => {
    heldRef.current = held;
    setEvents(held);
  }, []);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  // The log follows the newest message while you are at its bottom; scrolled up, it keeps your
  // place, and the Latest button's dot says something came meanwhile.
  const followingRef = useRef(true);
  const [following, setFollowing] = useState(true);
  const [unseen, setUnseen] = useState(false);
  const follows = useCallback((yes: boolean) => {
    followingRef.current = yes;
    setFollowing(yes);
    if (yes) setUnseen(false);
  }, []);
  // Down to the newest message, followed again.
  const toLatest = () => {
    follows(true);
    const box = scrollRef.current;
    if (box) box.scrollTop = box.scrollHeight;
  };

  const stopPolling = () => {
    pollRef.current?.();
    pollRef.current = null;
  };

  const checkStatus = useCallback(() => {
    fetchJson<AgentStatus>(`${API}/agent/status`).then(setStatus, (err: unknown) => setError(messageOf(err)));
  }, []);
  // The check's countdown, a second at a time while it runs.
  useEffect(() => {
    if (status !== null) return;
    const timer = window.setInterval(() => setCheckLeftS((leftS) => Math.max(0, leftS - 1)), 1_000);
    return () => window.clearInterval(timer);
  }, [status]);

  // The settings popup. New settings clear the conversations: the page shows a new one, and the
  // agent's state read again.
  const settings = useSettingsPopup();
  const takeSaved = useEffectEvent(() => {
    recheck();
    newConversation();
    setError(CLEARED);
    void refreshList();
  });
  // A save made while the page shows: one made before it opened is already taken.
  const savesSeen = useRef(settings.saved);
  useEffect(() => {
    if (settings.saved === savesSeen.current) return;
    savesSeen.current = settings.saved;
    takeSaved();
  }, [settings.saved]);
  // On this page alone, the popup opens by itself while the settings are incomplete.
  const openIncomplete = useEffectEvent((found: AgentSettings) => {
    if (!complete(found)) settings.open();
  });
  useEffect(() => {
    let cancelled = false;
    fetchJson<AgentSettings>(`${API}/agent/settings`)
      .then((found) => {
        if (!cancelled) openIncomplete(found);
      })
      .catch(() => null);
    return () => {
      cancelled = true;
    };
  }, []);

  // The conversations the server keeps, the latest first.
  const refreshList = useCallback(async (): Promise<SessionInfo[]> => {
    const listed = await fetchJson<SessionInfo[]>(`${API}/agent/sessions`).catch(() => null);
    if (listed) setSessions(listed);
    return listed ?? [];
  }, []);

  // The conversations' menu closes on a click elsewhere, or Escape.
  useEffect(() => {
    if (!listOpen) return;
    function away(event: MouseEvent) {
      const target = event.target as Node;
      if (
        !menuRef.current?.contains(target) &&
        !toggleRef.current?.contains(target)
      )
        setListOpen(false);
    }
    function escape(event: KeyboardEvent) {
      if (event.key === "Escape") setListOpen(false);
    }
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", escape);
    };
  }, [listOpen]);

  // The text box grows with its text, up to its maximum height.
  useLayoutEffect(() => {
    const box = inputRef.current;
    if (!box) return;
    box.style.height = "auto";
    box.style.height = `${box.scrollHeight}px`;
  }, [text]);

  const poll = useCallback(
    (id: string) => {
      stopPolling();
      pollRef.current = follow<SessionEvents>(
        () => `${API}/agent/sessions/${id}/events?after=${heldRef.current.length}`,
        FOLLOW_EVERY_MS,
        (body) => {
          hold(mergedEvents(heldRef.current, body.events));
          setJustSent(null);
          setQueued(body.queued);
          setBusy(body.busy);
          setStopping(body.stopping);
          setProgress(body.progress);
          setClosed(body.closed);
          if (!body.busy) void refreshList();
          return !body.busy;
        },
        (refused) => {
          // Cleared: the agent's settings changed, in another tab or browser.
          if (refused.status === 404) {
            remember(null);
            setSession(null);
          }
          setError(refused.status === 404 ? CLEARED : refused.message);
          setJustSent(null);
          setBusy(false);
        },
      );
    },
    [refreshList, hold],
  );

  // A conversation shown whole, and followed while it answers.
  const open = useCallback(
    async (id: string) => {
      stopPolling();
      setError(null);
      follows(true);
      const body = await fetchJson<SessionEvents>(`${API}/agent/sessions/${id}/events?after=0`).catch(() => null);
      if (!body) {
        remember(null);
        setSession(null);
        return;
      }
      remember(id);
      setSession(id);
      setUnfolded(new Set());
      hold(body.events);
      setJustSent(null);
      setQueued(body.queued);
      setBusy(body.busy);
      setStopping(body.stopping ?? false);
      setProgress(body.progress);
      setClosed(body.closed);
      if (body.busy) poll(id);
    },
    [poll, follows, hold],
  );

  // Back on the page: the conversation this tab showed, else one still answering.
  useEffect(() => {
    checkStatus();
    let cancelled = false;
    Promise.resolve()
      .then(refreshList)
      .then((listed) => {
        if (cancelled) return;
        const mine = remembered();
        const found =
          listed.find((one) => one.id === mine) ??
          listed.find((one) => one.busy);
        if (found) void open(found.id);
      });
    return () => {
      cancelled = true;
      stopPolling();
    };
  }, [checkStatus, refreshList, open]);

  // A new conversation, shown empty: its id, or none when the agent cannot run.
  async function begin(): Promise<string | null> {
    const created = await fetchJson<NewSession>(`${API}/agent/sessions`, { method: "POST" }).catch((err: unknown) => {
      setError(messageOf(err));
      return null;
    });
    if (!created) return null;
    const id = created.id;
    remember(id);
    setSession(id);
    hold([]);
    setQueued([]);
    setUnfolded(new Set());
    setClosed(false);
    return id;
  }

  // The text typed sent, then cleared; sent once, a second Enter while it goes doing nothing.
  const posting = useRef(false);
  async function send() {
    const message = text.trim();
    if (!message || posting.current) return;
    posting.current = true;
    try {
      if (await post(message)) setText("");
    } finally {
      posting.current = false;
    }
  }

  /** `message` sent in the conversation shown, else in a new one: answered at once, or after the
   * answers running and queued; from the choosing page, with what its answer names (`answering`).
   * Whether it was sent. */
  async function post(message: string, answering?: Answering): Promise<boolean> {
    setError(null);
    setSending(true);
    toLatest();
    try {
      let id = session && !closed ? session : await begin();
      if (!id) return false;
      // Sent: nothing; refused: why.
      const ask = (to: string) =>
        fetchJson<null>(`${API}/agent/sessions/${to}/messages`, sent({ text: message, answering })).then(
          () => null,
          (err: unknown) => err,
        );
      let refused = await ask(id);
      // Cleared (the settings changed, in another tab) or ended meanwhile: the message starts a
      // new conversation; cleared, said, the agent's model read again.
      const cleared = refused instanceof Refused && refused.status === 404;
      if (cleared || (refused instanceof Refused && refused.status === 410)) {
        id = await begin();
        if (!id) return false;
        refused = await ask(id);
        if (cleared) {
          setError(CLEARED);
          recheck();
        }
      }
      if (refused) {
        setError(messageOf(refused));
        return false;
      }
      // Answered after the answer running: queued behind it; else its turn begins.
      if (busy) setQueued((held) => [...held, message]);
      else setJustSent(message);
      setBusy(true);
      poll(id);
      void refreshList();
      return true;
    } finally {
      setSending(false);
    }
  }

  // The answer running, and all it started: at once, what had finished kept.
  function stop() {
    if (!session) return;
    setStopping(true);
    fetchJson<void>(`${API}/agent/sessions/${session}/stop`, { method: "POST" }).catch((err: unknown) => setError(messageOf(err)));
  }

  // A conversation deleted: its answer stopped first if it runs.
  async function remove(id: string) {
    await fetchJson<void>(`${API}/agent/sessions/${id}`, { method: "DELETE" }).catch(() => null);
    if (id === session) newConversation();
    void refreshList();
  }

  // A new conversation; the others stay in the list.
  function newConversation() {
    stopPolling();
    follows(true);
    remember(null);
    setSession(null);
    hold([]);
    setJustSent(null);
    setQueued([]);
    setUnfolded(new Set());
    setBusy(false);
    setStopping(false);
    setProgress(null);
    setClosed(false);
    setError(null);
    inputRef.current?.focus();
  }

  // The agent checked again, the badge counting the check down.
  function recheck() {
    setStatus(null);
    setCheckLeftS(CHECK_S);
    checkStatus();
  }

  function toggle(key: number) {
    setUnfolded((previous) => {
      const next = new Set(previous);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  function start(example: string) {
    setText(example);
    inputRef.current?.focus();
  }

  const turns = turnsOf(events);
  const running = progressOf(progress);
  // The assistant's question that waits (waitingOf), while nothing is sent or queued, the
  // conversation on. Its button, under the last answer, opens the choosing page, never the page
  // itself.
  const last = turns.at(-1);
  const waiting = !busy && !sending && !closed && queued.length === 0 ? waitingOf(turns) : null;
  const asked = useJson<Question>(
    waiting && `${API}/agent/questions/${waiting.split("/").map(encodeURIComponent).join("/")}`,
  );

  // The newest message in view, a question's button too once it is read, while you follow;
  // else the Latest button's dot.
  const arrived = useEffectEvent(() => {
    const box = scrollRef.current;
    if (!box) return;
    if (followingRef.current) box.scrollTop = box.scrollHeight;
    else setUnseen(true);
  });
  useLayoutEffect(() => {
    arrived();
  }, [events, queued, busy, progress, asked.data]);

  const listed = sessions.filter((one) => one.title || one.id === session);
  const answering = sessions.some((one) => one.busy);

  return (
    <div className="chat-page">
      <div className="chat-top">
        <PageHero
          icon={<SparklesIcon size={24} />}
          title="AI agent"
          subtitle="PACo processes profiles and answers questions about MASW and PAC"
          art="agent"
          className="chat-hero"
        >
          <div className="chat-header-actions">
            <StatusBadge status={status} leftS={checkLeftS} onClick={settings.open} />
            <button
              ref={toggleRef}
              className={
                "chat-quiet chat-conversations" + (listOpen ? " open" : "")
              }
              onClick={() => {
                if (!listOpen) void refreshList();
                setListOpen(!listOpen);
              }}
              aria-expanded={listOpen}
              aria-haspopup="menu"
            >
              {answering && (
                <span className="chat-spinner" aria-label="One is answering" />
              )}
              Conversations
              <ChevronIcon size={14} />
            </button>
          </div>
        </PageHero>

        {/* The conversations the server keeps, under their button: the header band clips. */}
        {listOpen && (
          <div
            className="chat-menu"
            ref={menuRef}
            role="menu"
            aria-label="Conversations"
          >
            <button
              className="chat-menu-new"
              role="menuitem"
              onClick={() => {
                newConversation();
                setListOpen(false);
              }}
              disabled={session === null}
            >
              <PlusIcon size={15} /> New conversation
            </button>
            {listed.length > 0 && (
              <div className="chat-menu-list">
                {listed.map((one) => (
                  <div
                    key={one.id}
                    className={
                      "chat-menu-row" + (one.id === session ? " active" : "")
                    }
                  >
                    <button
                      className="chat-menu-open"
                      role="menuitem"
                      onClick={() => {
                        void open(one.id);
                        setListOpen(false);
                      }}
                      aria-current={one.id === session ? "true" : undefined}
                    >
                      <span className="chat-menu-title">
                        {one.title || "New conversation"}
                      </span>
                      <span className="chat-menu-when">
                        {one.busy && (
                          <span
                            className="chat-spinner"
                            aria-label="Answering"
                          />
                        )}
                        {one.busy ? "answering" : when(one.updated_at)}
                        {!one.busy && one.tokens && ` · ${counted(one.tokens.prompt_token_count + one.tokens.completion_token_count)} tokens`}
                      </span>
                    </button>
                    <button
                      className="chat-menu-delete"
                      onClick={() => void remove(one.id)}
                      aria-label="Delete"
                      data-tip={
                        "Delete\nA running answer is stopped first"
                      }
                    >
                      <TrashIcon size={14} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="chat-log">
        <div
          className="chat-scroll"
          ref={scrollRef}
          role="log"
          aria-live="polite"
          onScroll={(event) => follows(atBottom(event.currentTarget))}
        >
          {status && !status.available && (
            <div className="chat-unavailable">
              <p style={{ margin: "0 0 6px", fontWeight: 600 }}>
                The AI agent is not available.
              </p>
              <p style={{ margin: "0 0 6px" }}>{status.reason}</p>
              <p style={{ margin: "0 0 12px" }}>
                The rest of PAC works without it.
              </p>
              <span className="chat-unavailable-actions">
                <button className="chat-quiet" onClick={settings.open}>
                  Open the agent&apos;s settings
                </button>
                <button className="chat-quiet" onClick={recheck}>
                  Check again
                </button>
              </span>
            </div>
          )}
          {status?.available && turns.length === 0 && (
            <Welcome onPick={start} />
          )}
          {turns.map((turn, i) => (
            <TurnView
              key={turn.key}
              turn={turn}
              live={busy && justSent === null && i === turns.length - 1}
              progress={running}
              unfolded={unfolded.has(turn.key)}
              onToggle={() => toggle(turn.key)}
              asked={turn === last && waiting ? asked.data : null}
              askedError={turn === last && waiting ? asked.error : null}
              onChoose={() => setOpenFor(waiting)}
            />
          ))}
          {justSent !== null && (
            <TurnView
              turn={sentTurn(justSent)}
              live
              progress={null}
              unfolded={false}
              onToggle={() => {}}
              asked={null}
              askedError={null}
              onChoose={() => {}}
            />
          )}
          {queued.map((message, i) => (
            <section key={i} className="chat-turn">
              <div className="chat-question chat-queued" data-kind="queued">
                {message}
                <span className="chat-queued-tag">Queued</span>
              </div>
            </section>
          ))}
          {closed && (
            <p className="chat-note">
              This conversation has ended. Your next message starts a new one.
            </p>
          )}
          {error && <div className="chat-error">{error}</div>}
        </div>
        {!following && (
          <button className="chat-to-bottom" onClick={toLatest} aria-label="Latest" data-tip="Latest">
            <ArrowDownIcon size={18} />
            {unseen && <span className="chat-to-bottom-dot" aria-hidden="true" />}
          </button>
        )}
      </div>

      {waiting && asked.data && (
        <QuestionDialog
          key={waiting}
          question={asked.data}
          open={openFor === waiting}
          onClose={() => setOpenFor(null)}
          onAnswer={(answer) => {
            setOpenFor(null);
            void post(answerText(answer), answeringOf(waiting, answer));
          }}
        />
      )}

      {status?.available && (
        <div className="chat-composer-wrap">
          {/* While a job's progress shows, nothing is sent: Stop changes course. */}
          <div className={"chat-composer" + (progress !== null ? " computing" : "")}>
            <textarea
              ref={inputRef}
              rows={1}
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void send();
                }
              }}
              disabled={progress !== null}
              placeholder={
                progress !== null
                  ? "PACo is computing. Stop it to change course."
                  : "Ask PACo to process a profile, or ask about MASW or how to use PAC…"
              }
              aria-label="Your request"
            />
            {busy && (
              <button
                className="chat-send chat-stop"
                onClick={stop}
                disabled={stopping}
                aria-label={stopping ? "Stopping" : "Stop"}
                data-tip={
                  stopping
                    ? "Stopping…"
                    : "Stop now\nThe answer, and all it started\nWhat finished is kept"
                }
              >
                {stopping ? (
                  <span className="chat-spinner" />
                ) : (
                  <StopIcon size={16} />
                )}
              </button>
            )}
            <button
              className="chat-send"
              onClick={() => void send()}
              disabled={progress !== null || !text.trim() || sending}
              aria-label="Send"
              data-tip={busy ? "Send\nAnswered after the answer running" : "Send"}
            >
              <SendIcon size={18} />
            </button>
          </div>
          <p className="chat-hint">
            Enter to send, Shift+Enter for a new line.
          </p>
        </div>
      )}
    </div>
  );
}

// The agent's state and its model: a click opens its settings.
function StatusBadge({
  status,
  leftS,
  onClick,
}: {
  status: AgentStatus | null;
  leftS: number; // the check's seconds left, while it runs
  onClick: () => void;
}) {
  const ready = status?.available === true;
  const label = status === null ? `Checking… ${leftS} s` : ready ? (status.model ?? "Ready") : "Unavailable";
  return (
    <button type="button" className="chat-status" aria-haspopup="dialog" onClick={onClick}>
      <span className={ready ? "chat-status-dot ready" : "chat-status-dot"} />
      {label}
      <SlidersIcon size={13} />
    </button>
  );
}

function Welcome({ onPick }: { onPick: (example: string) => void }) {
  return (
    <div className="chat-welcome">
      <div className="chat-welcome-icon">
        <SparklesIcon size={26} />
      </div>
      <h2 className="chat-welcome-title">What would you like to know?</h2>
      <p className="chat-welcome-text">
        Ask in plain words, or start from one of these.
      </p>
      <div className="chat-chips">
        {EXAMPLES.map((example) => (
          <button
            key={example}
            className="chat-chip"
            onClick={() => onPick(example)}
          >
            {example}
          </button>
        ))}
      </div>
    </div>
  );
}

function TurnView({
  turn,
  live,
  progress,
  unfolded,
  onToggle,
  asked,
  askedError,
  onChoose,
}: {
  turn: Turn;
  live: boolean;
  progress: Progress | null;
  unfolded: boolean;
  onToggle: () => void;
  // The question the turn ended on, while it waits (read), or why it could not be read.
  asked: Question | null;
  askedError: string | null;
  onChoose: () => void;
}) {
  const count = turn.steps.length;
  const last = turn.steps[count - 1];
  // While the agent works, its latest call is under way; after a refused or failed one, it is
  // thinking about its next step.
  const underWay = live && last?.state === "done";
  const thinking = live && !underWay;
  const groups = grouped(turn.steps);
  return (
    <section className="chat-turn">
      {turn.question && (
        <div className="chat-question" data-kind="user">
          {turn.question}
        </div>
      )}
      {count > 0 && (
        <div>
          {!live && (
            <button
              className="chat-steps-toggle"
              aria-expanded={unfolded}
              onClick={onToggle}
            >
              <ChevronIcon size={14} />
              {plural(count, "step")}
            </button>
          )}
          {(live || unfolded) && (
            <ol className="chat-step-list">
              {groups.map((group, i) => {
                const current = underWay && i === groups.length - 1;
                // A tool that reports no progress must not show the previous tool's.
                const own =
                  current && progress?.tool === group.step.tool
                    ? progress
                    : null;
                return (
                  <StepRow
                    key={i}
                    step={group.step}
                    count={group.count}
                    underWay={current}
                    progress={own}
                  />
                );
              })}
            </ol>
          )}
        </div>
      )}
      {thinking && (
        <div className="chat-thinking">
          <span className="chat-spinner" /> Thinking…
        </div>
      )}
      {turn.answer !== null && (
        <div className="chat-answer" data-kind="answer">
          <Markdown text={turn.answer} />
          {turn.tokens && (
            <p className="chat-tokens">{tokensSaid(turn.tokens)}</p>
          )}
        </div>
      )}
      {asked && (
        <button type="button" className="chat-choose" onClick={onChoose}>
          {asked.kind === "set" ? "Choose" : "Check the picks"}
        </button>
      )}
      {askedError && <div className="chat-error">The question could not be read: {askedError}</div>}
      {turn.error !== null && (
        <div className="chat-error" data-kind="error">
          {turn.error}
        </div>
      )}
      {turn.stopped !== null && (
        <p className="chat-stopped" data-kind="stopped">
          <StopIcon size={12} /> {turn.stopped}
        </p>
      )}
      <RunLinks runs={turn.runs} />
    </section>
  );
}

/** The runs an answer's tools read inverted, each where the inversion pages link it: its models,
 * its soils' sections, in Visualization; each named when the answer read several. */
function RunLinks({ runs }: { runs: InvertedRun[] }) {
  if (runs.length === 0) return null;
  const several = new Set(runs.map((run) => run.folder)).size > 1;
  return (
    <span className="run-next chat-runs">
      {runs.map((run) => (
        <Link
          key={`${run.folder} ${run.stage}`}
          to={`/processing/visualization?run=${encodeURIComponent(run.folder)}&tab=${run.stage}`}
        >
          {run.stage === "inversion" ? "See the models" : "See the sections"}
          {several && ` of ${run.folder}`} <ArrowRightIcon size={13} />
        </Link>
      ))}
    </span>
  );
}

/** A count in few figures: 950, 1.2k, 894k, 1.2M. */
function counted(value: number): string {
  if (value < 1_000) return String(value);
  if (value < 10_000) return `${(value / 1_000).toFixed(1)}k`;
  if (value < 1_000_000) return `${Math.round(value / 1_000)}k`;
  return `${(value / 1_000_000).toFixed(1)}M`;
}

/** An answer's tokens: "894k tokens in (767k cached), 13k out". */
function tokensSaid(tokens: Tokens): string {
  const cached = tokens.cached_token_count ? ` (${counted(tokens.cached_token_count)} cached)` : "";
  return `${counted(tokens.prompt_token_count)} tokens in${cached}, ${counted(tokens.completion_token_count)} out`;
}

function StepRow({
  step,
  count,
  underWay,
  progress,
}: {
  step: Step;
  count: number;
  underWay: boolean;
  progress: Progress | null;
}) {
  const icon = underWay ? (
    <span className="chat-spinner" />
  ) : step.state === "done" ? (
    <CheckIcon size={15} />
  ) : (
    <CrossIcon size={15} />
  );
  return (
    <li
      className={`chat-step chat-step-${underWay ? "running" : step.state}`}
      data-kind="step"
    >
      <span className="chat-step-icon">{icon}</span>
      <span>
        {stepLabel(step.tool, step.args, underWay ? "running" : step.state)}
        {count > 1 && <span className="chat-step-count"> ×{count}</span>}
        {progress && (
          <span className="chat-step-progress"> · {progress.text}</span>
        )}
        {step.note && (
          <span className="chat-step-note">
            {step.state === "refused"
              ? `Not run: ${NOT_RUN[step.note] ?? step.note.replace(/^Not called: /, "")}`
              : `Failed: ${step.note}`}
          </span>
        )}
        {progress?.fraction != null && (
          <span className="chat-bar">
            <span style={{ width: `${progress.fraction * 100}%` }} />
          </span>
        )}
      </span>
    </li>
  );
}

/** The turn of a message sent that the conversation does not hold yet: its question alone. */
function sentTurn(question: string): Turn {
  return { key: -1, question, steps: [], asked: null, answer: null, tokens: null, error: null, stopped: null, runs: [] };
}

function turnsOf(events: ChatEvent[]): Turn[] {
  const turns: Turn[] = [];
  for (const event of events) {
    if (event.kind === "user" || turns.length === 0) {
      turns.push({
        key: event.index,
        question: event.kind === "user" ? event.text : null,
        steps: [],
        asked: null,
        answer: null,
        tokens: null,
        error: null,
        stopped: null,
        runs: [],
      });
      if (event.kind === "user") continue;
    }
    const turn = turns[turns.length - 1];
    if (event.kind === "step") {
      const call = CALL.exec(event.text);
      const last = turn.steps[turn.steps.length - 1];
      if (call) {
        turn.steps.push({ tool: call[1], args: call[2], state: call[3] ? "refused" : "done", note: call[3] ?? null });
      } else if (event.text.startsWith("failed:") && last) {
        last.state = "failed";
        last.note = event.text.slice("failed:".length).trim();
      }
    } else if (event.kind === "question") {
      turn.asked = event.text;
    } else if (event.kind === "answer") {
      turn.answer = event.text;
      turn.tokens = event.tokens ?? null;
      turn.runs = event.runs ?? [];
    } else if (event.kind === "stopped") {
      turn.stopped = event.text;
      turn.runs = event.runs ?? [];
    } else {
      turn.error = event.text;
      turn.runs = event.runs ?? [];
    }
  }
  return turns;
}

/** The question the assistant waits on: the last one asked, unless a later answer inverted its
 * line (the inversion ends it). An answer that asks nothing, fails or is stopped leaves it
 * waiting. */
function waitingOf(turns: Turn[]): string | null {
  let waiting: string | null = null;
  for (const turn of turns) {
    const inverted = turn.steps.some((step) => step.tool === "invert" && step.state === "done");
    if (inverted && turn.stopped === null) waiting = null;
    if (turn.asked) waiting = turn.asked;
  }
  return waiting;
}

/** The steps that read the same merged, each with how many, in the order of their last call:
 * the step under way comes last. */
function grouped(steps: Step[]): StepGroup[] {
  const found = new Map<string, StepGroup & { at: number }>();
  steps.forEach((step, at) => {
    const key = `${step.state}|${stepLabel(step.tool, step.args, step.state)}`;
    found.set(key, { step, count: (found.get(key)?.count ?? 0) + 1, at });
  });
  return [...found.values()].sort((a, b) => a.at - b.at);
}

function progressOf(progress: string | null): Progress | null {
  const found = progress ? /^(\w+): (.*)$/s.exec(progress) : null;
  if (!found) return null;
  const [, tool, text] = found;
  const count = /(\d+(?:\.\d+)?) of (\d+(?:\.\d+)?)/.exec(text);
  const fraction =
    count && Number(count[2]) > 0
      ? Math.min(1, Number(count[1]) / Number(count[2]))
      : null;
  return { tool, text, fraction };
}

// The model writes Markdown: bold, code, headings, lists and tables, drawn as elements (never as
// HTML).
function inline(text: string, key: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
      return <strong key={`${key}-${i}`}>{part.slice(2, -2)}</strong>;
    }
    if (part.length > 2 && part.startsWith("`") && part.endsWith("`")) {
      return <code key={`${key}-${i}`}>{part.slice(1, -1)}</code>;
    }
    return part;
  });
}

// A table's row, its cells between pipes ("| a | b |"); the rule under its header, dashes between
// pipes ("|---|:---:|").
const TABLE_ROW = /^\s*\|(.*)\|\s*$/;
const TABLE_RULE = /^\s*\|(\s*:?-+:?\s*\|)+\s*$/;
const cellsOf = (row: string) => TABLE_ROW.exec(row)![1].split("|").map((cell) => cell.trim());

function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let items: ReactNode[] = [];
  let ordered = false;
  const flush = (key: string) => {
    if (items.length === 0) return;
    blocks.push(
      ordered ? <ol key={key}>{items}</ol> : <ul key={key}>{items}</ul>,
    );
    items = [];
  };
  const lines = text.split("\n");
  // A table: its header, its rule, then its rows while lines are rows.
  let tableEnd = -1;
  lines.forEach((line, i) => {
    if (i < tableEnd) return;
    if (TABLE_ROW.test(line) && TABLE_RULE.test(lines[i + 1] ?? "")) {
      flush(`list-${i}`);
      tableEnd = i + 2;
      while (tableEnd < lines.length && TABLE_ROW.test(lines[tableEnd])) tableEnd += 1;
      const rows = lines.slice(i + 2, tableEnd).map(cellsOf);
      blocks.push(
        <div key={i} className="table-wrap chat-table">
          <table>
            <thead>
              <tr>
                {cellsOf(line).map((cell, column) => (
                  <th key={column}>{inline(cell, `${i}-${column}`)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((cells, row) => (
                <tr key={row}>
                  {cells.map((cell, column) => (
                    <td key={column}>{inline(cell, `${i}-${row}-${column}`)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      return;
    }
    const bullet = /^(\s*)[-*]\s+(.*)$/.exec(line);
    const numbered = bullet ? null : /^(\s*)\d+[.)]\s+(.*)$/.exec(line);
    const item = bullet ?? numbered;
    if (item) {
      if (items.length > 0 && (numbered !== null) !== ordered)
        flush(`list-${i}`);
      ordered = numbered !== null;
      items.push(
        <li key={i} style={{ marginLeft: item[1].length * 6 }}>
          {inline(item[2], String(i))}
        </li>,
      );
      return;
    }
    flush(`list-${i}`);
    const heading = /^#{1,6}\s+(.*)$/.exec(line);
    if (heading) {
      blocks.push(
        <p key={i} className="chat-heading">
          {inline(heading[1], String(i))}
        </p>,
      );
    } else if (line.trim()) {
      blocks.push(<p key={i}>{inline(line, String(i))}</p>);
    }
  });
  flush("list-end");
  return <>{blocks}</>;
}
