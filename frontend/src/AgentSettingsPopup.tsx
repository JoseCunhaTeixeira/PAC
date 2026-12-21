import { useEffect, useRef, useState, type ReactNode } from "react";
import { flushSync } from "react-dom";
import { API, messageOf, fetchJson, sent } from "./api";
import {
  CHOICE_FIELDS,
  choicesOf,
  reasonsOf,
  textsOf,
  type ChoiceReasons,
  type ChoiceTexts,
} from "./components/assistantChoices";
import { memoryWarning, workerCountOf, workerReasonOf } from "./components/assistantWorkers";
import { bringFirstWrong } from "./kit/firstWrong";
import { Callout, Failed, FieldError, Loading, Refusals, WarningSign } from "./kit/kit";
import { useJson } from "./kit/useJson";
import { useModal } from "./kit/modal";
import { CrossIcon, LockIcon, UndoIcon } from "./kit/icons";
import { thousands } from "./kit/numbers";
import "./AgentSettingsPopup.css";
import type {
  SchemaAgentSettings as AgentSettings,
  SchemaSavedSettings as SavedSettings,
  SchemaAssistantChoices as AssistantChoices,
  SchemaAssistantWorkers as AssistantWorkers,
  SchemaConnectionTest as ConnectionTest,
  SchemaMachine as Machine,
} from "./schema";

// The agent's settings, in a popup over any page: its model (GET/PUT /agent/settings), and folded
// under it the advanced settings: the workers the assistant's jobs take (GET/PUT /agent/workers)
// and what it tries (GET/PUT /agent/choices). Nothing is chosen for the user: the popup starts from
// what is set (saved here, or in .env); a model is saved once one is chosen, the others on their
// own.

// No reason to show of the choices.
const NO_REASONS: ChoiceReasons = { byKey: {}, whole: [] };

// What a save sends before the model, each in turn.
type SavedPart = "choices" | "workers";
const savedSaid = (parts: SavedPart[]) => `The ${parts.join(" and the ")} were saved.`;

// Where the model is: a provider's API, or the user's server.
type Way = "api" | "server";
type Api = "anthropic" | "openai" | "gemini" | "mistral";

interface Option<T extends string> {
  value: T;
  label: string;
  note?: string;
}

const WAYS: Option<Way>[] = [
  { value: "api", label: "A provider's API", note: "Claude, OpenAI, Gemini or Mistral, with your key" },
  { value: "server", label: "Your server", note: "vLLM, Ollama, LM Studio, OpenRouter or a gateway" },
];

const APIS: Option<Api>[] = [
  { value: "anthropic", label: "Claude" },
  { value: "openai", label: "OpenAI" },
  { value: "gemini", label: "Gemini" },
  { value: "mistral", label: "Mistral" },
];

// A connection test's limit, in seconds, as the backend's (TEST_S): the button counts it down.
const TEST_S = 60;
// The context a server is taken to serve when none is set.
const SERVER_CONTEXT = 16_384;

interface Form {
  way: Way | null;
  api: Api | null;
  model: string;
  baseUrl: string;
  context: string; // as typed; empty: none
}

const EMPTY: Form = { way: null, api: null, model: "", baseUrl: "", context: "" };

function formOf(settings: AgentSettings): Form {
  const api = APIS.find((one) => one.value === settings.provider)?.value ?? null;
  return {
    way: settings.provider === "server" ? "server" : api ? "api" : null,
    api,
    model: settings.model,
    baseUrl: settings.base_url,
    context: settings.context_token_count === null ? "" : String(settings.context_token_count),
  };
}

function providerOf(way: Way | null, api: Api | null): string | null {
  return way === "server" ? "server" : way === "api" ? api : null;
}

function contextOf(form: Form): number | null {
  return form.context.trim() === "" ? null : Number(form.context);
}

// The settings as the backend takes them, the key apart.
function bodyOf(form: Form) {
  const atServer = form.way === "server";
  return {
    provider: providerOf(form.way, form.api),
    model: form.model.trim(),
    base_url: atServer ? form.baseUrl.trim() : "",
    context_token_count: atServer ? contextOf(form) : null,
  };
}

/** The settings popup: shown while `open`, a fresh form each time; locked while `answering`. */
export default function AgentSettingsPopup({
  open,
  answering,
  onClose,
  onSaved,
}: {
  open: boolean;
  answering: boolean;
  onClose: () => void;
  /** A save of the model's settings, `cleared` whether it cleared conversations (the backend's
   * answer). */
  onSaved: (cleared: boolean) => void;
}) {
  const modal = useModal(open, onClose);
  return (
    <dialog {...modal} className="modal settings-dialog" aria-labelledby="settings-title">
      {open && <SettingsForm answering={answering} onClose={onClose} onSaved={onSaved} />}
    </dialog>
  );
}

function SettingsForm({
  answering,
  onClose,
  onSaved,
}: {
  answering: boolean;
  onClose: () => void;
  /** A save of the model's settings, `cleared` whether it cleared conversations (the backend's
   * answer). */
  onSaved: (cleared: boolean) => void;
}) {
  const settings = useJson<AgentSettings>(`${API}/agent/settings`);
  const saved = settings.data;
  // The form as the user changed it; untouched, the settings set.
  const [changed, setChanged] = useState<Form | null>(null);
  const form = changed ?? (saved ? formOf(saved) : EMPTY);
  // A key typed; empty: the one set kept (for the same provider), else none.
  const [key, setKey] = useState("");
  // Why the settings were not saved, and those saved before the one refused.
  const [error, setError] = useState<string | null>(null);
  const [savedBefore, setSavedBefore] = useState<SavedPart[]>([]);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [leftS, setLeftS] = useState(TEST_S);
  const [tested, setTested] = useState<ConnectionTest | null>(null);
  const choices = useJson<AssistantChoices>(`${API}/agent/choices`);
  // What the assistant tries as saved here, over what the popup read.
  const [savedChoices, setSavedChoices] = useState<AssistantChoices | null>(null);
  const inForce = savedChoices ?? choices.data;
  // The choices' texts as the user typed them; untouched, those in force. Why they were not saved.
  const [typed, setTyped] = useState<ChoiceTexts | null>(null);
  const [reasons, setReasons] = useState<ChoiceReasons>(NO_REASONS);
  // The assistant's workers, as saved here over what the popup read; as typed; why not saved. Their
  // top the cores PAC may use, as every computing page's.
  const workers = useJson<AssistantWorkers>(`${API}/agent/workers`);
  const [savedWorkers, setSavedWorkers] = useState<AssistantWorkers | null>(null);
  const workersInForce = savedWorkers ?? workers.data;
  const [typedWorkers, setTypedWorkers] = useState<string | null>(null);
  const [workersReason, setWorkersReason] = useState<string | undefined>(undefined);
  const cores = useJson<Machine>(`${API}/machine`).data?.core_count;
  // The advanced settings folded until opened, or until a refusal of them is said.
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const advancedRef = useRef<HTMLDetailsElement>(null);

  // The test's countdown, a second at a time while it runs.
  useEffect(() => {
    if (!testing) return;
    const timer = window.setInterval(() => setLeftS((previousLeftS) => Math.max(0, previousLeftS - 1)), 1_000);
    return () => window.clearInterval(timer);
  }, [testing]);

  const provider = providerOf(form.way, form.api);
  const atServer = form.way === "server";
  const sameProvider = saved !== null && provider !== null && provider === saved.provider;
  const keyKept = sameProvider && saved.key_set;
  const context = contextOf(form);
  const contextOk = context === null || (Number.isInteger(context) && context > 0);
  // Enough to reach the model: where it is, its name, a key at a provider.
  const reachable =
    provider !== null &&
    form.model.trim() !== "" &&
    (!atServer || form.baseUrl.trim() !== "") &&
    (atServer || key.trim() !== "" || keyKept) &&
    contextOk;

  // The settings as the backend takes them: the key typed, else the one set (null) for the same
  // provider, never another provider's ("").
  function body() {
    return { ...bodyOf(form), api_key: key.trim() !== "" ? key.trim() : sameProvider ? null : "" };
  }
  // The settings in force, unchanged: nothing to save. Saved changes clear the conversations, so
  // never while an answer runs; changed choices keep them.
  const unchanged =
    saved !== null && key.trim() === "" && JSON.stringify(bodyOf(form)) === JSON.stringify(bodyOf(formOf(saved)));
  const modelChanged = saved !== null && !unchanged;
  const texts = inForce ? textsOf(inForce.values) : null;
  const pacos = inForce ? textsOf(inForce.defaults) : null;
  const shown = typed ?? texts;
  const workersText = workersInForce ? String(workersInForce.worker_count) : null;
  const pacosWorkers = workersInForce ? String(workersInForce.default_worker_count) : null;
  const shownWorkers = typedWorkers ?? workersText;
  const shownCount = shownWorkers === null ? null : workerCountOf(shownWorkers, cores);
  // The values shown not PACo's, said on the fold as they are typed; none: nothing to give back
  // (one not read, nothing).
  const ownCount =
    (shown !== null && pacos !== null ? CHOICE_FIELDS.filter(({ key }) => shown[key] !== pacos[key]).length : 0) +
    (shownWorkers !== pacosWorkers ? 1 : 0);
  const atPacos = ownCount === 0;
  const choicesChanged = typed !== null && texts !== null && CHOICE_FIELDS.some(({ key }) => typed[key] !== texts[key]);
  const workersChanged = typedWorkers !== null && typedWorkers !== workersText;
  const current = unchanged && reachable && !choicesChanged && !workersChanged;
  const canSave = (modelChanged || choicesChanged || workersChanged) && (!modelChanged || reachable) && !answering && !saving;

  function change(patch: Partial<Form>) {
    setChanged({ ...form, ...patch });
    setTested(null);
    setError(null);
    setReasons(NO_REASONS);
  }

  function edit(given: Partial<ChoiceTexts>) {
    if (shown === null) return;
    setTyped({ ...shown, ...given });
    unrefused();
  }

  function editWorkers(text: string) {
    setTypedWorkers(text);
    unrefused();
  }

  // An advanced setting edited: the refusals said of them gone.
  function unrefused() {
    setError(null);
    setSavedBefore([]);
    setReasons(NO_REASONS);
    setWorkersReason(undefined);
  }

  // Another model's place: its own settings again if it is the one saved, else none.
  function choose(way: Way, api: Api | null) {
    const own = saved !== null && providerOf(way, api) === saved.provider ? formOf(saved) : null;
    change({ way, api, model: own?.model ?? "", baseUrl: own?.baseUrl ?? "", context: own?.context ?? "" });
    setKey("");
  }

  // PAC's file of what the sets try written anew, every value PACo's: one PACo cannot read too.
  async function resetChoices() {
    try {
      setSavedChoices(await fetchJson<AssistantChoices>(`${API}/agent/choices`, { method: "DELETE" }));
      setTyped(null);
      unrefused();
    } catch (err) {
      setError(messageOf(err));
    }
  }

  async function test() {
    setTested(null);
    setLeftS(TEST_S);
    setTesting(true);
    try {
      setTested(await fetchJson<ConnectionTest>(`${API}/agent/settings/test`, sent(body())));
    } catch (err) {
      setTested({ ok: false, duration_s: null, error: messageOf(err) });
    } finally {
      setTesting(false);
    }
  }

  /** Why the advanced settings were not saved, at their fields (the choices', the workers'), the
   * fold opened: drawn at once (flushSync), so that the first is brought into view, its field ready
   * to be typed. */
  function refuse(given: ChoiceReasons, workerReason?: string) {
    flushSync(() => {
      setReasons(given);
      setWorkersReason(workerReason);
      setAdvancedOpen(true);
      setSaving(false);
    });
    bringFirstWrong(advancedRef.current);
  }

  // Each field's text read first, nothing sent where one cannot be; then the choices, PACo's model
  // taking them; the workers; then the model. One refused after others were saved says which were.
  async function save() {
    if (!canSave) return;
    setSaving(true);
    unrefused();
    const choicesRead = typed !== null && choicesChanged ? choicesOf(typed) : null;
    const workersRead = typedWorkers !== null && workersChanged ? workerCountOf(typedWorkers, cores) : null;
    const workersUnread = workersRead !== null && "reason" in workersRead ? workersRead.reason : undefined;
    if (choicesRead?.unreadable || workersUnread !== undefined) {
      refuse({ byKey: choicesRead?.unreadable ?? {}, whole: [] }, workersUnread);
      return;
    }
    const saved: SavedPart[] = [];
    if (choicesRead?.choices) {
      try {
        setSavedChoices(await fetchJson<AssistantChoices>(`${API}/agent/choices`, sent(choicesRead.choices, "PUT")));
        setTyped(null);
        saved.push("choices");
      } catch (err) {
        refuse(reasonsOf(err));
        return;
      }
    }
    if (workersRead !== null && "count" in workersRead) {
      try {
        setSavedWorkers(await fetchJson<AssistantWorkers>(`${API}/agent/workers`, sent({ worker_count: workersRead.count }, "PUT")));
        setTypedWorkers(null);
        saved.push("workers");
      } catch (err) {
        setSavedBefore(saved);
        refuse(NO_REASONS, workerReasonOf(err));
        return;
      }
    }
    if (modelChanged) {
      let answer: SavedSettings;
      try {
        answer = await fetchJson<SavedSettings>(`${API}/agent/settings`, sent(body(), "PUT"));
      } catch (err) {
        setSavedBefore(saved);
        setError(messageOf(err));
        setSaving(false);
        return;
      }
      onSaved(answer.cleared);
    }
    onClose();
  }

  return (
    <form
      className="settings-form"
      onSubmit={(e) => {
        e.preventDefault();
        void save();
      }}
    >
      <header className="modal-head">
        <div>
          <h2 id="settings-title">Agent settings</h2>
          <p>The AI agent's model, and its advanced settings.</p>
        </div>
        <button type="button" className="ghost modal-close" aria-label="Close" onClick={onClose}>
          <CrossIcon size={16} />
        </button>
      </header>

      <div className="modal-body settings-body">
        {/* Why the fields are greyed, before them. */}
        {answering && (
          <Callout tone="warn" title="An answer is running">
            Let it finish or stop it to change settings. Saving a model clears the conversations.
          </Callout>
        )}
        {settings.loading && <Loading what="Reading the settings…" height={160} />}
        {settings.error && <Failed title="The settings could not be read">{settings.error}</Failed>}
        <fieldset className="settings-sections" disabled={answering}>
          {saved !== null && (
            <section>
              <h3>Model</h3>
              <Choices
                name="way"
                label="Where the model is"
                options={WAYS}
                value={form.way}
                onChange={(way) => choose(way, way === "api" && saved !== null ? formOf(saved).api : null)}
              />
              {form.way === "api" && (
                <Choices name="api" label="Provider" options={APIS} value={form.api} onChange={(api) => choose("api", api)} compact />
              )}
              {provider !== null && (
                <div className="settings-fields">
                  {atServer && (
                    <Field label="Address">
                      <input
                        type="url"
                        value={form.baseUrl}
                        placeholder="e.g. http://gpu-host:8001/v1"
                        spellCheck={false}
                        autoComplete="off"
                        onChange={(e) => change({ baseUrl: e.target.value })}
                      />
                    </Field>
                  )}
                  <Field label="Model">
                    <input
                      type="text"
                      value={form.model}
                      placeholder="The model's name"
                      spellCheck={false}
                      autoComplete="off"
                      onChange={(e) => change({ model: e.target.value })}
                    />
                  </Field>
                  <Field
                    label={
                      <>
                        <LockIcon size={13} /> API key{atServer ? " (optional)" : ""}
                      </>
                    }
                    hint="Kept on this machine, never shown again"
                  >
                    <input
                      type="password"
                      value={key}
                      placeholder={keyKept ? "••••••••••••••••" : atServer ? "If the server asks for one" : "Your key"}
                      autoComplete="new-password"
                      spellCheck={false}
                      onChange={(e) => {
                        setKey(e.target.value);
                        setTested(null);
                      }}
                    />
                  </Field>
                  {atServer && (
                    <Field label="Context (optional)" hint={`Empty: ${thousands(String(SERVER_CONTEXT))}`}>
                      <input
                        type="number"
                        min={1}
                        value={form.context}
                        aria-invalid={!contextOk}
                        className={contextOk ? "" : "invalid"}
                        onChange={(e) => change({ context: e.target.value })}
                      />
                      <span className="field-unit">tokens</span>
                    </Field>
                  )}
                </div>
              )}
            </section>
          )}
          {choices.error && savedChoices === null && (
            <Failed
              title="The choices could not be read"
              action={
                <button
                  type="button"
                  className="secondary"
                  data-tip="The file written anew, PACo's values in it"
                  onClick={() => void resetChoices()}
                >
                  Use PACo's values
                </button>
              }
            >
              {choices.error}
            </Failed>
          )}
          {workers.error && <Failed title="The workers could not be read">{workers.error}</Failed>}
          <details
            ref={advancedRef}
            className="fold"
            open={advancedOpen}
            onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}
          >
            <summary>
              Advanced settings{" "}
              {ownCount > 0 && <span className="settings-advanced-own">{ownCount} changed</span>}
            </summary>
            <div className="settings-advanced">
              <div className="settings-advanced-head">
                <p>For every profile, from what PACo runs next. A profile whose chat asked its own windows per set keeps them.</p>
                <button
                  type="button"
                  className="secondary"
                  disabled={atPacos}
                  onClick={() => {
                    if (pacos !== null) edit(pacos);
                    if (pacosWorkers !== null) editWorkers(pacosWorkers);
                  }}
                >
                  Defaults
                </button>
              </div>
              {(choices.loading || workers.loading) && <Loading what="Reading the advanced settings…" height={120} />}
              <div className="settings-fields">
                {shownWorkers !== null && pacosWorkers !== null && workersInForce && (
                  <SettingInput
                    id="assistant-workers"
                    label="Workers"
                    hint={cores === undefined ? "Windows computed at once" : `Windows computed at once, 1 to ${cores}`}
                    text={shownWorkers}
                    pacos={pacosWorkers}
                    reason={workersReason}
                    warning={
                      shownCount !== null && "count" in shownCount
                        ? memoryWarning(shownCount.count, workersInForce.memory_worker_count)
                        : undefined
                    }
                    onEdit={editWorkers}
                  />
                )}
                {shown !== null &&
                  pacos !== null &&
                  CHOICE_FIELDS.map((field) => (
                    <SettingInput
                      key={field.key}
                      id={`choice-${field.key}`}
                      label={field.label}
                      hint={field.hint}
                      text={shown[field.key]}
                      pacos={pacos[field.key]}
                      reason={reasons.byKey[field.key]}
                      onEdit={(text) => edit({ [field.key]: text })}
                    />
                  ))}
              </div>
              <Refusals reasons={reasons.whole} />
            </div>
          </details>
        </fieldset>
        {modelChanged && !answering && (
          <Callout tone="warn" title="Saving clears the conversations">
            A profile goes on where it stopped when you ask again.
          </Callout>
        )}
        {modelChanged && !reachable && (choicesChanged || workersChanged) && !answering && (
          <Callout>Finish the model's settings, or put them back, to save.</Callout>
        )}
        {error ? (
          <Failed title={savedBefore.length > 0 ? "The model was not saved" : "The settings were not saved"}>
            {error}
            {savedBefore.length > 0 && ` ${savedSaid(savedBefore)}`}
          </Failed>
        ) : (
          savedBefore.length > 0 && <Callout>{savedSaid(savedBefore)}</Callout>
        )}
      </div>

      <footer className="modal-foot">
        <div className="settings-test">
          <button type="button" className="secondary" onClick={() => void test()} disabled={testing || !reachable}>
            {testing ? `Testing… ${leftS} s` : "Test the connection"}
          </button>
          {tested && (
            <span className={tested.ok ? "settings-tested ok" : "settings-tested bad"} role="status">
              {tested.ok ? `Connected: the model answered in ${tested.duration_s ?? "?"} s.` : tested.error}
            </span>
          )}
        </div>
        <div className="settings-actions">
          <button type="button" className="secondary" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" disabled={!canSave}>
            {saving ? "Saving…" : current ? "Current settings" : "Save"}
          </button>
        </div>
      </footer>
    </form>
  );
}

/** Options as cards, one chosen at most: none until the user picks one. */
function Choices<T extends string>({
  name,
  label,
  options,
  value,
  onChange,
  compact = false,
}: {
  name: string;
  label: string;
  options: Option<T>[];
  value: T | null;
  onChange: (value: T) => void;
  compact?: boolean;
}) {
  return (
    <div className={compact ? "settings-choices compact" : "settings-choices"} role="radiogroup" aria-label={label}>
      {options.map((option) => (
        <label key={option.value} className="settings-choice">
          <input
            type="radio"
            name={name}
            value={option.value}
            checked={value === option.value}
            onChange={() => onChange(option.value)}
          />
          <strong>{option.label}</strong>
          {option.note && <span>{option.note}</span>}
        </label>
      ))}
    </div>
  );
}

/** An advanced setting's field (`id`): its text, at the right end of its name a caution the value
 * calls for (the kit's WarningSign) and an arrow back to PACo's value (out of its label: a button
 * in a label would be labelled by it), and why the text was refused under it. */
function SettingInput({
  id,
  label,
  hint,
  text,
  pacos,
  reason,
  warning,
  onEdit,
}: {
  id: string;
  label: string;
  hint: string;
  text: string;
  pacos: string;
  reason: string | undefined;
  warning?: string;
  onEdit: (text: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <WarningSign warning={warning} />
      {text !== pacos && (
        <button
          type="button"
          className="ghost field-sign"
          aria-label={`${label}: back to PACo's value`}
          data-tip="Back to PACo's value"
          onClick={() => {
            onEdit(pacos);
            input.current?.focus();
          }}
        >
          <UndoIcon size={14} />
        </button>
      )}
      <span className="field-control">
        <input
          ref={input}
          id={id}
          type="text"
          value={text}
          spellCheck={false}
          autoComplete="off"
          aria-describedby={`${id}-hint`}
          aria-invalid={reason !== undefined}
          className={reason !== undefined ? "invalid" : ""}
          onChange={(e) => onEdit(e.target.value)}
        />
      </span>
      <span className="field-hint" id={`${id}-hint`}>
        {hint}
      </span>
      {reason !== undefined && <FieldError>{reason}</FieldError>}
    </div>
  );
}

function Field({ label, hint, children }: { label: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <span className="field-control">{children}</span>
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}
