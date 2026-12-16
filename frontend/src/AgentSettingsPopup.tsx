import { useEffect, useRef, useState, type ReactNode } from "react";
import { flushSync } from "react-dom";
import { API, messageOf, fetchJson, sent } from "./api";
import {
  CHOICE_FIELDS,
  choicesOf,
  reasonsOf,
  textsOf,
  type ChoiceField,
  type ChoiceReasons,
  type ChoiceTexts,
} from "./components/assistantChoices";
import { bringFirstWrong } from "./kit/firstWrong";
import { Callout, Failed, FieldError, Loading, Refusals } from "./kit/kit";
import { useJson } from "./kit/useJson";
import { useModal } from "./kit/modal";
import { CrossIcon, LockIcon, UndoIcon } from "./kit/icons";
import { thousands } from "./kit/numbers";
import "./AgentSettingsPopup.css";
import type {
  SchemaAgentSettings as AgentSettings,
  SchemaAssistantChoices as AssistantChoices,
  SchemaConnectionTest as ConnectionTest,
} from "./schema";

// The agent's settings, in a popup over any page: its model (GET/PUT /agent/settings) and what the
// assistant tries (GET/PUT /agent/choices). Nothing is chosen for the user: the popup starts from
// what is set (saved here, or in .env); a model is saved once one is chosen, the choices on their
// own.

// No reason to show of the choices.
const NO_REASONS: ChoiceReasons = { byKey: {}, whole: [] };

// Where the model is: a provider's API, or the user's server.
type Way = "api" | "server";
type Api = "anthropic" | "openai" | "gemini" | "mistral";

interface Choice<T extends string> {
  value: T;
  label: string;
  note?: string;
}

const WAYS: Choice<Way>[] = [
  { value: "api", label: "A provider's API", note: "Claude, OpenAI, Gemini or Mistral, with your key" },
  { value: "server", label: "Your server", note: "vLLM, Ollama, LM Studio, OpenRouter or a gateway" },
];

const APIS: Choice<Api>[] = [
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
  onSaved: () => void;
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
  onSaved: () => void;
}) {
  const settings = useJson<AgentSettings>(`${API}/agent/settings`);
  const saved = settings.data;
  // The form as the user changed it; untouched, the settings set.
  const [changed, setChanged] = useState<Form | null>(null);
  const form = changed ?? (saved ? formOf(saved) : EMPTY);
  // A key typed; empty: the one set kept (for the same provider), else none.
  const [key, setKey] = useState("");
  // Why the settings were not saved.
  const [error, setError] = useState<string | null>(null);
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
  // The choices folded until opened, or until a refusal of them is said.
  const [triesOpen, setTriesOpen] = useState(false);
  const triesRef = useRef<HTMLDetailsElement>(null);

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
  // The values in force not PACo's, said on the fold.
  const ownCount = texts !== null && pacos !== null ? CHOICE_FIELDS.filter(({ key }) => texts[key] !== pacos[key]).length : 0;
  const choicesChanged = typed !== null && texts !== null && CHOICE_FIELDS.some(({ key }) => typed[key] !== texts[key]);
  const current = unchanged && reachable && !choicesChanged;
  const canSave = (modelChanged || choicesChanged) && (!modelChanged || reachable) && !answering && !saving;

  function change(patch: Partial<Form>) {
    setChanged({ ...form, ...patch });
    setTested(null);
    setError(null);
    setReasons(NO_REASONS);
  }

  function edit(given: Partial<ChoiceTexts>) {
    if (shown === null) return;
    setTyped({ ...shown, ...given });
    setError(null);
    setReasons(NO_REASONS);
  }

  // Another model's place: its own settings again if it is the one saved, else none.
  function choose(way: Way, api: Api | null) {
    const own = saved !== null && providerOf(way, api) === saved.provider ? formOf(saved) : null;
    change({ way, api, model: own?.model ?? "", baseUrl: own?.baseUrl ?? "", context: own?.context ?? "" });
    setKey("");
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

  // The choices first, each field's text read, then PACo's model taking them; then the model.
  /** Why the choices were not saved, at their fields, the fold opened: drawn at once (flushSync),
   * so that the first is brought into view, its field ready to be typed. */
  function refuse(given: ChoiceReasons) {
    flushSync(() => {
      setReasons(given);
      setTriesOpen(true);
      setSaving(false);
    });
    bringFirstWrong(triesRef.current);
  }

  async function save() {
    if (!canSave) return;
    setSaving(true);
    setError(null);
    setReasons(NO_REASONS);
    if (typed !== null && choicesChanged) {
      const read = choicesOf(typed);
      if (read.choices === null) {
        refuse({ byKey: read.unreadable, whole: [] });
        return;
      }
      try {
        setSavedChoices(await fetchJson<AssistantChoices>(`${API}/agent/choices`, sent(read.choices, "PUT")));
        setTyped(null);
      } catch (err) {
        refuse(reasonsOf(err));
        return;
      }
    }
    if (modelChanged) {
      try {
        await fetchJson<AgentSettings>(`${API}/agent/settings`, sent(body(), "PUT"));
      } catch (err) {
        setError(messageOf(err));
        setSaving(false);
        return;
      }
      onSaved();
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
          <p>The AI agent's model, and what it tries.</p>
        </div>
        <button type="button" className="ghost modal-close" aria-label="Close" onClick={onClose}>
          <CrossIcon size={16} />
        </button>
      </header>

      <div className="modal-body settings-body">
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
          {choices.error && <Failed title="The choices could not be read">{choices.error}</Failed>}
          <details
            ref={triesRef}
            className="fold"
            open={triesOpen}
            onToggle={(event) => setTriesOpen(event.currentTarget.open)}
          >
            <summary>
              What the assistant tries
              {ownCount > 0 && <span className="settings-tries-own">{ownCount} changed</span>}
            </summary>
            <div className="settings-tries">
              <div className="settings-tries-head">
                <p>For every line, from the next set on.</p>
                <button
                  type="button"
                  className="secondary"
                  disabled={shown === null || pacos === null || CHOICE_FIELDS.every(({ key }) => shown[key] === pacos[key])}
                  onClick={() => pacos !== null && edit(pacos)}
                >
                  Defaults
                </button>
              </div>
              {choices.loading && <Loading what="Reading what the assistant tries…" height={120} />}
              {shown !== null && pacos !== null && (
                <div className="settings-fields">
                  {CHOICE_FIELDS.map((field) => (
                    <ChoiceInput
                      key={field.key}
                      field={field}
                      text={shown[field.key]}
                      pacos={pacos[field.key]}
                      reason={reasons.byKey[field.key]}
                      onEdit={(text) => edit({ [field.key]: text })}
                    />
                  ))}
                </div>
              )}
              <Refusals reasons={reasons.whole} />
            </div>
          </details>
        </fieldset>
        {answering && (
          <Callout tone="warn" title="An answer is running">
            Let it finish or stop it to change settings. Saving a model clears the conversations.
          </Callout>
        )}
        {error && <Failed title="The settings were not saved">{error}</Failed>}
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
  options: Choice<T>[];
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

/** A choice's field: its text, an arrow beside it back to PACo's value (out of its label: a button
 * in a label would be labelled by it), and why the text was refused under it. */
function ChoiceInput({
  field,
  text,
  pacos,
  reason,
  onEdit,
}: {
  field: ChoiceField;
  text: string;
  pacos: string;
  reason: string | undefined;
  onEdit: (text: string) => void;
}) {
  const id = `choice-${field.key}`;
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {field.label}
      </label>
      {text !== pacos && (
        <button
          type="button"
          className="ghost field-sign"
          aria-label={`${field.label}: back to PACo's value`}
          data-tip="Back to PACo's value"
          onClick={() => onEdit(pacos)}
        >
          <UndoIcon size={14} />
        </button>
      )}
      <span className="field-control">
        <input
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
        {field.hint}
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
