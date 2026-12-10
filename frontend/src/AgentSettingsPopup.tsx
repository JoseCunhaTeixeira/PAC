import { useEffect, useRef, useState, type ReactNode } from "react";
import { API, messageOf, fetchJson, sent } from "./api";
import { Callout, Failed, Loading } from "./components/kit";
import { useJson } from "./components/viz/useJson";
import { CrossIcon, LockIcon } from "./components/icons";
import { thousands } from "./components/numbers";
import "./AgentSettingsPopup.css";
import type { SchemaAgentSettings as AgentSettings, SchemaConnectionTest as ConnectionTest } from "./schema";

// The assistant's settings, in a popup over any page (GET/PUT /agent/settings): its model. Nothing
// is chosen for the user: the popup starts from what is set (saved here, or in .env), and saves
// once a model is chosen.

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
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog ref={ref} className="settings-dialog" aria-labelledby="settings-title" onClose={onClose}>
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
  // never while an answer runs.
  const unchanged =
    saved !== null && key.trim() === "" && JSON.stringify(bodyOf(form)) === JSON.stringify(bodyOf(formOf(saved)));
  const current = unchanged && reachable;
  const canSave = reachable && !unchanged && !answering && !saving;

  function change(patch: Partial<Form>) {
    setChanged({ ...form, ...patch });
    setTested(null);
    setError(null);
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

  async function save() {
    if (!canSave) return;
    setSaving(true);
    setError(null);
    try {
      await fetchJson<AgentSettings>(`${API}/agent/settings`, sent(body(), "PUT"));
    } catch (err) {
      setError(messageOf(err));
      setSaving(false);
      return;
    }
    onSaved();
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
      <header className="settings-head">
        <div>
          <h2 id="settings-title">Agent settings</h2>
          <p>The AI agent's model.</p>
        </div>
        <button type="button" className="ghost settings-close" aria-label="Close" onClick={onClose}>
          <CrossIcon size={16} />
        </button>
      </header>

      <div className="settings-body">
        {settings.loading && <Loading what="Reading the settings…" height={160} />}
        {settings.error && <Failed title="The settings could not be read">{settings.error}</Failed>}
        {saved !== null && (
          <fieldset className="settings-sections" disabled={answering}>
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
          </fieldset>
        )}
        {answering && (
          <Callout tone="warn" title="An answer is running">
            Let it finish, or stop it, to change the settings. Saving new settings clears the conversations.
          </Callout>
        )}
        {error && <Failed title="The settings were not saved">{error}</Failed>}
      </div>

      <footer className="settings-foot">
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

function Field({ label, hint, children }: { label: ReactNode; hint?: ReactNode; children: ReactNode }) {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      <span className="field-control">{children}</span>
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}
