import { type FormEvent, useId, useState } from "react";
import { useNavigate } from "react-router-dom";
import { API, fetchJson, refusalsOf, sent } from "../../api";
import { CrossIcon } from "../../kit/icons";
import { Callout, Failed, NumberChecks, NumberField, type SegmentOption, SegmentedField, TextField } from "../../kit/kit";
import { ModalLayer, useModal } from "../../kit/modal";
import type { SchemaDrawingAndLine as DrawingAndLine, SchemaSectionStart as SectionStart } from "../../schema";
import { holdSaid, holdTone, type RunState } from "../runHold";

type SectionKind = "raw" | "smoothed";

const SECTION_KINDS: SegmentOption<SectionKind>[] = [
  { value: "raw", label: "Raw", title: "A column per window" },
  { value: "smoothed", label: "Smoothed", title: "Smoothed along the line" },
];

/** Run `folder`'s inverted section begun as a Modeling drawing, in a popup over the page while
 * `open`: its name, the section raw or smoothed (`smoothing`, the card's, as it opens) and the one
 * density of its cells, none until typed (an inversion does not tell it); Create waits while a
 * job holds the run (`held`). Made, the Drawing page opens it; refused, why under it. */
export function ModelSectionPopup({
  folder,
  smoothing,
  held,
  open,
  onClose,
}: {
  folder: string;
  smoothing: boolean;
  held: RunState | null;
  open: boolean;
  onClose: () => void;
}) {
  const modal = useModal(open, onClose);
  const titleId = useId();
  return (
    <dialog {...modal} className="modal model-section" aria-labelledby={titleId}>
      {/* Made afresh at each opening: the card's smoothing then, nothing typed. */}
      {open && (
        <ModalLayer value={modal.ref}>
          <SectionForm folder={folder} smoothing={smoothing} held={held} titleId={titleId} onClose={onClose} />
        </ModalLayer>
      )}
    </dialog>
  );
}

function SectionForm({
  folder,
  smoothing,
  held,
  titleId,
  onClose,
}: {
  folder: string;
  smoothing: boolean;
  held: RunState | null;
  titleId: string;
  onClose: () => void;
}) {
  const navigate = useNavigate();
  const [name, setName] = useState("");
  const [kind, setKind] = useState<SectionKind>(smoothing ? "smoothed" : "raw");
  const [densityKgPerM3, setDensityKgPerM3] = useState(Number.NaN);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const named = name.trim();
  const ready = named !== "" && densityKgPerM3 > 0 && !busy && held === null;
  const create = (event: FormEvent) => {
    event.preventDefault();
    if (!ready) return;
    setBusy(true);
    setError(null);
    const section: SectionStart = { folder, lateral_smoothing: kind === "smoothed", density_kg_per_m3: densityKgPerM3 };
    // Modeling's new drawing (its Drawing page begins one so), over the section.
    fetchJson<DrawingAndLine>(`${API}/modeling/drawings`, sent({ name: named, start: null, section })).then(
      () => navigate(`/modeling/drawing?drawing=${encodeURIComponent(named)}`),
      (failure) => {
        // Each reason bare: the form's one typed field, the name, says which it is.
        setError(refusalsOf(failure).map(({ reason }) => reason).join(" "));
        setBusy(false);
      },
    );
  };
  return (
    <>
      <header className="modal-head">
        <div>
          <h2 id={titleId}>Model this section</h2>
          <p>A Modeling drawing over it, with the profile's receivers and shots</p>
        </div>
        <button type="button" className="ghost modal-close" aria-label="Close" onClick={onClose}>
          <CrossIcon size={16} />
        </button>
      </header>
      {/* Its own field's check: the page's run bar does not wait on it. */}
      <NumberChecks>
        <form className="modal-body stack" onSubmit={create}>
          {held !== null && <Callout tone={holdTone(held)}>{holdSaid(held)}</Callout>}
          <TextField label="Name" value={name} onChange={setName} title="Folder name, no slash or leading dot" />
          <SegmentedField label="Section" value={kind} options={SECTION_KINDS} onChange={setKind} title="The section's Vs, Vp with it" />
          <NumberField
            label="Density"
            unit="kg/m³"
            value={densityKgPerM3}
            onChange={setDensityKgPerM3}
            gt={0}
            step={100}
            title={"One density in every cell\nThe inversion does not tell it"}
          />
          {/* Some seconds on a long line: the drawing's first shot is meshed. */}
          <button type="submit" disabled={!ready}>
            {busy ? "Creating the drawing…" : "Create the drawing"}
          </button>
          {error && <Failed title="The drawing was not made">{error}</Failed>}
        </form>
      </NumberChecks>
    </>
  );
}
