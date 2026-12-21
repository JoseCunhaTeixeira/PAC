// The Checks tab: the Check (sigpipe's check_profile, PAC's check job) run on the cores chosen, and
// what it found: each check, those that fail first, then those that warn, then the others, with
// what to change and the shots it fails in (a click chooses the shot, its mesh shown); the
// modeling's time and how its runs share the cores. Kept after an edit, dimmed as out of date, until
// the next Check.

import { AlertIcon, CheckIcon, ClockIcon, StopIcon } from "../../kit/icons";
import { Callout, Card, Failed } from "../../kit/kit";
import { plural } from "../../kit/numbers";
import { adviceOf, sortedChecks } from "../checks";
import { checkingText, timeDetails } from "../modelingTime";
import type { CheckFailure } from "../useCheck";
import type { SchemaCheck as Check, SchemaJob as Job, SchemaProfileCheck as ProfileCheck } from "../../schema";

// The most shots a check names as buttons, the others told by their count (the section draws them
// all red).
const SHOT_BUTTON_COUNT = 12;

interface Props {
  /** What the last Check found (null: none, or not yet). */
  found: ProfileCheck | null;
  /** Whether it is the drawing's and the cores' as they stand (false: out of date). */
  current: boolean;
  /** The profile's shots, said over what a current Check found. */
  shotCount: number | undefined;
  /** The Check's job while it runs or once ended (null: none followed). */
  job: Job | null;
  /** Whether the Check is asked or its job not ended. */
  checking: boolean;
  /** Why the last Check failed (null: it did not). */
  failure: CheckFailure | null;
  /** Whether the Check cannot run now (a modeling running, values to fix, a profile not placed). */
  disabled: boolean;
  /** Whether SPECFEM2D is found: the modeling timed. */
  timed: boolean;
  /** Whether a run can be split over cores (Open MPI found). */
  mpi: boolean;
  onCheck(): void;
  onStop(): void;
  /** Shot `shot` (from 0) chosen, its mesh shown. */
  onShot(shot: number): void;
}

export function ChecksPanel({ found, current, shotCount, job, checking, failure, disabled, timed, mpi, onCheck, onStop, onShot }: Props) {
  const stopping = !!job?.stopping;
  return (
    <div className="inspector">
      <Card className="checks-card">
        <div className="checks-head">
          <button
            type="button"
            className="secondary"
            onClick={onCheck}
            disabled={checking || disabled}
          >
            {checking ? (
              <>
                <span className="spinner" /> {checkingText(job)}
              </>
            ) : (
              <>
                <ClockIcon size={15} /> Check
              </>
            )}
          </button>
          {checking && job && (
            <button type="button" className="secondary" onClick={onStop} disabled={stopping}>
              {stopping ? (
                <>
                  <span className="spinner" /> Stopping…
                </>
              ) : (
                <>
                  <StopIcon size={14} /> Stop
                </>
              )}
            </button>
          )}
          {found && current && shotCount !== undefined && <span className="checks-count">{plural(shotCount, "shot")} checked</span>}
        </div>
        {!found && !checking && !failure && (
          <p className="note">Checks each shot's mesh and estimates how long modeling takes on the cores below.</p>
        )}
        {!timed && <p className="note">The time is not measured without SPECFEM2D.</p>}
        {failure && <Failed title={failure.title}>{failure.reason}</Failed>}
        {found && !current && (
          <Callout tone="warn">These results are out of date: the drawing or the cores changed. Check again.</Callout>
        )}
        {found && (
          <div className={current ? "checks-found" : "checks-found out-of-date"}>
            <ul className="checks">
              {sortedChecks(found.checks).map((check) => (
                <CheckRow
                  key={check.name}
                  check={check}
                  details={check.name === "Time to model" && found.modeling_time ? timeDetails(found.modeling_time, mpi) : null}
                  onShot={onShot}
                />
              ))}
            </ul>
          </div>
        )}
      </Card>
    </div>
  );
}

function CheckRow({ check, details, onShot }: { check: Check; details: string | null; onShot(shot: number): void }) {
  const advice = adviceOf(check);
  const shown = check.shot_indices.slice(0, SHOT_BUTTON_COUNT);
  const more = check.shot_indices.length - shown.length;
  return (
    <li className={check.verdict}>
      <span className="check-mark" aria-hidden="true">
        {check.verdict === "holds" ? <CheckIcon size={15} /> : <AlertIcon size={15} />}
      </span>
      <div>
        <strong>{check.name}</strong>
        <span>{advice ? `${check.found} ${advice}` : check.found}</span>
        {details && <span className="check-details">{details}</span>}
        {shown.length > 0 && (
          <span className="check-shots">
            {shown.map((shot) => (
              <button key={shot} type="button" className="chip" onClick={() => onShot(shot)} data-tip="Choose it and show its mesh">
                Shot {shot + 1}
              </button>
            ))}
            {more > 0 && <span>and {more} more</span>}
          </span>
        )}
      </div>
    </li>
  );
}
