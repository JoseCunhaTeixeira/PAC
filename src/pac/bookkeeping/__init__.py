"""What PAC keeps of a run beside the files sigpipe writes: who changed what in a window, who
picked a curve, and the run's lock between programs (sigpipe is code, with no UI, and records none
of it).

- history.py: a window's history, each change of its results a line of its history.jsonl
  (Change, record_change, read_changes); a stage done again forgotten (forget, redone), what was
  made of an older curve set aside (curve_changed); the profile saved again (profile_changed).
- changes.py: what PAC's pages change in a window, recorded in its history (record_pick,
  record_inversion, record_soils).
- origin.py: who picked a curve, automatically or by hand (curve_origin, hand_modes, pick_origin);
  each change by a person and each automatic pick recorded (mark_edited, mark_auto).
- locks.py: the run's lock between programs (run_lock, RunBusy): PAC's pages and jobs hold it shared
  (writing), sigpipe's profile runner (a run being computed: RunBeingComputed) and the upgrade
  script exclusively.
"""
