"""``python -m core artifacts <mode>``: read, annotate and tidy the artifact store.

The command-line twin of the window's Records. ONE subcommand with a positional mode, as the ``sets``
family has, where each mode is a parser of its own, so a flag that means nothing to a mode is an
argparse error rather than a setting that is silently ignored.

WHY THIS MODULE IS NOT ``artifacts.py``. ``core/tool/__init__.py`` does ``from . import ...``, so a
sibling of that name would sit one mistaken relative import away from shadowing the
``core.artifacts`` package this module is a front end for.

NO CONFIGURATION FLAGS. ``add_config_flags`` is deliberately NOT called: a listing must not be able
to fail on a bounds file it does not need, and ``python -m core artifacts --help`` must stay
torch-free. The consequence is stated in EPILOG: this family cannot say "this posterior does not
match your bounds file" -- that is what LOADING it does.

NO ``--store-root``, EITHER. The root is ``config.artifacts_root()`` (PRISM_ARTIFACTS) and ``main``
has already opened the store by the time a handler runs, so this family has no second root to point
at: it creates no root of its own (``main``'s ``mkdir`` of the environment's root is every
subcommand's), spends nothing a Ctrl-C could abandon, and reads the one root the environment names.

The flag is no longer a proxy for anything else, either. It used to be: ``main`` keyed three of
smoke's behaviours on ``hasattr(args, "store_root")`` -- the throwaway ``mkdtemp`` root, the removal
of an auto-created root left empty by a failure, and the Ctrl-C advice -- so declaring the name here
would have changed all three for a root this family does not want. The two that remain are keyed on
``temp_store_root``, a property only ``sets smoke``'s parser sets (``set_defaults(temp_store_root=True)``),
never on the flag's presence, and every mode here prints its own ``interrupt_note``
(``ARTIFACTS_INTERRUPT_NOTE``), as every command does. The absence here is now what it says on the face
of it -- this family wants one root, the environment's.

(No line numbers into ``core/tool/__init__.py`` on purpose: the four this paragraph used to carry
went stale as that file changed.)

OUTPUT IS ``print``. The tool's framing prints are deliberately outside the no-print pin -- "The
tool's framing prints (core/tool) stay prints and are deliberately outside this set"
(test_no_print_call_remains_in_the_converted_modules) -- and a browse command's output IS framing:
it is the result a script reads, not the pipeline's own voice, and it must never reach an
artifact's log.txt.

HEAVY IMPORTS INSIDE THE HANDLERS, as in every parser module of this package, so building the parser
costs no torch import.

AND NOTHING FROM ``core/gui``, EVER -- not even the browser's ``columns_for``, however tempting it is
to read the column titles from the one place that owns them: importing it would pull PySide6 into
``python -m core --help``. This module therefore keeps its own ``COLUMNS``, and a test in
tests/test_tool.py imports BOTH front ends and pins the two column sets against each other.
"""
import argparse
import sys
import textwrap
from pathlib import Path

from core.refusals import NOTE_MAX_CHARS, Refusal

# The eight kinds in KIND_DIRS order, restated as a literal: reading core.artifacts.store.KIND_DIRS
# at parser-build time would import torch (core/artifacts/__init__.py imports .store, which imports
# core.config). tests/test_tool.py pins the two in sync, both order and membership.
KINDS = ("prior", "simulation", "posterior", "observation", "calibration", "inference", "diagnostic", "fit")

# The columns each kind shows: the browser's own tuples (core/gui/widgets/artifact_table.columns_for),
# LOWER-CASED. A SECOND literal on purpose -- that module is a Qt module, and importing it here
# would pull PySide6 into `python -m core --help`.
# So this module imports NOTHING from core/gui, and the two column sets are kept in step by a test
# that imports both and lower-cases the GUI's (tests/test_tool.py).
COLUMNS = {
    "prior": ("name", "created", "note"),
    "simulation": ("name", "created", "progress", "finished", "note"),
    "posterior": ("name", "created", "mode", "design", "amortized", "note"),
    "observation": ("name", "created", "mode", "design", "note"),
    "calibration": ("name", "created", "check", "design", "result", "note"),
    "inference": ("name", "created", "note"),
    "diagnostic": ("name", "created", "check", "design", "result", "note"),
    "fit": ("name", "created", "for", "passes", "state", "note"),
}

# The tail of log.txt ``show`` prints. A DISPLAY cap, not a knob: it bounds what one screenful of
# records can cost. The browser's detail pane has its own cap (artifact_screen.LOG_MAX_BYTES),
# chosen independently and today at the same 1 MiB; nothing pins the two equal, because each front
# end bounds its own surface -- a terminal and a text box are not the same screenful.
LOG_TAIL_BYTES = 1 << 20

# The one dependent that names nothing. A SECOND literal on purpose, the same shape as COLUMNS
# above: core/gui/screens/artifact_screen.py's own _FINGERPRINT_DEPENDENT, restated here because this
# module imports NOTHING from core/gui. A cache's directory is keyed on the prior's GMM, so
# ArtifactStore.dependents reports it whether or not the manifest records the parent link, and a
# bare id gives an operator no way to tell that one from a child that named it.
_FINGERPRINT_DEPENDENT = ("a training cache was generated against this prior and its rows are "
                          "meaningless without it")

# What a Ctrl-C in any mode of this family prints after "interrupted: ", in place of the training cache's
# advice ``main`` gives a subcommand that sets none: a mode keeps no batches, so nothing resumes it, and a
# listing shows what an interrupted ``rm``, ``note`` or ``sweep`` had done by then.
ARTIFACTS_INTERRUPT_NOTE = ("an artifacts command keeps no batches and nothing resumes it; "
                            "`python -m core artifacts list` shows the store as the command left it.")

# The kinds line is built from KINDS, so it lists them in that order however the tuple changes, and
# it is wrapped to the 79 columns every epilog keeps to.
EPILOG = """\
Reads the artifacts root PRISM_ARTIFACTS names. There is no --store-root and
there are no configuration flags: a listing must not be able to fail on a
bounds file it does not need, and --help here costs no torch import. So this
family cannot tell you whether a posterior matches your bounds file; loading
it does (python -m core sets infer --posterior ...).

""" + textwrap.fill("<kind> is one of " + ", ".join(KINDS) + "; list and sweep with no kind cover "
                    "all eight.", 79) + """
<ref> is an artifact's name or its id. An empty listing exits 0: a script must
be able to tell "nothing on disk" from "you asked for something wrong".
"""


def _flat(text) -> str:
    """One line, whitespace collapsed: a cell in an aligned table cannot carry a newline or a tab."""
    return " ".join(str(text or "").split())


def _design(s) -> str:
    """The design a record was made at, as the store's row reads it from its record: a posterior's or an observation's
    experiment on sets of recordings (a narrowed posterior's with the observation it was narrowed around, an
    observation's with its recordings' count), a check's design; a record of today's design its width; "?" for none."""
    if s.design:
        return _flat(s.design)
    return "?" if s.width is None else str(s.width)


def _mode(s) -> str:
    """A record's kind of observation; for a posterior on sets of recordings, whether it was narrowed or averages
    trainings, as the window's table says it: "sets", "sets, average of 3", "sets, narrowed"."""
    if s.mode != "sets" or s.kind != "posterior":
        return _flat(s.mode)
    if s.amortized is False:
        return "sets, narrowed"
    return f"sets, average of {s.members}" if isinstance(s.members, int) and s.members > 1 else "sets"


def _progress(s) -> str:
    """"3/4 batches" while a cache runs, "4/4 batches, 96 rows" once it has finished -- from
    ``Summary`` ALONE: a row needs no second manifest read. The total is ``batches_planned``, off the
    body's ``identity["n_runs"]``, so the cell is a FRACTION. The row count is written only by
    ``mark_complete`` -- ``save`` passes none -- so a cache mid-run has no rows-so-far to show and the
    cell stops at the batches. The separate ``finished`` column still answers whether the batches are
    all there: a manifest marked complete is what makes 4/4 mean finished.
    A comma and plain ASCII, not the browser's middle dot: a script may read this line."""
    done = "?" if s.batches_done is None else str(s.batches_done)
    planned = "?" if s.batches_planned is None else str(s.batches_planned)
    text = f"{done}/{planned} batches"
    if s.rows:
        text += f", {sum(int(r) for r in s.rows)} rows"
    return text


def _cells(kind: str, s) -> tuple:
    """One complete row's cells, in ``COLUMNS[kind]`` order. ``label`` is the name, or
    ``(unnamed <id>)`` -- as the pickers show it. A simulation cache and a kept training are written
    unnamed and read so until they are given a name through the store's rename, which
    write_simulation_manifest and write_fit_manifest then keep."""
    head = (_flat(s.label), _flat(s.created))
    if kind == "simulation":
        return head + (_progress(s), "yes" if s.finished else "no", _flat(s.note))
    if kind == "posterior":
        # The pickers' words for the same fact, "amortized" or "narrowed (TSNPE)" ("narrowed" for one
        # on sets of recordings), so the tool and the window never word amortization two ways; "?"
        # when the manifest records neither.
        narrowed = "narrowed" if s.mode == "sets" else "narrowed (TSNPE)"
        amortized = "amortized" if s.amortized else (narrowed if s.amortized is False else "?")
        return head + (_mode(s), _design(s), amortized, _flat(s.note))
    if kind == "observation":
        return head + (_mode(s), _design(s), _flat(s.note))
    if kind in ("calibration", "diagnostic"):
        # Which check a record is, the design it was read at and its result, from its results; a
        # diagnostic of today's design by its ``variant``, never ``mode``: the mode column would
        # otherwise report a conditioning geometry that does not exist. "-" for each it does not say.
        check = s.check or (s.variant if kind == "diagnostic" else None)
        return head + (_flat(check) or "-", _flat(s.design) or "-", _flat(s.result) or "-", _flat(s.note))
    if kind == "fit":
        # the posterior it is to write, the passes it holds and its state's word; "-" for each the
        # record does not say, as a diagnostic's missing variant reads
        return head + (_flat(s.fit_for) or "-", "-" if s.fit_passes is None else str(s.fit_passes),
                       _flat(s.fit_state) or "-", _flat(s.note))
    return head + (_flat(s.note),)


def _print_kind(kind: str, rows) -> None:
    """One kind's heading, its aligned table, and its unusable directories last."""
    print(f"\n== {kind} ==")
    good = [s for s in rows if s.complete]
    broken = [s for s in rows if not s.complete]
    if not good:
        print("  nothing here yet" if not broken else "  no artifact with a usable manifest here")
    else:
        columns = COLUMNS[kind]
        cells = [_cells(kind, s) for s in good]
        widths = [max([len(columns[i])] + [len(c[i]) for c in cells]) for i in range(len(columns))]
        for row in (columns, *cells):
            print("  " + "  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
    for s in broken:
        # LAST, with the reason in place of the kind's own columns, and identified by the directory
        # name -- the handle ``sweep`` takes. ``list`` already sorts them last; this split is
        # what keeps the table above aligned on real rows only.
        print(f"  incomplete  {_flat(s.dir_name)}  -- {_flat(s.reason)}")


def _list(args, store) -> int:
    """``list [<kind>]``. An empty listing is EXIT 0 with a line saying so; an unknown kind is
    the store's own refusal, through the ladder's ``refused:`` rung at exit 1. With no kind, all eight
    are walked and a kind with nothing in it is NAMED in a trailing line rather than silently
    skipped, so "I did not look" and "there is nothing" stay distinguishable."""
    kinds = [args.kind] if args.kind else list(KINDS)
    empty = []
    for kind in kinds:
        rows = store.list(kind)                  # an unknown kind: StoreError -> the ladder's exit 1
        if not rows and not args.kind:
            empty.append(kind)
            continue
        _print_kind(kind, rows)
    if empty:
        print(f"\nnothing in: {', '.join(empty)}")
        if len(empty) == len(kinds):
            print(f"the store under {store.root} holds no artifacts yet.")
    return 0


def _show(args, store) -> int:
    """``show <kind> <ref>``: a record an earlier PRISM made said so first, in the one sentence every refusal of
    it gives (``ArtifactStore.made_earlier``), as the browser's detail pane says it; then the manifest as that pane
    renders it (the shared ``render_manifest``), then the run's records, then the same honest gaps the browser's detail
    pane states. A ref that names no complete artifact is the store's own refusal (exit 1); its
    message already quotes the ref, which is why core/tool/fields.py maps the ``artifact`` key to
    None -- the tool names the artifact positionally, so there is no option string to print."""
    from core.artifacts import render_manifest
    from core.artifacts.earlier import refused_as_earlier
    m = store.get(args.kind, args.ref)
    if store.made_earlier(m):
        print(f"{refused_as_earlier(args.kind, m.name or m.id)}\n")
    print(render_manifest(m))
    sub = store.path(args.kind, args.ref)
    if args.kind != "simulation" and sub.name != m.dir_name:
        # A rename whose directory move was refused leaves exactly this, and the browser's detail
        # pane says so too. The manifest is what resolves an artifact, so nothing is broken. Never
        # for a simulation cache: its folder is its digest whatever its name, so a rename never moves
        # it, and a cache folder placed or renamed by hand is legitimate, so the note would report a
        # half-failed rename that never happened.
        print(f"\nthe directory is named {sub.name!r} while its manifest says {m.dir_name!r}: a "
              f"rename whose directory move was refused leaves that. The manifest is what resolves "
              f"the artifact, so nothing here is broken.")
    print("\n== records ==")
    text, truncated = store.read_log(args.kind, args.ref, max_bytes=LOG_TAIL_BYTES)
    if text is None:
        # TWO honest gaps behind one answer: read_log says (None, False) for both, so the KIND is
        # what tells them apart. Both sentences are the browser's OWN CONSTANTS, word for word
        # (core/gui/screens/artifact_screen.py's _CACHE_NO_LOG and _NO_RUN_LOG) -- one operator
        # reads both front ends.
        print("  a training cache keeps no log: it is written batch by batch across resumes and "
              "shared by every posterior that names it"
              if args.kind == "simulation" else
              "  written outside a run")
        return 0
    if truncated:
        print(f"  (only the last {LOG_TAIL_BYTES} bytes are shown; the log is longer)")
    if not text:
        print("  the run wrote no records. Silence is a record too: the file is there and empty.")
    else:
        print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _leftover_hint(store, kind: str, ref: str) -> str:
    """``""`` ordinarily, or a suffix naming ``sweep`` when ``ref`` is exactly the ``dir_name`` of
    one of ``kind``'s own directories with no manifest at all, the only ones ``sweep`` removes: one
    whose manifest does not parse, or declares another kind, is kept by ``sweep``, so it gets no hint.

    ``note`` and ``rm`` resolve through ``_find``, which never returns a manifest-less entry, so a
    ref copied straight off ``list``'s own "incomplete ..." row cannot resolve there -- and the
    store's "no complete artifact" refusal says nothing about why, or what removes it. ``show``
    already tells this story (the honest-gaps sentences); this closes the same gap for the two modes
    that write.

    A read failure here is swallowed: an unrelated problem listing the kind is not this ref's
    business, and the plain refusal -- itself still correct -- is left to stand.

    It opens with a FULL STOP because it is appended to a refusal that has already ended a sentence
    -- and one that ends with this very ref, so without the break the operator read
    ``...named or id'd 'x' 'x' is one of the leftovers...``."""
    from core.artifacts.store import NO_MANIFEST_REASON
    try:
        rows = store.list(kind)
    except Exception:                              # noqa: BLE001 -- the hint is a courtesy, not a check
        return ""
    if any(not s.complete and s.dir_name == ref and s.reason == NO_MANIFEST_REASON for s in rows):
        return (f". {ref!r} is one of the leftovers `sweep` removes, not an artifact with a note or "
                f"a delete of its own; run `python -m core artifacts sweep {kind}` to clear it.")
    return ""


def _rm_refusal(store, kind: str, m, deps) -> "Refusal":
    """The reworded dependents refusal: the store's own sentence ends "pass force=True to orphan
    them", a step nothing in either front end offers, so its raw wording must never reach an
    operator. Same shape as the window's own reword (core/gui/screens/artifact_screen.py's
    ``_dependents_refusal``, which exists for the WORDING alone) -- every dependent, WITH WHY, then
    what to do -- flattened to this tool's one-line convention rather than the window's multi-line
    box."""
    from core.refusals import Refusal
    parents = {}
    for k in sorted({k for k, _, _ in deps}):
        for row in store.list(k):
            parents[(k, row.id)] = row.parents
    clauses = []
    for dep_kind, dep_id, dep_name in deps:
        held = parents.get((dep_kind, dep_id)) or {}
        # dependents()'s first pass matches parents[<kind key>] == id; its second adds simulation
        # caches by fingerprint alone -- the same distinction the window's reword draws.
        fingerprint_only = (kind == "prior" and dep_kind == "simulation"
                            and held.get("prior") != m.id)
        why = _FINGERPRINT_DEPENDENT if fingerprint_only else f"it names this {kind} as a parent"
        clauses.append(f"{dep_kind} {dep_name or '(unnamed)'} [{dep_id}] -- {why}")
    return Refusal(
        f"refusing to delete {kind} {m.name or m.id} [{m.id}]: {len(deps)} artifact(s) depend on "
        f"it: " + "; ".join(clauses) + ". Delete those first.", field="artifact")


def _note(args, store) -> int:
    """``note <kind> <ref> --note TEXT``. The note rule (``require_note``: one line, at most
    ``NOTE_MAX_CHARS`` characters, refused rather than trimmed to fit) runs BEFORE the store is
    touched, so a bad note rewrites no manifest; ``""`` clears the note, which is why ``--note`` is
    required rather than defaulted -- a note must never be cleared by leaving a flag off.

    Two refusals, two field keys, both from elsewhere: ``require_note``'s (the over-long note, the
    newline) carries field="note", so the ladder prints ``(--note)``, while ``set_note``'s "no
    complete artifact" carries field="artifact", whose entry in core/tool/fields.py is None -- the
    tool names the artifact positionally -- so that line simply ends at the message. When the ref
    names a leftover directory, ``_leftover_hint`` appends the missing next step."""
    from core.refusals import Refusal, require_note
    text = require_note("note", args.note)
    try:
        m = store.set_note(args.kind, args.ref, text)
    except Refusal as exc:
        hint = _leftover_hint(store, args.kind, args.ref)
        if hint:
            raise Refusal(exc.message + hint, field=exc.field) from None
        raise
    label = m.name or m.id
    if m.note:
        print(f"[prism] {args.kind} {label}: note = {m.note!r}")
    else:
        print(f"[prism] {args.kind} {label}: note cleared")
    return 0


def _rm(args, store) -> int:
    """``rm <kind> <ref>``. NO ``--force``: dependents are read BEFORE anything is deleted and
    refused in this tool's own words, never the store's raw "pass force=True to orphan them" (no
    front end offers that). A missing ref that names a leftover directory gets ``sweep`` as its next
    step. ``delete`` still reads dependents again and stays the last word for a race between the two
    reads -- the window's own precedent."""
    from core.refusals import Refusal
    try:
        m = store.get(args.kind, args.ref)
    except Refusal as exc:                        # a missing ref: StoreError -> the ladder's exit 1
        hint = _leftover_hint(store, args.kind, args.ref)
        if hint:
            raise Refusal(exc.message + hint, field=exc.field) from None
        raise
    sub = store.path(args.kind, args.ref)
    deps = store.dependents(args.kind, m.id)
    if deps:
        raise _rm_refusal(store, args.kind, m, deps)
    store.delete(args.kind, args.ref)
    print(f"[prism] removed {args.kind} {args.ref}: {sub}")
    return 0


def _joined(clauses: list) -> str:
    """``"a"``, ``"a and b"``, ``"a, b, and c"``: the sweep's "nothing to sweep" clauses, however
    many of them its reads can back."""
    if len(clauses) < 3:
        return " and ".join(clauses)
    return ", ".join(clauses[:-1]) + ", and " + clauses[-1]


def _sweep(args, store) -> int:
    """``sweep [<kind>] [--yes]``: remove every directory of a kind (or of all eight) that has NO
    manifest at all, and the two categories below. Nothing to remove is exit 0; anything that would
    not delete is 1, naming each. A failure never stops the sweep -- ``sweep_incomplete`` finishes
    the rest and reports it, and the two loops below follow the same rule.

    TWO MORE CATEGORIES, each read through its own store call and never through ``list``: a loose
    FILE sitting directly inside a kind directory (``loose_files``, which never descends, so nothing
    inside a record's own folder can be offered), and, in the all-kinds form ALONE, a LEGACY DIRECTORY
    beside the kind directories (``legacy_dirs``, which skips a link or a junction because
    ``remove_legacy`` refuses one).
    Nothing is deleted on the owner's behalf: both appear in the dry run and both wait for
    ``--yes``, and each remover applies the store's recency guard itself -- a directory or file
    written within ``store.RECENT_WRITE_SECONDS`` may be a run in flight, so it is refused.

    A DRY RUN BY DEFAULT. The window asks before it removes and this did not: no preview, no
    confirmation, and a trial run deleted two directories and printed their reasons only
    afterwards. So the default prints exactly what it WOULD remove and removes nothing, and ``--yes``
    performs it. That is a confirmation, not an override -- there is still no ``--force`` here and
    no way to reach a real artifact from this mode -- so it needs no refusal key of its own: a dry
    run refuses nothing.

    WHAT MAY GO: only a directory whose reason is ``NO_MANIFEST_REASON``. One that carries a
    manifest.json this build cannot parse, or that declares another kind, is something nobody here
    understands -- it is named as KEPT and left where it is, because a manifest valid under a
    different SCHEMA reads to this build as "no artifact here", and removing one once cost a trial
    run a real calibration with its payload.

    The candidates and their reasons are read off ``list`` BEFORE the removal -- the same rows the
    table calls incomplete -- and THAT LIST is what is removed, by name. An unknown kind raises
    ``list``'s own refusal, which the ladder turns into exit 1; a kind that cannot be READ is
    reported and does not stop the others."""
    from core.artifacts.store import NO_MANIFEST_REASON
    cands, kept, problems, loose, legacy = [], [], [], [], []
    # Which of the three reads SUCCEEDED: a "nothing to sweep" clause may claim only what was read
    # -- an unreadable kind is not an empty one.
    read_dirs = read_loose = read_legacy = True
    # ONE test for "the all-kinds form", here and at the legacy read below: with a truthiness test
    # here, `sweep ""` swept every kind while skipping the legacy read. Now it is `list`'s refusal.
    kinds = (args.kind,) if args.kind is not None else KINDS
    for kind in kinds:
        try:
            rows = store.list(kind)                # a bad kind is a Refusal: the ladder's exit 1
        except OSError as e:                       # a kind that cannot be read is not an empty one
            problems.append(f"prism artifacts: the {kind} directory could not be read "
                            f"({type(e).__name__}: {e}), so no {kind} leftover was swept")
            read_dirs = False
            continue
        for row in rows:
            if row.complete:
                continue
            (cands if row.reason == NO_MANIFEST_REASON else kept).append(
                (kind, row.dir_name, row.reason))
    for kind in kinds:
        # The first of the two categories. `list` reports DIRECTORIES (store._entries iterates
        # directories only), so a FILE sitting directly inside a kind directory is invisible to every
        # listing in both front ends -- and an older build left such files in a kind directory.
        # loose_files never descends, so an artifact's own payload cannot be reached from here.
        try:
            loose += [(kind, f) for f in store.loose_files(kind)]
        except OSError as e:
            problems.append(f"prism artifacts: the {kind} directory's files could not be read "
                            f"({type(e).__name__}: {e}), so no {kind} loose file was swept")
            read_loose = False
    if args.kind is None:
        # The second category, and the ALL-KINDS form ALONE: `sweep` takes the kind positionally
        # and a legacy directory sits BESIDE the kind directories, under no kind at all, so there is
        # no per-kind form that could name one.
        try:
            legacy = list(store.legacy_dirs())
        except OSError as e:
            problems.append(f"prism artifacts: the store root could not be read "
                            f"({type(e).__name__}: {e}), so no legacy directory was swept")
            read_legacy = False
    reasons = {(k, d): why for k, d, why in cands}
    for kind, dir_name, why in kept:
        print(f"[prism] kept {kind} {dir_name} -- {why}: a directory that carries a manifest.json is "
              f"reported, never swept")
    for line in problems:
        print(line, file=sys.stderr)
    if not cands and not loose and not legacy:
        # Each clause only where its read SUCCEEDED: the problems above say what was not read.
        # No legacy clause for a per-kind sweep at all: it never reads the store root, so it would
        # be claiming what nobody checked -- and a legacy directory may well sit there.
        where = "a kind directory" if args.kind is None else f"the {args.kind} directory"
        said = [text for ok, text in (
            (read_dirs, "every directory here carries a manifest.json"),
            (read_loose, f"no loose file sits inside {where}"),
            (args.kind is None and read_legacy, "no legacy directory sits beside them")) if ok]
        print("[prism] nothing to sweep" + (": " + _joined(said) if said else
                                            " among what could be read") + ".")
        return 1 if problems else 0
    if not args.yes:
        for kind, dir_name, why in cands:
            print(f"[prism] would remove {kind} leftover {dir_name} -- {why}")
        for kind, f in loose:
            print(f"[prism] would remove {kind} loose file {f.name} -- {f.size} bytes inside the "
                  f"{kind} directory, part of no artifact")
        for name in legacy:
            print(f"[prism] would remove legacy directory {name} -- written beside the kind "
                  f"directories by an older build; nothing here reads it")
        total = len(cands) + len(loose) + len(legacy)
        print(f"[prism] dry run: nothing was removed. Re-run with --yes to remove "
              f"{total} item{'' if total == 1 else 's'}.")
        # The listing cannot tell a run in flight from a leftover -- the manifest is written LAST --
        # so a preview taken beside a live training names that training's own directory. The removal
        # refuses it; say so here, where the operator is deciding whether to pass --yes. For every
        # category the preview can hold: each remover applies the recency guard, and the
        # window's own dialog already said "a recently written directory or file is refused".
        print("[prism] anything still being written -- a leftover directory, a loose file, the legacy "
              "directory -- is refused at removal, not swept: an artifact's manifest is written last, "
              "so a run in flight looks exactly like a leftover until it commits, and whatever was "
              "written recently is refused.")
        return 1 if problems else 0
    removed, failed = store.sweep_incomplete([(k, d) for k, d, _ in cands])
    for kind, dir_name in removed:
        why = reasons.get((kind, dir_name))
        print(f"[prism] removed {kind} leftover {dir_name}" + (f" -- {why}" if why else ""))
    for kind, dir_name, reason in failed:
        print(f"prism artifacts: could not remove {kind} leftover {dir_name}: {reason}",
              file=sys.stderr)
    lost = list(failed)
    # The same rule for the other two categories: `loose` and `legacy` were read BEFORE anything was
    # removed and THOSE LISTS are what is walked, so a file that appeared since is simply not in
    # them. Each remover carries its own refusal (the recency guard among them), which is reported
    # per item and never stops the rest -- sweep_incomplete's rule, applied by hand because these
    # two are one-at-a-time calls.
    for kind, f in loose:
        try:
            store.remove_loose(kind, f.name)
        except (Refusal, OSError) as e:            # StoreError is a Refusal, and fielded
            why = getattr(e, "message", f"{type(e).__name__}: {e}")
            lost.append((kind, f.name, why))
            print(f"prism artifacts: could not remove {kind} loose file {f.name}: {why}",
                  file=sys.stderr)
        else:
            print(f"[prism] removed {kind} loose file {f.name}")
    for name in legacy:
        try:
            store.remove_legacy(name)
        except (Refusal, OSError) as e:
            why = getattr(e, "message", f"{type(e).__name__}: {e}")
            lost.append(("", name, why))
            print(f"prism artifacts: could not remove legacy directory {name}: {why}",
                  file=sys.stderr)
        else:
            print(f"[prism] removed legacy directory {name}")
    return 1 if lost or problems else 0


def _summary(args, store) -> int:
    """``summary <kind> <ref> [--out PATH]``: the lineage report -- the artifact, then its parents
    transitively, a parent absent from the store printed as MISSING rather than skipped. A file or
    stdout, never a store kind of its own.

    newline="\\n" explicitly: write_text's default newline=None translates every "\\n" to "\\r\\n" on
    Windows, and the browser's own Lineage report button writes the same text with newline="\\n" --
    so without it the promise that the report is the same bytes whichever front end made it would be
    quietly false.

    ``--out`` naming a directory, or a read-only file, is an ``OSError`` the window's identical write
    (``artifact_screen._lineage_report``) catches and reports -- an operator's typo must not escape
    as an unhandled traceback here either."""
    from core.artifacts import render_lineage
    from core.refusals import Refusal
    text = render_lineage(store, args.kind, args.ref)
    if args.out:
        try:
            Path(args.out).write_text(text, encoding="utf-8", newline="\n")
        except OSError as e:
            raise Refusal(f"could not write the lineage report to {args.out!r}: "
                          f"{type(e).__name__}: {e}") from e
        print(f"[prism] lineage report: {args.out}")
    else:
        print(text, end="" if text.endswith("\n") else "\n")
    return 0


_KIND = "one of " + ", ".join(KINDS)
_REF = "the artifact's name, or its id"


def register(subparsers) -> dict:
    """``{name: subparser}`` -- the contract ``build_parser``'s ``p.subcommands.update(...)`` loop
    needs. One subcommand, six modes."""
    text = "read, annotate and tidy the artifact store (loads nothing, simulates nothing)"
    p = subparsers.add_parser(
        "artifacts", help=text, description=text,
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = p.add_subparsers(dest="mode", required=True,
                             metavar="{list,show,note,rm,sweep,summary}")

    text = "one line per artifact of a kind, or, with no kind, of all eight under headings"
    ls = modes.add_parser("list", help=text, description=text)
    ls.add_argument("kind", nargs="?", default=None, metavar="<kind>", help=_KIND)
    ls.set_defaults(handler=_list, interrupt_note=ARTIFACTS_INTERRUPT_NOTE)

    text = "one artifact's manifest and the records of the run that wrote it"
    show = modes.add_parser("show", help=text, description=text)
    show.add_argument("kind", metavar="<kind>", help=_KIND)
    show.add_argument("ref", metavar="<ref>", help=_REF)
    show.set_defaults(handler=_show, interrupt_note=ARTIFACTS_INTERRUPT_NOTE)

    text = "set or clear one artifact's note"
    note = modes.add_parser("note", help=text, description=text)
    note.add_argument("kind", metavar="<kind>", help=_KIND)
    note.add_argument("ref", metavar="<ref>", help=_REF)
    note.add_argument("--note", required=True, metavar="TEXT",
                      help=f"one line, at most {NOTE_MAX_CHARS} characters; '' clears it. A note "
                           f"with a newline, or a longer one, is refused rather than trimmed to fit")
    note.set_defaults(handler=_note, interrupt_note=ARTIFACTS_INTERRUPT_NOTE)

    text = ("delete one artifact; there is no --force, so one that anything depends on is refused "
            "until its children are deleted")
    rm = modes.add_parser("rm", help=text, description=text)
    rm.add_argument("kind", metavar="<kind>", help=_KIND)
    rm.add_argument("ref", metavar="<ref>", help=_REF)
    rm.set_defaults(handler=_rm, interrupt_note=ARTIFACTS_INTERRUPT_NOTE)

    text = ("remove every directory with no manifest at all, every loose file beside the records, "
            "and (with no kind) the legacy directory an older build left beside the kind "
            "directories (a dry run until --yes)")
    sweep = modes.add_parser("sweep", help=text, description=text)
    sweep.add_argument("kind", nargs="?", default=None, metavar="<kind>",
                       help=f"{_KIND}; with no kind, all eight, and the legacy directory beside them")
    sweep.add_argument("--yes", action="store_true",
                       help="actually remove them. Without it this is a DRY RUN: it prints exactly "
                            "what it would remove and removes nothing, which is the confirmation "
                            "the window asks for in a dialog")
    sweep.set_defaults(handler=_sweep, interrupt_note=ARTIFACTS_INTERRUPT_NOTE)

    text = "the lineage report: this artifact, then its parents, oldest last"
    summary = modes.add_parser("summary", help=text, description=text)
    summary.add_argument("kind", metavar="<kind>", help=_KIND)
    summary.add_argument("ref", metavar="<ref>", help=_REF)
    summary.add_argument("--out", default=None, metavar="PATH",
                         help="write the report here instead of to stdout")
    summary.set_defaults(handler=_summary, interrupt_note=ARTIFACTS_INTERRUPT_NOTE)
    return {"artifacts": p}
