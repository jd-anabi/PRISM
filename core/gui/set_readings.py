"""Readings of the records a training on sets of recordings writes, for the Training step: what kind of posterior a set
posterior is, where a kept training stands in its average, and what the pass rule has said of a posterior, read from
the records' manifests alone. No toolkit and no torch: the window reads these while it draws, and Home and the Prior
step import nothing of the set path at their launch.

THE BUILT-IN SIZES of a set training are the set trainer's own (``core/SBI/set_training.py``), written here as numbers
because that module loads torch; ``tests/test_applied_and_pending.py`` holds the two equal.

THE PASS RULE (``core/SBI/set_pass_rule.py``) writes one record of kind ``diagnostic`` (variant ``pass rule``) for each
reading, its parents naming the posterior read. A design's state is read from the newest record read at the checks' full
sizes that holds a verdict of that design, True passed and False failed: a reading made smaller is a reading, not a
verdict, and never counts here, nor does a verdict of any other kind, which is said as one that cannot be read. An
amortized posterior is checked at the rule's three designs; a narrowed one at its round's design alone, so its three
rows say the designs do not apply and one row at its round's design decides.

A VERDICT IS OF RECORDINGS, NOT OF A NAME (``pass_rule_of``, the one place it is read; every count of designs passed
goes through it). It is a design's when it was read at the recordings the design holds now (``check_sets.recorded_at``,
``check_sets.equal``), whatever name it was read under: so two designs of the same recordings both follow the newest
reading of them, and a reading at other recordings, as an earlier build made at the model's own files, is no verdict of
the design, which is then not run yet and says which it was read at. A design holds the set made from the posterior's
own experiment (``sets_of``). A narrowed posterior's round's design is drawn from the posterior itself and never
changes, so its verdict is taken by its name.
"""
from dataclasses import dataclass
from pathlib import Path

# The most trainings an averaged training averages, and the fewest saved trainings an average is made of: the engine's,
# read where it reads them, in a module that loads no torch.
from core.refusals import FEWEST_AVERAGED, MOST_TRAININGS, Refusal  # noqa: F401  (the counts read as set_readings' own)

#: The set trainer's built-in sizes: the rows of a pass, of the validation, the most passes, the time each training
#: may take in seconds, and the passes without improvement after which a training stops.
PASS_ROWS = 32_768
VALIDATION_ROWS = 4_096
MAX_PASSES = 1000
WALL_S = 21_600.0
STOP_AFTER = 20

#: The kinds a saved set posterior is, as the saved view's column says them.
ONE_TRAINING = "One training"
AVERAGE_OF = "Average of {}"
NARROWED = "Narrowed"
NARROWED_AVERAGE_OF = "Narrowed, average of {}"

#: The pass rule's designs, in their order, as its record names them, and the design a narrowed posterior is checked at.
DESIGNS = ("spontaneous-pair", "bench", "largest")
ROUND = "round"
ROUND_WORDS = "At its round's design"
#: A design's state, as its row says it.
PASSED, FAILED, NOT_RUN, DOES_NOT_APPLY = "Passed", "Failed", "Not run yet", "Does not apply"
#: The words of the saved view's column for a posterior the pass rule has read at no design.
NOT_CHECKED = "Not checked"
#: The same of one it has read, but at no recordings a design of it holds now; and where the records do not tell which.
READ_ELSEWHERE = "Read at other recordings"
READ_UNKNOWN = "Read at recordings not known"
#: The same of one it has read, whose own experiment cannot be read, so that its designs' recordings are not known.
EXPERIMENT_UNREAD = "Its experiment could not be read"
PASSED_AT = "Passed at {} of {} designs"
#: What follows it for a posterior no bar on its narrowing was measured for; and for one of the parameters the bar was
#: measured on, but on other recordings.
NO_MEASURED_BAR = ", no measured bar"
MEASURED_ELSEWHERE = ", no bar measured on its recordings"
PASSED_AT_ITS_ROUND = "Passed at its round's design"
FAILED_AT_ITS_ROUND = "Failed at its round's design"
VARIANT = "pass rule"
#: How a record names what a posterior with no measured bar on its narrowing is held to, as the pass rule writes it.
LEARNED_RULE = "learned"
#: The file of a training's folder that keeps the experiment it was trained for: ``set_records.EXPERIMENT_FILE``,
#: written here because that module loads torch; ``tests/test_applied_and_pending.py`` holds the two equal.
EXPERIMENT_FILE = "experiment.json"


def sets_to_check(draft) -> dict:
    """The three sets of recordings a posterior trained now would be checked on, by their names: those of the experiment
    ``draft``, step 1's, holds, its file read as it stands, each read or made as the pass rule reads it
    (``check_sets.read``). For one that cannot be made, the refusal's sentence, as for all three when the experiment's
    file cannot be read. None at all while step 1 holds no experiment."""
    if not getattr(draft, "experiment", ""):
        return {}
    from core.SBI import check_sets                  # here, not at the top: this module imports nothing of the set path
    try:
        trained = draft.read_experiment()
    except Refusal as refused:
        return dict.fromkeys(DESIGNS, refused.message)
    found = {}
    for name in DESIGNS:
        try:
            found[name] = check_sets.read(draft.experiment_path().parent, name, trained, say=False)
        except Refusal as refused:
            found[name] = refused.message
    return found


def draws_a_drive(posterior) -> bool:
    """Whether the largest set of the experiment the posterior in use was trained for holds a driven recording
    (``check_sets.draws_a_drive``); True for one that holds no experiment to read."""
    from core import experiments
    from core.SBI import check_sets
    trained = getattr(posterior, "experiment", None)
    return not isinstance(trained, experiments.Experiment) or check_sets.draws_a_drive(trained)


def never_driven(experiment) -> tuple:
    """The drives a posterior trained for ``experiment`` was trained on that no recording of the sets it is checked at is
    driven on (``check_sets.never_driven``); none with no experiment."""
    from core import experiments
    from core.SBI import check_sets
    return check_sets.never_driven(experiment) if isinstance(experiment, experiments.Experiment) else ()


def digest_of(experiment) -> str:
    """The digest a record names ``experiment`` by (``check_sets.digest``); "" for one that cannot be written as a file."""
    from core.SBI import check_sets
    return check_sets.digest(experiment) or ""


def sets_of(experiment) -> tuple:
    """The recordings each design of a posterior trained for ``experiment`` holds now, as (its name, the set made from
    the experiment): a file that stands for a set holds the same ones, so none is read. A set that cannot be made is
    left out, and there are none with no experiment."""
    from core import experiments
    from core.SBI import check_sets
    found = []
    for name in DESIGNS if isinstance(experiment, experiments.Experiment) else ():
        try:
            found.append((name, check_sets.made(name, experiment)))
        except Refusal:
            continue
    return tuple(found)


def saved_sets(manifest, folders) -> "tuple | None":
    """``sets_of`` the saved posterior of the record ``manifest``, from the whole experiment it was trained for, which
    its folder keeps, or, for an average, whose folder holds its record alone, that of the first training it averages;
    ``folders`` are the folders of the saved posteriors, by their ids. None where that experiment cannot be read."""
    from core import experiments
    folder = folders.get((manifest.parents or {}).get("member_1") if _members(manifest) else manifest.id)
    if folder is None:
        return None
    try:
        return sets_of(experiments.read_experiment(Path(folder) / EXPERIMENT_FILE))
    except Refusal:
        return None


def files_of(folder) -> dict:
    """The experiments of a model's ``folder`` of them, by the digest a record of an earlier build names one by
    (``check_sets.by_digest``). The caller gives the folder: this module does not import the engine's settings."""
    from core.SBI import check_sets
    return check_sets.by_digest(folder)


def _members(manifest) -> "int | None":
    """How many trainings an averaged record averages; None for a record of one training."""
    body = getattr(manifest, "body", None)
    training = body.get("training") if isinstance(body, dict) else None
    averaged = training.get("averaged") if isinstance(training, dict) else None
    members = averaged.get("members") if isinstance(averaged, dict) else None
    return len(members) if isinstance(members, list) else None


def members_of(manifest) -> int:
    """How many trainings a set posterior's record averages; 0 for a record of one training."""
    return _members(manifest) or 0


def is_narrowed(manifest) -> bool:
    """Whether a posterior's record says a narrowing round made it: its truncation held, or it is not amortized."""
    body = getattr(manifest, "body", None)
    body = body if isinstance(body, dict) else {}
    return body.get("truncation") is not None or body.get("amortized") is False


def is_sets(manifest) -> bool:
    """Whether a posterior's record is of a training on sets of recordings."""
    body = getattr(manifest, "body", None)
    return isinstance(body, dict) and body.get("mode") == "sets"


def posterior_kind(manifest) -> str:
    """What kind of posterior a set posterior's record is, as the saved view says it: "One training", "Average of 3",
    "Narrowed", "Narrowed, average of 3"."""
    members, narrowed = _members(manifest), is_narrowed(manifest)
    if members is None:
        return NARROWED if narrowed else ONE_TRAINING
    return (NARROWED_AVERAGE_OF if narrowed else AVERAGE_OF).format(members)


def _experiment(manifest) -> dict:
    """The experiment a set posterior was trained for, as its record's conditioning holds it; empty for none."""
    body = getattr(manifest, "body", None)
    conditioning = body.get("conditioning") if isinstance(body, dict) else None
    experiment = conditioning.get("experiment") if isinstance(conditioning, dict) else None
    return experiment if isinstance(experiment, dict) else {}


def experiment_of(manifest) -> str:
    """The name of the experiment a set posterior was trained for, as its conditioning holds it; "" for none."""
    name = _experiment(manifest).get("name")
    return name if isinstance(name, str) else ""


def variables_of(manifest) -> tuple:
    """The variables a set posterior was trained on, by the names its record gives them, in their order; none for a
    record that holds none."""
    channels = _experiment(manifest).get("channels")
    return tuple(channel["name"] for channel in channels if isinstance(channel, dict)
                 and isinstance(channel.get("name"), str)) if isinstance(channels, (list, tuple)) else ()


def measured_elsewhere(floor) -> "tuple[float, float] | None":
    """The bar on narrowing a ``floor`` says was measured for a posterior's parameters on other recordings than its own,
    and how many seconds each of those two spontaneous recordings lasted; None for a floor that says no such thing, as
    every one of a posterior of other parameters, and of a record made before it was said."""
    held = floor.get("measured_elsewhere") if isinstance(floor, dict) else None
    figures = tuple(held.get(name) for name in ("bar", "seconds")) if isinstance(held, dict) else ()
    return figures if figures and all(type(one) in (int, float) for one in figures) else None


@dataclass(frozen=True)
class DesignReading:
    """One design of the pass rule, as the last full-size reading that holds it says it: ``design`` as the record names
    it, ``state`` (Passed, Failed, Not run yet, or Does not apply for a narrowed posterior's three designs), the
    ``record`` that says it (None for none), the parameter of least coverage at 0.95 with its coverage and its line
    (``least``), the floor's reading (``floor``), and the flagged and read observations of its predictive check;
    ``read_as``, the name the verdict was read under, its own or another design's of the same recordings; ``unread``,
    for a design not run yet, that a full-size record holds it with no verdict that can be read; and ``elsewhere``, for
    one, the newest full-size record that holds its name at other recordings than its own now, and which in words, ""
    where the record does not tell them."""
    design: str
    state: str
    record: "str | None" = None
    least: "dict | None" = None
    floor: "dict | None" = None
    flagged: "int | None" = None
    read: "int | None" = None
    deciding: bool = True
    unread: bool = False
    read_as: str = ""
    elsewhere: "tuple[str, str] | None" = None

    @property
    def words(self) -> str:
        """The design as a row names it."""
        return ROUND_WORDS if self.design == ROUND else self.design


@dataclass(frozen=True)
class PassRuleReading:
    """What the pass rule has said of a posterior, design by design (``designs``): ``passed`` the deciding designs it
    passed, ``of`` the deciding designs it was read at; ``experiment_read``, whether the experiment it was trained for
    could be read, without which no reading can be compared with a design."""
    designs: tuple
    narrowed: bool = False
    experiment_read: bool = True

    @property
    def passed(self) -> int:
        return sum(1 for one in self.designs if one.deciding and one.state == PASSED)

    @property
    def of(self) -> int:
        return sum(1 for one in self.designs if one.deciding and one.state in (PASSED, FAILED))

    @property
    def learned(self) -> bool:
        """Whether no bar on narrowing was measured for the posterior at its recordings, so that it was held to having
        learned something."""
        return any(isinstance(one.floor, dict) and one.floor.get("rule") == LEARNED_RULE for one in self.designs)

    @property
    def words(self) -> str:
        """The saved view's column: "Passed at 3 of 3 designs", and that no bar on its narrowing was measured, or none
        on its recordings, where none was; "Not checked", or that it was read only at recordings its designs do not hold
        now, or that its own experiment could not be read; or for a narrowed posterior whether it passed at its round's
        design."""
        if self.of == 0:
            read = [one.elsewhere[1] for one in self.designs if one.elsewhere is not None]
            return (NOT_CHECKED if not read else EXPERIMENT_UNREAD if not self.experiment_read
                    else READ_ELSEWHERE if any(read) else READ_UNKNOWN)
        if self.narrowed:
            return PASSED_AT_ITS_ROUND if self.passed else FAILED_AT_ITS_ROUND
        said = PASSED_AT.format(self.passed, len([one for one in self.designs if one.deciding]))
        if not self.learned:
            return said
        return said + (MEASURED_ELSEWHERE if any(measured_elsewhere(one.floor) for one in self.designs) else
                       NO_MEASURED_BAR)


def _whole(value) -> "int | None":
    return value if type(value) is int else None


def _rule_records(manifests, posterior_id: str) -> list:
    """The full-size pass-rule records of the posterior ``posterior_id`` among ``manifests``, newest first."""
    found = []
    for manifest in manifests or ():
        body = getattr(manifest, "body", None)
        parents = getattr(manifest, "parents", None)
        if not isinstance(body, dict) or not isinstance(parents, dict):
            continue
        results = body.get("results") if isinstance(body.get("results"), dict) else {}
        if (body.get("diagnostic") != "sets" or body.get("variant") != VARIANT
                or parents.get("posterior") != posterior_id or results.get("full_size") is not True):
            continue
        found.append(manifest)
    return sorted(found, key=lambda manifest: str(getattr(manifest, "created", "")), reverse=True)


def held_at(entry, now, sets=(), files=None) -> "tuple[bool, str]":
    """Whether a record's ``entry`` was read at the recordings ``now``, a design's (None: they cannot be worked out),
    and, where it was not, at which in words, "" where that cannot be told."""
    if now is None:
        return False, ""
    from core.SBI import check_sets
    read = check_sets.recorded_at(entry, sets, files)
    if read is None:
        return False, ""
    same = check_sets.equal(read, now)
    return same, "" if same else check_sets.told_apart(read, now)


def entry_at(manifest, design: str, sets=(), files=None) -> "dict | None":
    """The entry of the pass rule's record ``manifest`` that was read at the recordings ``design`` holds now, of
    ``sets`` (``sets_of``), whatever name it was read under: one that holds a verdict before one that does not, then the
    design's own. A narrowed posterior's round's design, by its name. None for none."""
    now = dict(sets)
    found = [entry for entry in _entries(manifest)
             if (entry.get("name") == ROUND if design == ROUND else
                 entry.get("name") != ROUND and held_at(entry, now.get(design), now.values(), files)[0])]
    return min(found, key=lambda entry: (not isinstance(entry.get("passes"), bool), entry.get("name") != design),
               default=None)


def _entries(manifest) -> list:
    results = manifest.body.get("results") if isinstance(manifest.body.get("results"), dict) else {}
    return [entry for entry in results.get("designs") or () if isinstance(entry, dict)]


def pass_rule_of(manifests, posterior_id: str, *, narrowed: bool = False, sets=(), files=None) -> PassRuleReading:
    """What the pass rule has said of the posterior ``posterior_id``, read from ``manifests`` (the store's diagnostic
    records): for each design, the newest record read at the checks' full sizes that holds a verdict of the recordings
    the design holds now (``sets``, the posterior's by their designs' names: ``sets_of``; None where the experiment it
    was trained for could not be read, so that nothing read counts), under whatever name, True
    passed and False failed. A design no such record holds is not run yet: ``unread`` when one holds it with a verdict
    of any other kind, or none, which does not count; ``elsewhere`` when one holds its name at other recordings, or at
    recordings neither its text nor the model's ``files`` (``files_of``) tell. For a ``narrowed`` posterior the three
    designs do not apply and its round's design alone decides. Reads nothing."""
    experiment_read, sets = sets is not None, sets or ()
    records, now = _rule_records(manifests, posterior_id), dict(sets)
    rows = []
    for design in DESIGNS + (ROUND,) if narrowed else DESIGNS:
        if narrowed and design != ROUND:
            rows.append(DesignReading(design, DOES_NOT_APPLY, deciding=False))
            continue
        held = [(manifest, entry) for manifest in records
                if (entry := entry_at(manifest, design, sets, files)) is not None]
        found = next(((manifest, entry) for manifest, entry in held if isinstance(entry.get("passes"), bool)), None)
        if found is None:
            named = [(manifest.id, held_at(entry, now.get(design), now.values(), files)) for manifest in records
                     for entry in _entries(manifest) if entry.get("name") == design != ROUND]
            elsewhere = next(((ident, at) for ident, (same, at) in named if not same), None)
            rows.append(DesignReading(design, NOT_RUN, unread=bool(held), elsewhere=elsewhere))
            continue
        manifest, entry = found
        least = entry.get("least_coverage") if isinstance(entry.get("least_coverage"), dict) else None
        floor = entry.get("floor") if isinstance(entry.get("floor"), dict) else None
        rows.append(DesignReading(design, PASSED if entry["passes"] else FAILED, manifest.id, least, floor,
                                  _whole(entry.get("flagged")), _whole(entry.get("predictive_read")),
                                  read_as=entry.get("name") or design))
    return PassRuleReading(tuple(rows), narrowed=narrowed, experiment_read=experiment_read)
