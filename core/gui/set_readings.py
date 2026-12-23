"""Readings of the records a training on sets of recordings writes, for the Training step: what kind of posterior a set
posterior is, where a kept training stands in its average, and what the pass rule has said of a posterior, read from
the records' manifests alone. No toolkit and no torch: the window reads these while it draws, and Home and the Prior
step import nothing of the set path at their launch.

THE BUILT-IN SIZES of a set training are the set trainer's own (``core/SBI/set_training.py``), written here as numbers
because that module loads torch; ``tests/test_applied_and_pending.py`` holds the two equal.

THE PASS RULE (``core/SBI/set_pass_rule.py``) writes one record of kind ``diagnostic`` (variant ``pass rule``) for each
reading, its parents naming the posterior read. A design's state is read from the newest record read at the checks' full
sizes that holds that design's verdict, True passed and False failed: a reading made smaller is a reading, not a
verdict, and never counts here, nor does a verdict of any other kind, which is said as one that cannot be read. An
amortized posterior is checked at the rule's three designs; a narrowed one at its round's design alone, so its three
rows say the designs do not apply and one row at its round's design decides.
"""
from dataclasses import dataclass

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
    ``unread``, for a design not run yet, that a full-size record holds it with no verdict that can be read."""
    design: str
    state: str
    record: "str | None" = None
    least: "dict | None" = None
    floor: "dict | None" = None
    flagged: "int | None" = None
    read: "int | None" = None
    deciding: bool = True
    unread: bool = False

    @property
    def words(self) -> str:
        """The design as a row names it."""
        return ROUND_WORDS if self.design == ROUND else self.design


@dataclass(frozen=True)
class PassRuleReading:
    """What the pass rule has said of a posterior, design by design (``designs``): ``passed`` the deciding designs it
    passed, ``of`` the deciding designs it was read at."""
    designs: tuple
    narrowed: bool = False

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
        on its recordings, where none was; "Not checked", or for a narrowed posterior whether it passed at its round's
        design."""
        if self.of == 0:
            return NOT_CHECKED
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


def _design_entry(manifest, design: str) -> "dict | None":
    results = manifest.body.get("results") if isinstance(manifest.body.get("results"), dict) else {}
    for entry in results.get("designs") or ():
        if isinstance(entry, dict) and entry.get("name") == design:
            return entry
    return None


def pass_rule_of(manifests, posterior_id: str, *, narrowed: bool = False) -> PassRuleReading:
    """What the pass rule has said of the posterior ``posterior_id``, read from ``manifests`` (the store's diagnostic
    records): for each design, the newest record read at the checks' full sizes that holds its verdict, True passed and
    False failed, its state that design's; a design no such record holds is not run yet, and ``unread`` when a record
    holds it with a verdict of any other kind, or none, which does not count. For a ``narrowed`` posterior the three
    designs do not apply and its round's design alone decides. Reads nothing."""
    records = _rule_records(manifests, posterior_id)
    rows = []
    names = DESIGNS + (ROUND,) if narrowed else DESIGNS
    for design in names:
        if narrowed and design != ROUND:
            rows.append(DesignReading(design, DOES_NOT_APPLY, deciding=False))
            continue
        found = next(((manifest, entry) for manifest in records
                      if (entry := _design_entry(manifest, design)) is not None
                      and isinstance(entry.get("passes"), bool)), None)
        if found is None:
            unread = any(_design_entry(manifest, design) is not None for manifest in records)
            rows.append(DesignReading(design, NOT_RUN, unread=unread))
            continue
        manifest, entry = found
        least = entry.get("least_coverage") if isinstance(entry.get("least_coverage"), dict) else None
        floor = entry.get("floor") if isinstance(entry.get("floor"), dict) else None
        rows.append(DesignReading(design, PASSED if entry["passes"] else FAILED, manifest.id, least, floor,
                                  _whole(entry.get("flagged")), _whole(entry.get("predictive_read"))))
    return PassRuleReading(tuple(rows), narrowed=narrowed)
