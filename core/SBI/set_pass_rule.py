"""The pass rule of a set posterior (core/SBI/set_records.py): at each of its designs, a calibration
(core/SBI/set_calibration.py) and a readable predictive check (core/SBI/set_predictive.py), each written as its own
record, and, at the one it is judged at, how far it narrowed its parameters; read into one record of kind ``diagnostic``
that names every check's record as its parent.

THE RULE (``pass_rule_sets``). An amortized posterior is checked at three designs, named ``DESIGNS``, in their order,
the three sets of recordings made from the experiment it was trained for (core/SBI/check_sets.py): ``spontaneous-pair``,
two spontaneous recordings; ``bench``, the experiment's own recordings, its usual set; and ``largest``, the largest set
its ranges draw. Each is read (``read_design``) from the file named for it in the model's folder of experiments
(``bench.json``), or from the one file named after it (``bench-*.json``, its twins), when that file holds the set's
recordings, of the posterior's variables over the posterior's ranges at its frame interval; else it is made. So a
posterior trained for the experiment such files were written for is checked on those files, one of x alone on
``bench.json`` and one of x and p on its twin ``bench-two.json``, and one trained for any other is checked at
its own recordings and never on them. A design whose recordings are those of an earlier one, under the same drives
(``check_sets.equal``), as a usual set of two spontaneous recordings is, is not checked again: its entry names the
earlier (``same_as``), holds what was read there, and passes with it. A posterior whose largest set holds no driven
recording is checked on spontaneous recordings alone, and the rule's last line says so. One trained on several drives is
never checked on a drive none of its sets' recordings is driven on, as where its ranges draw fewer drives a set than the
model has (``check_sets.never_driven``): the rule's last line and its record (``never_driven``) name it. At each design,
with each subset of the posterior's variables its training drew (``experiments.drawn_subsets``: the whole set first,
then fewer; one subset, the one variable, for a posterior of one), a calibration and then a predictive check each handed
the subset, each from the rule's seed, each written as the check writes its own, unnamed, under the rule's note.
The three designs' checks all draw from the rule's one seed, so they draw largely the same truths, and their verdicts
are paired, not independent: three passes are not three independent pieces of evidence. A design passes when:
    * its calibration's coverage holds, every parameter at every level (its ``passes``);
    * its predictive check passes, no more of its observations flagged than its share allows (its ``passes``);
    * and, where its narrowing is judged, it is at or under the bar it is held to.
A design of a posterior of several variables passes only when it passes so with every subset its training drew, its
narrowing judged with each. The rule passes when every design passes, and is stated only when every design of the
posterior was checked in its record: a design named alone is checked and judged, and the rule left unstated (None).

THE FLOOR. The calibration's floor reading is its parameters' narrowing, each its draws' standard deviation in the
flow's coordinates, the prior's being 1 there, averaged over the box's parameters but its temperature, which is
reported apart; beside it stands the parameter that narrowed most, of those the average counts, with its narrowing
(``best``), and those not counted, by name (``left_out``): a temperature the model takes as given is told by no
recording, so its narrowing says nothing of what was learned. An amortized posterior is held to one of two bars
(``check_sets.bar_of``), and the entry it is judged in says which (``rule``):
    * ``"measured"``: the reading is at most 0.69 (``FLOOR_BAR``), judged at two spontaneous recordings of 10 s, on a
      box whose parameters but its temperature are tier-1's twelve (``TIER_1``, in any order). It is the narrowing the
      hybrid representation reached over those twelve from one such recording, and a set posterior given two is to
      narrow at least as far;
    * ``"learned"``: any other posterior must have learned something: the parameter that narrowed most is at most
      ``LEARNED_BAR``, 0.9, of its starting range's spread. It is judged at the experiment's own recordings, ``bench``,
      or at the earlier design they are. For another box no bar was measured. For one of those twelve parameters whose
      pair is not two recordings of 10 s the bar was measured, but on other recordings, and each entry says so
      (``measured_elsewhere``: that ``bar`` and the ``seconds`` of each of the two recordings; None for any other).
At any other design the reading is reported and not judged (``judged`` False, ``rule`` and ``holds`` None), the design
the posterior's bar is judged at named beside it (``judged_at``). A narrowed posterior's narrowing is against its
region's spread, not the prior's, so its floor is reported and judged nowhere (``judged_at`` None).
A time scale too short for a long recording is drawn again (the fine-step guard's, core/SBI/set_calibration.py), so the
truths lie on a part of its range alone, and draws spread over that part are narrower than the range with nothing
learned. Where any was drawn again, the time scale's narrowing is therefore read against the part its recordings leave
it: divided by the share of its draws kept, the observations simulated over those and the time scales drawn again. So
``best`` holds it, and so the ``"learned"`` bar reads it. The entry says what was so read (``time_scale``: the
``parameter``, the share ``drawn_again`` and the ``narrowing`` as read; None with none drawn again, and for a narrowed
posterior), and the rule's line says it too. Every other parameter's narrowing, the averaged reading and the measured
bar stay as they stand, as does the calibration's own record.

A NARROWED POSTERIOR (core/SBI/set_rounds.py). Its round was trained at one design, read from its region: the design
``ROUND``, the experiment the posterior was trained for with its round's recordings in their order, each under the
condition its region records or none, of its frames at the experiment's frame interval. It is checked there alone, with
the variables its round's recordings record alone, one subset (``set_inference.subsets_read``), and
the rule is stated by that design; any design named for it is refused under the design. Its record holds, under
``accepted``, the consents it was read under.

THE SIZES. ``CALIBRATION_OBSERVATIONS`` observations of ``CALIBRATION_DRAWS`` draws each for the calibration and
``PREDICTIVE_OBSERVATIONS`` observations for the predictive check, the checks' own full sizes, are the rule's defaults;
the record is ``full_size`` only when all three are read at them. A rule read smaller is a reading, not a verdict to
act on: its lines are wider and its predictive check's share is read over fewer observations. The predictive check is
not a sharp test (core/SBI/set_predictive.py): a design that passes it is one whose statistics the posterior's draws
reproduce, no more.

THE RECORD. Kind ``diagnostic``, its parents the posterior, the prior it was trained from and every check's record,
each under its check and its design joined by an underscore (``parent_key``), and for a subset of several variables its
variables after an at sign, joined by plus signs (``calibration_bench@x+p``), which the store knows as a calibration's
keys, so that no check the rule names can be deleted under it. Its body is the store's four parts: ``diagnostic``
``"sets"``, ``variant`` ``"pass rule"``, ``settings`` (the designs checked, the three sizes and the seed, copied into
the record's configuration) and ``results``: ``mode`` ``"sets"``, ``what`` ``"set pass rule"``, ``full_size``, the
seed, and for each design in its order its name, its text as the software writes it (``text``), so that the record says
what was checked whether a file held it or not, and that text's sha256 (``set_calibration.design_record``); the name of
the earlier design whose recordings it holds, or None (``same_as``); the ids of its calibration and its predictive
check, whether its coverage holds, its parameter of least coverage at 0.95 (``LEAST_LEVEL``) with its line, its floor
(its reading, the temperature's, the parameter that narrowed most, those left out of it, the time scale's where any was
drawn again, where its bar was measured on other recordings, whether it is judged, by which rule, its bar and whether
it holds, and the design the posterior's bar is judged at), its predictive check's flagged and read observations and
whether it passes, and whether the design passes; then the rule's verdict, and the drives the posterior was trained on
that no recording of its three sets is driven on (``never_driven``, none for a narrowed posterior, which reads
recordings of its round's design alone). For a posterior of several variables each design's entry also names the
experiment its twin holds (``experiment``) and holds, under ``subsets``, one such entry for each subset, its
``variables`` among it and neither the text nor the earlier design, which are the design's; the design's own fields are
those of the subset that decides it, the first that fails, else the whole set's, its ``variables`` naming that subset,
and it passes only when every subset passes. A record made before the text, the earlier design, the rule, the parameter
that narrowed most, those left out of it, the time scale's, where a bar was measured and the drives never checked were
kept holds none of them, and is read without them. ``results.json`` is a copy of the results. A number that is not
finite is recorded as None. A seed of None draws one, records it and hands it to every check.

Each check's record is written when it finishes, a line naming it by its kind and its id as soon as it is, and the
rule's once every design is checked: a rule stopped partway, or failing at a later design, keeps the checks it finished,
each named already, and writes no record of its own. Every knob is an argument. The command line's
``sets pass-rule`` (core/tool/sets.py) and the window's Checks step reach this module.
"""
from __future__ import annotations

import json
import logging
import math
import random
from dataclasses import replace

import torch

from core import config, experiments, rng
from core.artifacts.store import check_if_name_taken, resolve_store
from core.config import named_device
from core.Helpers import file_manager
from core.refusals import Refusal, require_at_least
from core.runs import public_entry
from core.SBI import check_sets, set_calibration, set_inference, set_predictive, set_records

log = logging.getLogger(__name__)

#: The designs an amortized posterior is checked at, in their order: the three sets made from the experiment it was
#: trained for.
DESIGNS = check_sets.NAMES
#: The design a narrowed posterior is checked at, its round's, read from its region.
ROUND = "round"
#: The design the measured floor is judged at, and its bar: the hybrid representation's narrowing over tier-1's twelve
#: from one spontaneous recording of 10 s, which two such recordings are to reach at least.
FLOOR_DESIGN = check_sets.PAIR
FLOOR_BAR = 0.69
#: The bar of a posterior none was measured for, on its parameter that narrowed most: its answers at most this share of
#: its starting range's spread, so that the posterior has learned something.
LEARNED_BAR = 0.9
#: The time scale by its name in every box: the dimensional parameter the fine-step guard reads.
TIME_SCALE = "t_scale"
#: Tier-1's twelve parameters, the box's but the temperature, on which the floor's bar was measured.
TIER_1 = check_sets.TIER_1
#: The level the least coverage is reported at.
LEAST_LEVEL = 0.95
#: The two checks at each design, in their order, as the record's parent keys name them.
CHECKS = ("calibration", "predictive")
#: The rule's sizes, the checks' own full sizes.
CALIBRATION_OBSERVATIONS = set_calibration.OBSERVATIONS
CALIBRATION_DRAWS = set_calibration.N_SAMPLES
PREDICTIVE_OBSERVATIONS = set_predictive.OBSERVATIONS

VARIANT = "pass rule"
WHAT = "set pass rule"


def parent_key(check: str, design: str, variables: "tuple[str, ...] | None" = None) -> str:
    """The key the rule's record names the record of ``check`` (one of ``CHECKS``) at the design ``design`` under, read
    with the subset ``variables``: the check and the design joined by an underscore for one variable or None, as a
    posterior of one variable's always were, and for several their names after an at sign, joined by plus signs. A
    training draws at most one subset of one variable, the variables it keeps in every design, so no two subsets share a
    key."""
    key = f"{check}_{design}"
    if variables is None or len(variables) <= 1:
        return key
    return f"{key}@{'+'.join(variables)}"


def round_design(posterior) -> experiments.Experiment:
    """The design the narrowed posterior ``posterior``'s round was trained at (the module's account), as an experiment:
    the experiment it was trained for, named ``ROUND``, its conditions those its round's recordings are under, in the
    order they first stand, and its recordings the round's, in their order."""
    experiment = posterior.experiment
    conditions, recordings = {}, []
    for slot in set_inference.narrowed_region(posterior).design:
        condition = set_inference.condition_of(slot["condition"])
        if condition is not None:
            conditions.setdefault(condition.name, condition)
        recordings.append(experiments.Recording(None if condition is None else condition.name,
                                                int(slot["frames"]) * float(experiment.frame_interval)))
    return replace(experiment, name=ROUND, about="The design a narrowed posterior's round was trained at.",
                   conditions=tuple(conditions.values()), recordings=tuple(recordings))


def read_design(cfg, posterior, name: str, *, say: bool = True) -> experiments.Experiment:
    """The design ``name`` the posterior ``posterior`` is checked at. One of ``DESIGNS`` is the set of that name of the
    experiment the posterior was trained for (``check_sets.read``): from its file among the model's experiments where
    one holds that set, else made, so that no file is needed; the log names the files passed over unless ``say`` is
    False.

    Any other name is an experiment's of the model's, each file read once: the file named for it, ``name.json``, when
    its variables are the posterior's, recorded alike (``experiments.recorded_alike``); else the one twin named after
    it, ``name-*.json``, whose variables are, a twin that cannot be read skipped with a warning record naming it.
    Refused under the design: the file named for it when it cannot be read, or when it is not there and no twin is (the
    reader's own refusal, naming it); and no file of either name whose variables are the posterior's, or two twins whose
    variables are, naming the files read, the posterior's variables, and each twin that cannot be read with what is
    wrong in it, since the one the posterior needs may be among them. The command line's checks at a design read theirs
    so too (core/tool/sets.py)."""
    folder = config.experiments_folder(cfg.model)
    if name in DESIGNS:
        try:
            return check_sets.read(folder, name, posterior.experiment, say=say)
        except Refusal as error:
            raise Refusal(str(error), field="design") from None
    named = folder / f"{name}.json"
    twins = sorted(path for path in folder.glob(f"{name}-*.json") if path.is_file())
    trained = posterior.experiment.channels
    read = []
    if named.is_file() or not twins:
        try:
            experiment = experiments.read_experiment(named)
        except experiments.ExperimentRefusal as error:
            raise Refusal(str(error), field="design") from None
        if experiments.recorded_alike(experiment.channels, trained):
            return experiment
        read.append(named)
    matching, unread = [], []
    for path in twins:
        try:
            experiment = experiments.read_experiment(path)
        except experiments.ExperimentRefusal as error:
            log.warning(f"[sets] the experiment '{path.name}', named after the design '{name}', cannot be read, so it "
                        f"is not read as a twin of the design: {error}")
            why = " ".join(problem.message for problem in error.problems)
            unread.append(f"'{path.name}', named after it, cannot be read: {why.rstrip('.')}")
            continue
        read.append(path)
        if experiments.recorded_alike(experiment.channels, trained):
            matching.append((path, experiment))
    if len(matching) == 1:
        return matching[0][1]
    label = posterior.name or posterior.id
    held = ", ".join(channel.name for channel in trained)
    files = ", ".join(f"'{path.name}'" for path in read)
    found = ([] if not read else
             [f"of the files read ({files}), "
              + ("none is" if not matching else f"{len(matching)} twins are: "
                 + ", ".join(f"'{path.name}'" for path, _experiment in matching))])
    found_here = "; ".join(found + unread)
    raise Refusal(f"The design '{name}' is read from the file named for it, or else from the one twin named after it, "
                  f"whose observed variables are those the posterior '{label}' was trained on ({held}), each its name, "
                  f"its expression, its scale and its offset, in their order: {found_here}.", field="design")


def confirming_design(cfg, other, name: str, experiment) -> experiments.Experiment:
    """The recordings a posterior ``other``, trained without one of the variables, confirms a claim at that a report
    made at its design ``name``, read as ``experiment``: the report's own, of the variables ``other`` was trained on,
    over its ranges. The file ``other`` reads the design from by itself is taken where it holds those very recordings,
    so that a report's record names that file's text; otherwise the report's set with the other variable left out."""
    try:
        own = read_design(cfg, other, name, say=False)
    except Refusal:
        own = None
    if own is not None and check_sets.equal(own, experiment):
        return own
    return replace(experiment, channels=other.experiment.channels, family=other.experiment.family)


def _designs(cfg, posterior, design: "str | None") -> list:
    """The designs the rule checks the posterior at, each as ``(name, experiment, record)``, its record its name, its
    text and the text's sha256 (``set_calibration.design_record``): for a narrowed posterior,
    its round's alone, any name refused; for an amortized one, ``design`` alone when given, a name that is none of
    ``DESIGNS`` refused, else every one of them (``read_design``). Each checked as the checks check their design
    (``design_of``) and written as its text; each refused under the design, a model that is not one of one's
    own under the model."""
    label = posterior.name or posterior.id
    if set_inference.narrowed_region(posterior) is not None:
        if design is not None:
            raise Refusal(f"The posterior '{label}' is narrowed, and a narrowed posterior is judged at the design its "
                          f"round was trained at alone, read from its region; got the design {design!r}.",
                          field="design")
        chosen = [(ROUND, round_design(posterior))]
    else:
        if design is not None and design not in DESIGNS:
            listed = ", ".join(f"'{name}'" for name in DESIGNS)
            raise Refusal(f"The pass rule judges a set posterior at its designs {listed}, or at one of them alone; got "
                          f"the design {design!r}.", field="design")
        chosen = [(name, read_design(cfg, posterior, name)) for name in ([design] if design is not None else DESIGNS)]
    held = []
    for name, experiment in chosen:
        set_calibration.design_of(cfg, posterior, experiment)
        held.append((name, experiment, set_calibration.design_record(experiment, name)))
    return held


def _judged_on(cfg, posterior, designs: list) -> tuple:
    """The spontaneous pair and the usual set of the amortized posterior ``posterior``, which say which bar it is held
    to and where: as ``designs`` holds them, else read (``read_design``)."""
    held = {name: experiment for name, experiment, _record in designs}
    return tuple(held[name] if name in held else read_design(cfg, posterior, name, say=False)
                 for name in (check_sets.PAIR, check_sets.USUAL))


def _least(calibration: dict) -> dict:
    """The parameter of least coverage at ``LEAST_LEVEL``, the first such in the box's order, with its line; one read
    over no observation (its coverage None) counts as the least."""
    least = None
    for parameter in calibration["parameters"]:
        at = next(entry for entry in parameter["coverage"] if entry["level"] == LEAST_LEVEL)
        reading = {"level": LEAST_LEVEL, "parameter": parameter["name"], "coverage": at["coverage"],
                   "line": at["line"]}
        if least is None or (least["coverage"] is not None
                             and (at["coverage"] is None or at["coverage"] < least["coverage"])):
            least = reading
    return least


def _narrowings(calibration: dict) -> dict:
    """The narrowing of each parameter of the ``calibration``, by its name, of those that can be read."""
    return {one["name"]: one["narrowing"] for one in calibration["parameters"]
            if one.get("narrowing") is not None and math.isfinite(one["narrowing"])}


def _time_scale(calibration: dict) -> "dict | None":
    """What the time scale (``TIME_SCALE``) is read against in the ``calibration`` (the module's account): its name, the
    share of its draws ``drawn_again``, and its narrowing against the rest of its range, None when it cannot be read.
    None where no time scale was drawn again, as for a narrowed posterior, whose rows are drawn again whole."""
    observations = calibration.get("observations") or {}
    simulated, again = observations.get("simulated") or 0, observations.get("time_scales_redrawn") or 0
    if not again:
        return None
    narrowing, drawn = _narrowings(calibration).get(TIME_SCALE), simulated + again
    return {"parameter": TIME_SCALE, "drawn_again": again / drawn,
            "narrowing": None if narrowing is None or not simulated else narrowing * drawn / simulated}


def _best(calibration: dict, time_scale: "dict | None") -> dict:
    """The parameter of the ``calibration`` that narrowed most, of those its averaged reading counts, and its narrowing,
    each None when none can be read; the time scale's as ``time_scale`` has it read, where any was drawn again."""
    counted = set(calibration["floor"]["parameters"])
    read = {name: narrowing for name, narrowing in _narrowings(calibration).items() if name in counted}
    if time_scale is not None and time_scale["narrowing"] is not None:
        read[time_scale["parameter"]] = time_scale["narrowing"]
    name = min(read, key=read.get, default=None)
    return {"parameter": name, "narrowing": read.get(name)}


def _floor(calibration: dict, experiment, judged_on) -> dict:
    """The floor at the design read from ``experiment`` (the module's account), judged where the posterior's bar is:
    ``judged_on`` the posterior's spontaneous pair and its usual set, None for a narrowed posterior's, which is judged
    at none."""
    held, time_scale = calibration["floor"], _time_scale(calibration)
    best = _best(calibration, time_scale)
    left_out = [one["name"] for one in calibration["parameters"] if one["name"] not in held["parameters"]]
    floor = {"spread": held["spread"], "temperature": held["temperature"], "best": best, "left_out": left_out,
             "time_scale": time_scale, "measured_elsewhere": None, "judged": False, "rule": None, "bar": FLOOR_BAR,
             "holds": None, "judged_at": None}
    if judged_on is None:
        return floor
    rule, floor["judged_at"] = check_sets.bar_of(held["parameters"], *judged_on)
    if check_sets.measured_elsewhere(held["parameters"], judged_on[0]):
        floor["measured_elsewhere"] = {"bar": FLOOR_BAR, "seconds": check_sets.MEASURED_S}
    if check_sets.judged(rule, experiment, judged_on[1]):
        reading, bar = ((held["spread"], FLOOR_BAR) if rule == check_sets.MEASURED else
                        (best["narrowing"], LEARNED_BAR))
        floor.update(judged=True, rule=rule, bar=bar,
                     holds=reading is not None and math.isfinite(reading) and reading <= bar)
    return floor


def _entry(name: str, digest: str, calibration, predictive, experiment, judged_on) -> dict:
    """One design's entry of the record (the module's account)."""
    read, checked = calibration.results, predictive.results
    floor = _floor(read, experiment, judged_on)
    coverage, passes = bool(read["passes"]), bool(checked["passes"])
    return {"name": name, "sha256": digest, "calibration": calibration.id, "predictive": predictive.id,
            "coverage_holds": coverage, "least_coverage": _least(read), "floor": floor,
            "flagged": int(checked["flagged"]), "predictive_read": int(checked["observations"]["read"]),
            "predictive_passes": passes, "passes": coverage and passes and floor["holds"] is not False}


def _too_long(time_scale: dict, learned: bool) -> str:
    """Why the narrowing of ``time_scale`` (``_time_scale``'s) is not the calibration's own where the bar on having
    learned something is judged (``learned``), and at any other design that it reads low there."""
    kept, narrowing = 1.0 - time_scale["drawn_again"], time_scale["narrowing"]
    own = "" if narrowing is None else f", {narrowing * kept:.3f},"
    return (f" (these recordings are too long for {100 * time_scale['drawn_again']:.3g} % of the range of "
            f"{time_scale['parameter']}, so its narrowing{own} "
            + ("is read against the rest)" if learned else "reads low there, whatever was learned of it)"))


def _said(label: str, entry: dict) -> str:
    least, floor = entry["least_coverage"], entry["floor"]
    coverage = ("its coverage holds" if entry["coverage_holds"] else "its coverage does not hold") + (
        "" if least["coverage"] is None else
        f" (least at {LEAST_LEVEL:g}: {least['parameter']}, {least['coverage']:.3f} against its line "
        f"{least['line']:.3f})")
    predictive = ("its predictive check passes" if entry["predictive_passes"] else "its predictive check fails") + (
        f" ({entry['flagged']:,} of {entry['predictive_read']:,} observations flagged)")
    reading = "-" if floor["spread"] is None else f"{floor['spread']:.3f}"
    best, held = floor["best"], "held" if floor["holds"] else "not held"
    time_scale, learned = floor["time_scale"], floor["rule"] == check_sets.LEARNED
    if not floor["judged"]:
        judged = f"the floor {reading}, not judged"
    elif floor["rule"] == check_sets.MEASURED:
        judged = f"the floor {reading} against its bar {floor['bar']:g}, {held}"
    else:
        of = ("its range's spread" if time_scale is None or best["parameter"] != time_scale["parameter"] else
              "the spread of the range these recordings leave it")
        elsewhere = floor["measured_elsewhere"]
        but = f"of the parameters but {' and '.join(floor['left_out'])}, " if floor["left_out"] else ""
        judged = (("no bar was measured for this model, which" if elsewhere is None else
                   f"the bar of {elsewhere['bar']:g} was measured on two spontaneous recordings of "
                   f"{elsewhere['seconds']:g} s, which this posterior's are not, so it")
                  + " must have learned something: "
                  + ("no parameter's narrowing can be read" if best["parameter"] is None else
                     f"{but}{best['parameter']} narrowed most, to {best['narrowing']:.3f} of {of}")
                  + f", against {floor['bar']:g}, {held}")
    if time_scale is not None:
        judged += _too_long(time_scale, learned)
    subset = f" with {', '.join(entry['variables'])}" if "variables" in entry else ""
    return (f"[sets] the pass rule of the posterior '{label}' at the design '{entry['name']}'{subset}: {coverage}; "
            f"{predictive}; {judged}: " + ("passes." if entry["passes"] else "fails."))


def _decided(experiment, subsets: list) -> dict:
    """The entry of a design of a posterior of several variables, read from ``experiment``, its subsets' entries
    ``subsets`` in their order (the module's account): the fields of the subset that decides it, the first that fails,
    else the whole set's; the experiment; and every subset's entry."""
    deciding = next((one for one in subsets if not one["passes"]), subsets[0])
    return {**deciding, "experiment": experiment.name, "subsets": subsets,
            "passes": all(one["passes"] for one in subsets)}


def _same(record: dict, experiment, earlier: dict) -> dict:
    """The entry of a design written ``record``, whose recordings are those of the design whose entry is ``earlier``:
    what was read there, under this design's own name and text."""
    own = {key: record[key] for key in ("name", "sha256")}
    entry = {**earlier, **record, "same_as": earlier["name"]}
    if "subsets" in earlier:
        entry.update(experiment=experiment.name, subsets=[{**one, **own} for one in earlier["subsets"]])
    return entry


@public_entry
def pass_rule_sets(cfg, posterior, *, design: "str | None" = None, observations: int = CALIBRATION_OBSERVATIONS,
                   n_samples: int = CALIBRATION_DRAWS, predictive_observations: int = PREDICTIVE_OBSERVATIONS,
                   seed: "int | None" = None, device="cuda", name: str = "", note: str = "", store=None,
                   if_name_taken: str = "refuse"):
    """The pass rule of the set posterior ``posterior`` (a ``LoadedSetPosterior``) (the module's account): at every
    design of it, or at ``design`` alone (``read_design``), and with each subset of its variables its training drew (a
    narrowed posterior's round's alone), a
    calibration of ``observations`` observations of ``n_samples`` draws each and
    a predictive check of ``predictive_observations`` observations, simulated on the card ``device`` from the seed
    ``seed`` (one drawn and recorded when None), each written as its own record under ``note``. The rule's record is
    written to ``store`` (the process's store when None) under ``name``, with ``note`` (``if_name_taken`` says what is
    done with a name another diagnostic takes meanwhile), and read back.

    Refused before either check runs: a number of observations, of draws or of predictive observations below 1, each
    under its own key; a device that is not a card, under the device; a seed out of its range; a name that is taken; a
    design that is none of the rule's, any design named for a narrowed posterior, a design the posterior cannot be
    checked at or that cannot be written as its file, under the design, and a model that is not one of one's own, under
    the model; a prior the posterior was trained from that cannot be read, under the
    posterior; and no card available, under the device."""
    store = resolve_store(store)
    count = require_at_least("observations", observations, 1)
    n = require_at_least("n_samples", n_samples, 1)
    predictive_count = require_at_least("predictive_observations", predictive_observations, 1)
    card = named_device(device)
    if card.type != "cuda":
        raise Refusal(f"The pass rule of a set posterior simulates its checks on the card alone; got the device "
                      f"{device!r}.", field="device")
    drawn_seed = seed is None
    seed = rng.require_seed(random.randrange(2 ** 31) if drawn_seed else seed)
    store.assert_name_free("diagnostic", name)
    check_if_name_taken(if_name_taken)
    cfg = cfg.at_frame_interval(posterior.experiment.frame_interval)
    amortized = set_inference.narrowed_region(posterior) is None
    designs = _designs(cfg, posterior, design)
    judged_on = _judged_on(cfg, posterior, designs) if amortized else None
    trained = replace(posterior.experiment, family=posterior.family)
    never_driven = check_sets.never_driven(trained) if amortized else ()
    label = posterior.name or posterior.id
    reference = posterior.manifest.parents.get("prior")
    try:
        prior = set_records.load_training_prior(store, cfg, reference)
    except Refusal as error:
        raise Refusal(f"The posterior '{label}' was trained from the prior {reference!r}, which cannot be read: "
                      f"{str(error).rstrip('.')}.", field="posterior") from None
    if not torch.cuda.is_available():
        raise Refusal("No card is available to this process, and the pass rule of a set posterior simulates its "
                      "checks on the card.", field="device")
    names = [one for one, _experiment, _record in designs]
    subsets = set_inference.subsets_read(posterior)
    several = len(posterior.experiment.channels) > 1
    log.info(f"[sets] the pass rule of the posterior '{label}' at the design" + ("s " if len(names) > 1 else " ")
             + ", ".join(f"'{one}'" for one in names)
             + (" with each subset of its variables its training drew, " + "; ".join(", ".join(one) for one in subsets)
                if several else "")
             + f": a calibration of {count:,} observations of {n:,} draws each and a predictive check of "
             f"{predictive_count:,} observations at each, seed {seed}" + (" (drawn)." if drawn_seed else "."))
    entries, parents = [], {"posterior": posterior.id, "prior": prior.id}
    checked = []
    for at_design, experiment, record in designs:
        earlier = next((entry for entry, theirs in checked if check_sets.equal(experiment, theirs)), None)
        if earlier is not None:
            entries.append(_same(record, experiment, earlier))
            log.info(f"[sets] the design '{at_design}' holds the recordings of the design '{earlier['name']}', under "
                     f"the same drives, so it is not checked again: it {'passes' if earlier['passes'] else 'fails'} "
                     "with it.")
            continue
        read = []
        for subset in subsets:
            at = f"the design '{at_design}'" + (f" with {', '.join(subset)}" if several else "")
            calibration = set_calibration.calibrate_sets(cfg, posterior, experiment, variables=subset,
                                                         observations=count, n_samples=n, seed=seed, device=device,
                                                         note=note, store=store)
            log.info(f"[sets] the calibration at {at} is written as calibration {calibration.id}.")
            predictive = set_predictive.predictive_check_sets(cfg, posterior, design=experiment, variables=subset,
                                                              observations=predictive_count, seed=seed,
                                                              device=device, note=note, store=store)
            log.info(f"[sets] the predictive check at {at} is written as calibration {predictive.id}.")
            entry = _entry(at_design, record["sha256"], calibration, predictive, experiment, judged_on)
            if several:
                entry["variables"] = list(subset)
            log.info(_said(label, entry))
            read.append(entry)
            parents[parent_key("calibration", at_design, subset)] = calibration.id
            parents[parent_key("predictive", at_design, subset)] = predictive.id
        entries.append({**(_decided(experiment, read) if several else read[0]), "text": record["text"],
                        "same_as": None})
        checked.append((entries[-1], experiment))
    every = design is None
    passes = all(entry["passes"] for entry in entries) if every else None
    full_size = (count, n, predictive_count) == (CALIBRATION_OBSERVATIONS, CALIBRATION_DRAWS, PREDICTIVE_OBSERVATIONS)
    log.info(f"[sets] the pass rule of the posterior '{label}': "
             + (("passes" if passes else "fails") + (" at its design." if len(entries) == 1 else " at its designs.")
                if every else f"not stated, the design '{names[0]}' checked alone.")
             + ("" if full_size else " Read below the checks' full sizes, it is a reading, not a verdict.")
             + ("" if check_sets.draws_a_drive(trained) else
                " It was never checked on driven recordings: the ranges the posterior was trained over hold none.")
             + (f" It was never checked on recordings driven on {' or '.join(never_driven)}, which it was trained on."
                if never_driven else ""))
    settings = {"designs": names, "observations": count, "n_samples": n, "predictive_observations": predictive_count,
                "seed": seed}
    results = _plain({"mode": "sets", "what": WHAT, "full_size": full_size, "seed": seed,
                                "designs": entries, "passes": passes, "never_driven": list(never_driven)})
    if not amortized:
        results["accepted"] = set_inference.accepted_of(posterior)
    cfg = cfg.keeping(*(experiment for _name, experiment, _record in designs), *(judged_on or ()))
    with store.create("diagnostic", cfg, name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.atomic_write_text(w.payload("results.json"), json.dumps(results, indent=2, allow_nan=False))
        w.parents = parents
        w.config.update(settings)
        w.body = {"diagnostic": "sets", "variant": VARIANT, "settings": settings, "results": results}
    return store.load_diagnostic(w.id)


def _plain(value):
    """``value`` with every number that is not finite read as None, as a record carries it."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
