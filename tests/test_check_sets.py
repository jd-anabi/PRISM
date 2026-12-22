"""The three sets of recordings a trained posterior is checked on, made from the experiment it was trained for
(core/SBI/check_sets.py), where they are read from, how the pass rule, the records and the pages use them, and the bar
on narrowing a posterior is held to there.

WHAT THESE LOCK DOWN.
    * The sets made from the hair bundle's own experiment, of one variable and of two, are the three files written for
      it by hand, recording for recording, its tones to four figures.
    * A set made from any ranges lies inside them: the check of a design never refuses it, and it can be written as a
      file and read back. Ranges that hold no such set give the nearest they hold, and its sentence says what it is.
    * A file is read as the set only when it records the same variables over the same ranges at the same frame interval;
      otherwise the set is made. An experiment of any other name is read as it always was.
    * The pass rule checks a set equal to an earlier one once, and its entry names the earlier one.
    * 0.69 is judged where it was measured: tier-1's twelve parameters at two spontaneous recordings of 10 s. Any other
      posterior is held to having learned something at its own experiment's recordings.
    * Each record that names a set keeps the set's whole text, and a record that holds none of what this added reads as
      it did.
    * A posterior that confirms a claim is read at the report's own set.

The files written by hand are read where they stand, through ``_by_hand`` alone, and never written.
"""
import json
import math
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import config, experiments
from core.experiments import Box, Choice, Family, Fixed, Recording
from core.refusals import Refusal
from core.SBI import check_sets, set_calibration, set_pass_rule, set_report
from tests import test_artifact_store as legs
from tests.test_checks import _checks_of_a_set_posterior
from tests.test_set_pass_rule import _SMALL, _Checks, _entry, cfg, held, models, two  # noqa: F401 -- its fixtures

_NAME = "HAIRBUNDLEGATINGSPRING3D"
#: Where the hair bundle's experiments written by hand stand: the one place these tests read them from.
_WRITTEN = config.experiments_folder(_NAME)


def _by_hand(name: str) -> experiments.Experiment:
    """The hair bundle's experiment ``name``, its file read where it stands."""
    return experiments.read_experiment(_WRITTEN / f"{name}.json")


def _trained_for(posterior, experiment):
    """``posterior`` read as one trained for ``experiment``, over that experiment's ranges."""
    return replace(posterior, experiment=experiment, family=experiment.family)


def _folder(tmp_path, monkeypatch) -> Path:
    """The model's folder of experiments, empty, in a place of the test's own."""
    folder = tmp_path / _NAME / "experiments"
    folder.mkdir(parents=True)
    monkeypatch.setattr(config, "experiments_folder", lambda _model: folder)
    return folder


def _save(folder: Path, experiment, name: "str | None" = None) -> Path:
    path = folder / f"{name or experiment.name}.json"
    path.write_text(experiments.experiment_text(experiment), encoding="utf-8")
    return path


def _counts(experiment) -> tuple:
    """The spontaneous recordings of ``experiment``, and those of each of its drives in the drives' order."""
    of = [one.condition for one in experiment.recordings]
    return of.count(None), tuple(of.count(one.name) for one in experiment.conditions)


# ── the sets ─────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("ending", ["", "-two"], ids=["one variable", "two variables"])
def test_the_sets_made_from_development_are_todays_three_files(ending):
    """Made from the development experiment, of x alone and of x and p, each set holds the conditions and the recordings
    of the file written for it by hand, in their order, every tone at the same four figures: two spontaneous recordings
    of 10 s; the experiment's own four; and 32, 8 spontaneous and two at each of 12 tones from 2.26 to 226 Hz at 2 pN.
    Each records the experiment's variables over its ranges at its frame interval, under the set's own name."""
    trained = _by_hand(f"development{ending}")
    assert check_sets.NAMES == ("spontaneous-pair", "bench", "largest") == set_pass_rule.DESIGNS
    for name in check_sets.NAMES:
        written, made = _by_hand(f"{name}{ending}"), check_sets.made(name, trained)
        assert made.recordings == written.recordings, name
        assert made.conditions == written.conditions, name
        assert (made.name, made.model, made.frame_interval) == (name, trained.model, trained.frame_interval)
        assert (made.channels, made.family) == (trained.channels, trained.family)
        assert check_sets.equal(made, written) and made.about, name
    assert not check_sets.equal(check_sets.made("bench", trained), check_sets.made("largest", trained))
    with pytest.raises(ValueError, match="development"):
        check_sets.made("development", trained)


def _box(draw: random.Random, lo: float, hi: float, *, fixed: float = 0.15):
    """A range inside ``lo`` to ``hi``, both above 0, on either scale, or one value fixed."""
    one, other = sorted(math.exp(draw.uniform(math.log(lo), math.log(hi))) for _ in range(2))
    return Fixed(one) if draw.random() < fixed or one == other else Box(one, other, draw.choice(("log", "linear")))


def _count(draw: random.Random, lo: int, hi: int) -> tuple:
    return tuple(sorted(draw.randint(lo, hi) for _ in range(2)))


def _ranges(draw: random.Random, interval: float) -> Family:
    """Ranges a training could draw sets of recordings from, drawn at random: any kinds of drive on one or two inputs,
    any counts that some set satisfies, lengths that hold a whole number of frames."""
    while True:
        spontaneous, repeats = _count(draw, 0, 6), _count(draw, 1, 4)
        conditions = draw.choice(((0, 0), (0, draw.randint(1, 7)), (0, draw.randint(1, 7)), _count(draw, 1, 7)))
        recordings = _count(draw, 1, 24) if draw.random() < 0.8 else (1, draw.randint(1, 2))
        if any(spontaneous[0] + count * repeats[0] <= recordings[1]
               and spontaneous[1] + count * repeats[1] >= recordings[0]
               for count in range(conditions[0], conditions[1] + 1)):
            break
    frames = _count(draw, 600, 60000)
    length = (Fixed(frames[0] * interval) if frames[0] == frames[1] or draw.random() < 0.15 else
              Box(frames[0] * interval - draw.random() * interval * 0.4, frames[1] * interval
                  + draw.random() * interval * 0.4, draw.choice(("log", "linear"))))
    kinds = draw.sample(list(experiments.SETTINGS), draw.randint(1, len(experiments.SETTINGS)))
    kinds = [kind for kind in experiments.SETTINGS if kind in kinds]
    boxes = {}
    longest = length.value if isinstance(length, Fixed) else length.hi
    shortest = length.value if isinstance(length, Fixed) else length.lo
    for kind in kinds:
        boxes[kind] = {"amp": _box(draw, 1e-13, 1e-11), "freq": _box(draw, 0.5, 300.0),
                       "phase": draw.choice((Fixed(0.0), Box(0.0, 6.0, "linear"), Box(1.0, 2.0, "linear"))),
                       "offset": draw.choice((Fixed(0.0), Box(-1e-12, 1e-12, "linear"), Fixed(2e-13))),
                       "onset": draw.choice((Fixed(0.0), Box(0.1 * shortest, 0.5 * shortest, "linear"))),
                       "tau": Box(longest / 40, longest, "log"),
                       "sign": draw.choice((Choice((1, -1)), Fixed(-1), Fixed(1)))}
        kept = (*experiments.SETTINGS[kind], *(("sign",) if kind == "exponential" else ()))
        boxes[kind] = {setting: boxes[kind][setting] for setting in kept}
    if conditions[1] == 0 and draw.random() < 0.5:
        kinds, boxes = [], {}
    return Family(spontaneous=spontaneous, conditions=conditions, repeats=repeats, components=_count(draw, 1, 3),
                  recordings=recordings, kinds=dict.fromkeys(kinds, 1.0), entry_points=("F",) if kinds else (),
                  boxes=boxes, length=length, keep={"x": 1.0})


def test_every_made_set_lies_inside_its_ranges(cfg):  # noqa: F811
    """Over 200 ranges drawn at a fixed seed, each with a usual set of its own that lies inside them or, as often, was
    typed for other ranges, every one of the three sets is taken by the check of a design, with no refusal, and can be
    written as a file and read back. The largest holds the most spontaneous recordings that leave room for a drive, the
    most drives beside them, and each as many times as fits, wherever that is a set the ranges draw; its recordings are
    the longest of the three sets'."""
    draw = random.Random(20261222)
    seen = {"undriven": 0, "always driven": 0, "one recording": 0, "changed": 0, "the rule's own": 0}
    development = _by_hand("development")
    before = replace(development, family=_ranges(draw, 0.001))
    for at in range(200):
        interval = draw.choice((0.000416667, 0.001, 0.0002))
        family = _ranges(draw, interval)
        ranges = replace(development, name=f"typed_{at}", frame_interval=interval, family=family)
        usual = check_sets.made(draw.choice(check_sets.NAMES), draw.choice((ranges, before)))
        trained = replace(ranges, conditions=usual.conditions, recordings=usual.recordings)
        before = ranges
        posterior = SimpleNamespace(id="p", name="p", region=None, experiment=trained, family=family,
                                    encoder=SimpleNamespace(learned=False))
        sets = {name: check_sets.made(name, trained) for name in check_sets.NAMES}
        for name, one in sets.items():
            set_calibration.design_of(cfg.at_frame_interval(interval), posterior, one)
            assert experiments.experiment_text(one) and one.about, (at, name)
        most, drives = family.recordings[1], family.conditions[1]
        quiet = min(family.spontaneous[1], most - (family.repeats[0] if drives else 0))
        drives = min(drives, (most - quiet) // family.repeats[0])
        times = min(family.repeats[1], (most - quiet) // drives) if drives else 0
        if (quiet >= family.spontaneous[0] and drives >= family.conditions[0]
                and quiet + drives * times >= family.recordings[0]):
            assert _counts(sets["largest"]) == (quiet, (times,) * drives), (at, family)
            seen["the rule's own"] += 1
        longest = {round(one.length / interval) for one in sets["largest"].recordings}
        assert len(longest) == 1 and min(longest) >= max(
            round(one.length / interval) for held_ in sets.values() for one in held_.recordings), at
        seen["undriven"] += not sets["largest"].conditions
        seen["always driven"] += bool(sets["spontaneous-pair"].conditions)
        seen["one recording"] += len(sets["spontaneous-pair"].recordings) == 1
        seen["changed"] += not check_sets.equal(sets["bench"], trained)
    assert min(seen.values()) >= 5, seen


def test_ranges_that_hold_no_pair_give_the_nearest_set_and_say_what_it_is():
    """Two spontaneous recordings are the pair wherever the ranges hold them. One recording at most gives one; always a
    drive gives two spontaneous recordings with the fewest driven beside them; no spontaneous recording gives two under
    one drive. The set's sentence says what it holds, and that it is the nearest. The usual set typed before its ranges
    were narrowed is brought inside them, and says so."""
    trained = _by_hand("development")

    def over(**ranges):
        return replace(trained, family=replace(trained.family, **ranges))

    pair = check_sets.made("spontaneous-pair", trained)
    assert _counts(pair) == (2, ()) and pair.about == "Two spontaneous recordings of 10 s."
    one = check_sets.made("spontaneous-pair", over(recordings=(1, 1)))
    assert _counts(one) == (1, ()) and one.about == (
        "The nearest the experiment's ranges hold to two spontaneous recordings: 1 spontaneous recording of 10 s.")
    driven = check_sets.made("spontaneous-pair", over(conditions=(1, 12)))
    assert _counts(driven) == (2, (1,)) and driven.conditions == trained.conditions
    assert driven.about == ("The nearest the experiment's ranges hold to two spontaneous recordings: 3 recordings of "
                            "10 s, 2 spontaneous and 1 driven.")
    never_quiet = check_sets.made("spontaneous-pair", over(spontaneous=(0, 0), conditions=(1, 12)))
    assert _counts(never_quiet) == (0, (2,)) and never_quiet.about.endswith(": 2 driven recordings of 10 s.")
    usual = check_sets.made("bench", trained)
    assert usual.about == "The experiment's own recordings: 4 recordings of 10 s, 2 spontaneous and 2 driven."
    shorter = check_sets.made("bench", over(length=Box(1.0, 5.0, "log"), repeats=(1, 1)))
    assert _counts(shorter) == (2, (1,)) and {one.length for one in shorter.recordings} == {5.0}
    assert shorter.about == ("The experiment's own recordings, brought inside its ranges: 3 recordings of 5 s, 2 "
                             "spontaneous and 1 driven.")
    assert {one.length for one in check_sets.made("spontaneous-pair", over(length=Box(1.0, 5.0, "log"))).recordings
            } == {5.0}
    largest = check_sets.made("largest", trained)
    assert largest.about == ("The largest set the experiment's ranges hold: 32 recordings of 10 s, 8 spontaneous and "
                             "24 driven, under 12 drives.")
    quiet = check_sets.made("largest", over(conditions=(0, 0)))
    assert _counts(quiet) == (8, ()) and quiet.about.endswith(": 8 spontaneous recordings of 10 s.")
    with pytest.raises(Refusal) as refused:                      # five always drawn, and at most four in all
        check_sets.made("largest", over(spontaneous=(5, 8), recordings=(1, 4)))
    assert refused.value.field == "experiment" and "hold no set" in str(refused.value)


def test_the_largest_set_makes_room_for_a_drive_and_spreads_its_tones():
    """Ranges that draw as many spontaneous recordings as they hold in all still give a driven recording, one
    spontaneous fewer. The tones run over the whole range of the frequency, evenly on a log scale, on the model's inputs
    in turn, at the usual set's amplitude, or at the middle of its range where the usual set has no drive; one tone
    alone stands at the middle of the range."""
    trained = _by_hand("development")
    crowded = replace(trained.family, spontaneous=(0, 8), recordings=(1, 8), conditions=(0, 3))
    one = check_sets.made("largest", replace(trained, family=crowded))
    assert _counts(one) == (7, (1,))
    assert one.conditions[0].components[0].settings["freq"] == float(f"{math.sqrt(2.26 * 226):.4g}")
    both = replace(trained.family, entry_points=("F", "G"), conditions=(0, 4), recordings=(1, 12))
    quiet = replace(trained, family=both, conditions=(), recordings=trained.recordings[:2])
    made = check_sets.made("largest", quiet)
    assert _counts(made) == (8, (1, 1, 1, 1))
    tones = [one.components[0] for one in made.conditions]
    assert [one.entry_point for one in tones] == ["F", "G", "F", "G"]
    assert [one.settings["freq"] for one in tones] == [2.26, 10.49, 48.69, 226.0]
    assert {one.settings["amp"] for one in tones} == {float(f"{math.sqrt(1e-13 * 6e-12):.4g}")}


def test_two_sets_are_equal_when_their_recordings_and_drives_are():
    """Two sets are the same set whatever their names, their drives' names and the order they are written in; not when a
    recording is longer, a drive's setting another, or a recording more."""
    trained = _by_hand("development")
    (tone,) = trained.conditions
    renamed = replace(trained, name="other", about="", conditions=(replace(tone, name="again"),),
                      recordings=(Recording("again", 10.0), Recording(None, 10.0), Recording("again", 10.0),
                                  Recording(None, 10.0)))
    assert check_sets.equal(trained, renamed) and check_sets.equal(renamed, trained)
    longer = replace(trained, recordings=(*trained.recordings[:3], replace(trained.recordings[3], length=9.0)))
    louder = replace(trained, conditions=(replace(tone, components=(
        replace(tone.components[0], settings={**tone.components[0].settings, "amp": 3e-12}),)),))
    fewer = replace(trained, recordings=trained.recordings[:3])
    for other in (longer, louder, fewer):
        assert not check_sets.equal(trained, other) and not check_sets.equal(other, trained)


def test_the_sets_are_made_without_torch():
    """The module and the sets it makes load no torch, so that a page can show them while ranges are typed."""
    script = ("import sys\nfrom core import experiments\nfrom core.SBI import check_sets\n"
              "trained = experiments.read_experiment(sys.argv[1])\n"
              "[check_sets.made(name, trained) for name in check_sets.NAMES]\n"
              "assert 'torch' not in sys.modules\n")
    done = subprocess.run([sys.executable, "-c", script, str(_WRITTEN / "development.json")], capture_output=True,
                          text=True, timeout=120, cwd=Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr


# ── where a set is read from ─────────────────────────────────────────────────────────────────────────────────────────
def test_a_file_over_other_ranges_is_not_read_as_the_set(cfg, held, tmp_path, monkeypatch, caplog):  # noqa: F811
    """A file named for a set, or after it, is not read as the set when its ranges, its frame interval or its variables
    are not those the posterior was trained for, when it cannot be read, or when two of them could be: the set is then
    made from the posterior's own experiment. An unreadable file is named in a warning. An experiment of any other name
    is read by its variables alone, as it always was, and refused under the design when it cannot be."""
    folder = _folder(tmp_path, monkeypatch)
    trained = _by_hand("development")
    written = replace(_by_hand("bench"), recordings=_by_hand("bench").recordings[1:])     # told from the made one
    made = check_sets.made("bench", trained)
    family = written.family
    others = {
        "a longer recording": replace(written, family=replace(family, length=Box(1.0, 20.0, "log"))),
        "one drive fewer": replace(written, family=replace(family, conditions=(0, 11))),
        "a wider frequency": replace(written, family=replace(family, boxes={"sin": {
            **family.boxes["sin"], "freq": Box(2.0, 226.0, "log")}})),
        "another interval": replace(written, frame_interval=0.0005),
        "another scale": replace(written, channels=(replace(written.channels[0], offset=1.0),))}
    for why, other in others.items():
        _save(folder, other, "bench")
        assert set_pass_rule.read_design(cfg, held.posterior, "bench") == made, why
        (folder / "bench.json").rename(folder / "bench-other.json")
        assert set_pass_rule.read_design(cfg, held.posterior, "bench") == made, why
        (folder / "bench-other.json").unlink()
    (folder / "bench.json").write_text("{ no experiment", encoding="utf-8")
    caplog.clear()
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == made
    assert any("bench.json" in one.getMessage() for one in caplog.records if one.levelname == "WARNING")
    (folder / "bench.json").unlink()
    _save(folder, written, "bench-a")
    _save(folder, written, "bench-b")
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == made
    _save(folder, others["a longer recording"], "elsewhere")
    assert set_pass_rule.read_design(cfg, held.posterior, "elsewhere").family.length.hi == 20.0
    with pytest.raises(Refusal) as refused:
        set_pass_rule.read_design(cfg, held.posterior, "nowhere")
    assert refused.value.field == "design"


def test_a_file_over_the_same_is(cfg, held, two, tmp_path, monkeypatch):  # noqa: F811
    """A file named for a set, or the one named after it, that records the posterior's variables over its ranges at its
    frame interval is read as the set, whatever recordings it holds: the hair bundle's own files, for a posterior of one
    variable and of two. How often each kind of drive and each variable is drawn is no part of the ranges, and an
    interval typed to six digits is the interval."""
    for posterior, ending in ((held.posterior, ""), (two.posterior, "-two")):
        for name in check_sets.NAMES:
            assert set_pass_rule.read_design(cfg, posterior, name) == _by_hand(f"{name}{ending}"), (name, ending)
    folder = _folder(tmp_path, monkeypatch)
    fewer = replace(_by_hand("bench"), recordings=_by_hand("bench").recordings[1:])
    _save(folder, fewer, "bench")
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == fewer
    (folder / "bench.json").rename(folder / "bench-mine.json")
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == replace(fewer, name="bench-mine")
    kept = replace(_by_hand("bench-two"), family=replace(two.posterior.family, keep={"x": 1.0, "p": 0.25}))
    _save(folder, kept, "bench-two")
    assert set_pass_rule.read_design(cfg, two.posterior, "bench") == kept
    interval = 1 / 2400
    trained = replace(_by_hand("development"), frame_interval=interval)
    typed = replace(fewer, frame_interval=0.000416667, recordings=tuple(
        replace(one, length=24000 * 0.000416667) for one in fewer.recordings),
        family=replace(fewer.family, length=Box(1.0, 10.1, "log")))
    trained = replace(trained, family=typed.family)
    _save(folder, typed, "largest")
    read = set_pass_rule.read_design(cfg, _trained_for(held.posterior, trained), "largest")
    assert read == replace(typed, name="largest")
    set_calibration.design_of(cfg.at_frame_interval(interval), _trained_for(held.posterior, trained), read)


# ── the pass rule at the sets ────────────────────────────────────────────────────────────────────────────────────────
class _Narrowed(_Checks):
    """The two checks standing in, each parameter's narrowing read from ``narrowing``, by its name (``usual`` for one
    not named)."""

    def __init__(self, held_, *, narrowing=None, usual=0.5, **tables):
        super().__init__(held_, **tables)
        self.narrowing, self.usual = dict(narrowing or {}), usual

    def calibrate(self, cfg_, posterior, design, **kwargs):
        loaded = super().calibrate(cfg_, posterior, design, **kwargs)
        for parameter in loaded.results["parameters"]:
            parameter["narrowing"] = self.narrowing.get(parameter["name"], self.usual)
        return loaded


def _quiet(length: float = 10.0, *, spontaneous=(1, 8)) -> experiments.Experiment:
    """The hair bundle's experiment never driven: two spontaneous recordings of ``length`` seconds, and ranges that draw
    ``spontaneous`` of them."""
    trained = _by_hand("development")
    family = replace(trained.family, conditions=(0, 0), spontaneous=spontaneous, kinds={}, entry_points=(), boxes={},
                     recordings=(1, spontaneous[1]))
    return replace(trained, conditions=(), recordings=(Recording(None, length),) * 2, family=family)


def test_a_set_equal_to_an_earlier_one_is_checked_once(cfg, held, tmp_path, monkeypatch, caplog):  # noqa: F811
    """A posterior trained for two spontaneous recordings: its usual set is the pair, so the rule runs one calibration
    and one predictive check there, and holds two entries, the second naming the first and holding its numbers, its
    verdict and its records. The third, the largest, is checked on its own; where the ranges draw two recordings at most
    it is the pair too. The usual set alone is checked itself, and names none; a failure passes to the set equal to
    it."""
    _folder(tmp_path, monkeypatch)
    posterior = _trained_for(held.posterior, _quiet())
    checks = _Checks(held).install(monkeypatch)
    caplog.set_level("INFO", logger="core")
    rule = set_pass_rule.pass_rule_sets(cfg, posterior, store=held.store, **_SMALL)
    assert [(check, design.name) for check, design, _kwargs in checks.calls] == [
        (check, name) for name in ("spontaneous-pair", "largest") for check in ("calibration", "predictive")]
    pair, bench, largest = (_entry(rule, name) for name in check_sets.NAMES)
    assert (pair["same_as"], bench["same_as"], largest["same_as"]) == (None, "spontaneous-pair", None)
    own = ("name", "sha256", "text", "same_as")
    assert {key: value for key, value in bench.items() if key not in own} == {
        key: value for key, value in pair.items() if key not in own}
    assert bench["sha256"] != pair["sha256"] and json.loads(bench["text"])["about"] != json.loads(pair["text"])["about"]
    assert rule.results["passes"] is True and rule.results["full_size"] is False
    assert set(rule.manifest.parents) == {"posterior", "prior", "calibration_spontaneous-pair",
                                          "predictive_spontaneous-pair", "calibration_largest", "predictive_largest"}
    said = [one.getMessage() for one in caplog.records]
    assert any("'bench'" in one and "'spontaneous-pair'" in one and "not checked again" in one for one in said), said
    alone = _trained_for(held.posterior, _quiet(spontaneous=(1, 2)))
    checks = _Checks(held, failing={"spontaneous-pair": "lam"}).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, alone, store=held.store, **_SMALL)
    assert [check for check, _design, _kwargs in checks.calls] == ["calibration", "predictive"]
    assert [entry["same_as"] for entry in rule.results["designs"]] == [None, "spontaneous-pair", "spontaneous-pair"]
    assert [entry["passes"] for entry in rule.results["designs"]] == [False] * 3 and rule.results["passes"] is False
    checks = _Checks(held).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, posterior, design="bench", store=held.store, **_SMALL)
    assert [design.name for _check, design, _kwargs in checks.calls] == ["bench", "bench"]
    assert _entry(rule, "bench")["same_as"] is None


def test_the_measured_bar_is_judged_where_it_was_measured(cfg, held, tmp_path, monkeypatch):  # noqa: F811
    """0.69 is judged on tier-1's twelve parameters at two spontaneous recordings of 10 s, and says it was the bar
    measured. At a pair of 5 s it is not: that posterior must have learned something at its own experiment's recordings,
    as must one of eleven of the parameters, and the pair says where its bar is judged."""
    _folder(tmp_path, monkeypatch)
    _Checks(held, spread={"spontaneous-pair": 0.69, "bench": 0.9}).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
    pair, bench, largest = (_entry(rule, name)["floor"] for name in check_sets.NAMES)
    assert (pair["judged"], pair["rule"], pair["bar"], pair["holds"]) == (True, "measured", 0.69, True)
    assert [(one["judged"], one["rule"], one["holds"], one["judged_at"]) for one in (bench, largest)] == [
        (False, None, None, "spontaneous-pair")] * 2
    assert pair["best"] == {"parameter": next(iter(cfg.params_dict)), "narrowing": 0.5} == bench["best"]
    trained = _by_hand("development")
    short = replace(trained, recordings=tuple(replace(one, length=5.0) for one in trained.recordings))
    eleven = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    for experiment, names in ((short, None), (trained, eleven)):
        _Narrowed(held, names=names, spread={"spontaneous-pair": 0.5}).install(monkeypatch)
        rule = set_pass_rule.pass_rule_sets(cfg, _trained_for(held.posterior, experiment), store=held.store, **_SMALL)
        pair, bench, largest = (_entry(rule, name)["floor"] for name in check_sets.NAMES)
        assert (pair["judged"], pair["rule"], pair["holds"], pair["judged_at"]) == (False, None, None, "bench"), names
        assert (bench["judged"], bench["rule"], bench["bar"], bench["holds"]) == (True, "learned", 0.9, True), names
        assert (largest["judged"], largest["rule"], largest["holds"]) == (False, None, None), names
        assert set_pass_rule.LEARNED_BAR == 0.9 and set_pass_rule.FLOOR_BAR == 0.69


def test_the_learning_bar_reads_the_parameter_that_narrowed_most(cfg, held, tmp_path, monkeypatch,  # noqa: F811
                                                                 caplog):
    """A model 0.69 was not measured on, whose every parameter's answers are 0.95 as wide as its range, has learned
    nothing: its usual set fails, though its coverage holds and its predictive check passes, and so does the rule. One
    parameter at 0.6 passes, one at 0.9 too, and the average, still over 0.69, does not count. The set is judged where
    it is checked, alone or as the pair it equals; and the log says which bar it was held to."""
    _folder(tmp_path, monkeypatch)
    others = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    cases = (({}, False), ({"beta": 0.6}, True), ({"beta": 0.9}, True), ({"beta": 0.9001}, False),
             ({"beta": None, "k": 0.7}, True), (dict.fromkeys(others), False))
    caplog.set_level("INFO", logger="core")
    for narrowing, holds in cases:
        _Narrowed(held, names=others, narrowing=narrowing, usual=0.95, spread={"bench": 0.93}).install(monkeypatch)
        for design in ("bench", None):
            caplog.clear()
            rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, design=design, store=held.store, **_SMALL)
            entry = _entry(rule, "bench")
            floor = entry["floor"]
            assert (floor["rule"], floor["bar"], floor["holds"]) == ("learned", 0.9, holds), (narrowing, floor)
            assert entry["coverage_holds"] and entry["predictive_passes"] and entry["passes"] is holds
            assert rule.results["passes"] is (None if design else holds)
            read = {name: value for name, value in {**dict.fromkeys(others, 0.95), **narrowing}.items()
                    if value is not None}
            best = min(read, key=read.get) if read else None
            assert floor["best"] == {"parameter": best, "narrowing": read.get(best)}, (narrowing, floor)
            assert any("must have learned something" in one.getMessage() for one in caplog.records)
    # never driven: the usual set is the pair, and the bar is judged there, at the earlier of the two
    _Narrowed(held, names=others, usual=0.95).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, _trained_for(held.posterior, _quiet()), store=held.store, **_SMALL)
    pair, bench, largest = (_entry(rule, name) for name in check_sets.NAMES)
    assert (pair["floor"]["rule"], pair["passes"], bench["passes"], largest["passes"]) == ("learned", False, False,
                                                                                           True)
    assert bench["same_as"] == "spontaneous-pair" and largest["floor"]["judged_at"] == "spontaneous-pair"


# ── the pages ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_record_made_before_reads_as_it_did(tmp_path, monkeypatch):
    """A pass rule's record of a build before the sets were made holds no text, no set it is the same as, and no word of
    which bar it was held to: its page and its block say, word for word, what they said."""
    from core.artifacts import default_store
    from tests._fixtures import write_diagnostic

    def entry(name, *, judged, spread, holds):
        return {"name": name, "sha256": "0" * 64, "calibration": "", "predictive": "", "coverage_holds": True,
                "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953, "line": 0.92},
                "floor": {"spread": spread, "temperature": 0.97, "judged": judged, "bar": 0.69, "holds": holds},
                "flagged": 0, "predictive_read": 100, "predictive_passes": True, "passes": holds is not False}

    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (_screen, page, cfg_, prior, posterior):
        write_diagnostic(default_store(), cfg_, diagnostic="sets", variant="pass rule",
                         parents={"posterior": posterior.id, "prior": prior.id},
                         results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1,
                                  "passes": False,
                                  "designs": [entry("spontaneous-pair", judged=True, spread=0.72, holds=False),
                                              entry("bench", judged=False, spread=0.645, holds=None)]})
        page.read_facts()
        said = {}
        for name in ("spontaneous-pair", "bench"):
            block = page.blocks[f"pass_rule:{name}"]
            assert block.about.plain_text() == _by_hand(name).about
            block.name_link.click()
            said[name] = page.design_page.words()
            page.back.click()
        assert "The floor: Failed. 0.720. It is judged here, where it must be at most 0.69." in said["spontaneous-pair"]
        assert ("The floor: Reported. 0.645. It is judged at two spontaneous recordings; here it is reported, not "
                "judged.") in said["bench"]
        assert not any("No bar was measured" in words or "same recordings" in words
                       for each in said.values() for words in each)
        assert _floor_figure(page, "spontaneous-pair") == ("narrowing", "0.720", "over 0.69")
        assert _floor_figure(page, "bench") == ("narrowing, reported: judged at two recordings", "0.645", "")
        assert _floor_figure(page, "largest") == ("judged at two recordings", "", "")


def test_the_page_says_which_bar_a_posterior_was_held_to(tmp_path, monkeypatch):
    """A posterior no bar was measured for, judged at its experiment's own recordings: the design's page says so word
    for word, with the parameter that narrowed most, and gives every parameter's narrowing; its block holds that
    narrowing against 0.9; every other design's says where the bar is judged; the line over the designs says what the
    posterior was held to, passed or failed; and the saved posteriors' column that no bar was measured. A posterior the
    bar was measured for says none of it."""
    from core.artifacts import default_store
    from core.gui import check_lineage, set_readings
    from tests._fixtures import write_diagnostic
    held_to = ("No bar was measured for this model. It must have learned something: at least one parameter's answers "
               "narrower than 0.9 of its range.")

    def entry(name, *, best, rule="learned", judged_at="bench"):
        judged = name == judged_at
        holds = (best <= 0.9 if rule == "learned" else True) if judged else None
        return {"name": name, "sha256": "0" * 64, "text": "{}", "same_as": None, "calibration": "", "predictive": "",
                "coverage_holds": True,
                "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953, "line": 0.92},
                "floor": {"spread": 0.64, "temperature": 0.97, "judged": judged, "rule": rule if judged else None,
                          "bar": 0.9 if judged and rule == "learned" else 0.69, "holds": holds,
                          "judged_at": judged_at, "best": {"parameter": "beta", "narrowing": best}},
                "flagged": 0, "predictive_read": 100, "predictive_passes": True, "passes": holds is not False}

    for best, state, against in ((0.6, "Passed", "at most 0.9"), (0.95, "Failed", "over 0.9")):
        with _checks_of_a_set_posterior(tmp_path / state, monkeypatch) as (_screen, page, cfg_, prior, posterior):
            assert check_lineage.LEARNED_TEXT not in page.headline_sentence.plain_text()
            write_diagnostic(default_store(), cfg_, diagnostic="sets", variant="pass rule",
                             parents={"posterior": posterior.id, "prior": prior.id},
                             results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1,
                                      "passes": best <= 0.9, "designs": [entry(name, best=best) for name in
                                                                         ("spontaneous-pair", "bench")]})
            page.read_facts()
            assert page.headline_sentence.plain_text().endswith(check_lineage.LEARNED_TEXT)
            said = {}
            for name in ("spontaneous-pair", "bench"):
                page.blocks[f"pass_rule:{name}"].name_link.click()
                said[name] = page.design_page.words()
                page.back.click()
            assert f"The floor: {state}. {held_to} beta narrowed most, to {best:.3f} of its range." in said["bench"]
            assert ("The floor: Reported. 0.640. It is judged at the experiment's own recordings, the bench design; "
                    "here it is reported, not judged.") in said["spontaneous-pair"]
            assert _floor_figure(page, "bench") == ("narrowing of beta, the narrowest", f"{best:.3f}", against)
            assert _floor_figure(page, "spontaneous-pair") == ("narrowing, reported: judged at the bench design",
                                                               "0.640", "")
            store = default_store()
            reading = set_readings.pass_rule_of([store.get("diagnostic", row.id) for row in store.list("diagnostic")],
                                                posterior.id)
            assert reading.words == f"Passed at {2 if best <= 0.9 else 1} of 3 designs, no measured bar"


def test_a_design_not_run_says_where_its_bar_will_be_judged(tmp_path, monkeypatch):
    """Before any record of the pass rule, each design's block says where the narrowing of the posterior is judged, by
    its parameters and the sets it is checked on: at two recordings for the box the bar was measured on and a pair of
    10 s; at the bench design for a pair of another length, and for a box of other parameters."""
    from tests._fixtures import typed_cfg
    trained = _by_hand("development")
    short = replace(trained, recordings=tuple(replace(one, length=5.0) for one in trained.recordings))
    at_two, at_bench = ("judged at two recordings", "spontaneous-pair"), ("judged at the bench design", "bench")
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, _prior, posterior):
        boxes = {bounds: typed_cfg(bounds) for bounds in ("master_tier1.txt", "master.txt")}
        _folder(tmp_path / "made", monkeypatch)
        for bounds, experiment, (elsewhere, where) in (("master_tier1.txt", trained, at_two),
                                                       ("master_tier1.txt", short, at_bench),
                                                       ("master.txt", trained, at_bench)):
            screen.session.cfg, posterior.experiment = boxes[bounds], experiment
            page.read_facts()
            for name in check_sets.NAMES:
                assert _floor_figure(page, name) == (("narrowing", "no reading", "") if name == where else
                                                     (elsewhere, "", "")), (name, bounds, experiment is short)


def test_the_rules_names_are_the_set_paths():
    """What a page tells a bar by, and where it says it is judged, are the set path's own."""
    from core.gui import check_readings, set_readings
    assert set_readings.LEARNED_RULE == check_sets.LEARNED and check_readings.FLOOR_DESIGN == check_sets.PAIR
    assert set_readings.DESIGNS == check_sets.NAMES


def _floor_figure(page, name: str) -> tuple:
    """What the block of the set ``name`` says of its bar: how it is read, the reading and what it is held against."""
    from PySide6.QtCore import Qt
    model = page.blocks[f"pass_rule:{name}"].figures.view.model()
    what, how, value = (model.index(1, column).data(Qt.UserRole) for column in range(3))
    assert what.text == "Floor", what
    return how.text, value.figure, value.second


# ── the records ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _named_sets(value) -> list:
    """Every mapping of ``value`` that names a set of recordings by its name and its digest and holds its text."""
    if isinstance(value, dict):
        own = [value] if {"name", "sha256", "text"} <= set(value) else []
        return own + [one for held_ in value.values() for one in _named_sets(held_)]
    if isinstance(value, (list, tuple)):
        return [one for held_ in value for one in _named_sets(held_)]
    return []


@pytest.mark.parametrize("entry", ["calibrate_sets", "predictive_check_sets", "pass_rule_sets", "step_check_sets",
                                   "map_sets", "rough_sets", "report_sets", "infer_cell_sets"])
def test_a_record_keeps_the_sets_text(entry, tmp_path, monkeypatch):
    """Each stage whose record names a set, a calibration, a predictive check, the pass rule, the step check, the local
    map, the rough report, the identifiability report and a cell simulated at a set, writes the set's whole text beside
    its name and its digest: the text the digest is of, which read back as a file is the very experiment."""
    written = []

    class Writer:
        """A record written to a folder of the test's own, its body kept."""
        id = "20260916T000000"

        def __init__(self):
            self.config, self.fingerprints, self.parents, self.body = {}, {}, {}, None

        def __enter__(self):
            return self

        def __exit__(self, *_ended):
            written.append(self.body)

        def payload(self, name):
            return tmp_path / name

        def fig_sink(self):
            return lambda *_figure, **_named: None

    monkeypatch.setattr(legs, "_EntryWriter", Writer)
    _cfg, call = legs._UNTOUCHED_LEGS[entry]("success", monkeypatch, tmp_path)
    call()
    named = [one for body in written for one in _named_sets(body)]
    assert len(named) == 1, (entry, written)
    folder = tmp_path / "read" / "back"
    folder.mkdir(parents=True)
    path = folder / f"{named[0]['name']}.json"
    path.write_text(named[0]["text"], encoding="utf-8", newline="\n")
    read = experiments.read_experiment(path)
    assert experiments.experiment_text(read) == named[0]["text"] and read.recordings
    assert set_calibration.design_record(read) == {key: named[0][key] for key in ("name", "sha256", "text")}


def test_a_confirming_posterior_is_read_at_the_reports_own_set(cfg, held, two, tmp_path, monkeypatch):  # noqa: F811
    """The posterior of x alone that confirms a report of one of x and p is read at the report's own recordings,
    whatever file it would read by itself: at its own file where that holds the same recordings, and else at the
    report's set with p left out."""
    one, chosen = held.posterior, _by_hand("bench-two")
    assert set_pass_rule.confirming_design(cfg, one, "bench", chosen) == _by_hand("bench")
    folder = _folder(tmp_path, monkeypatch)
    fewer = replace(_by_hand("bench"), recordings=_by_hand("bench").recordings[1:])
    _save(folder, fewer, "bench")
    assert set_pass_rule.read_design(cfg, one, "bench") == fewer
    for name in ("bench", "nowhere"):
        read = set_pass_rule.confirming_design(cfg, one, name, chosen)
        assert (read.recordings, read.conditions) == (chosen.recordings, chosen.conditions), name
        assert (read.channels, read.family) == (one.experiment.channels, one.experiment.family), name
        assert [channel.name for channel in read.channels] == ["x"] and check_sets.equal(read, chosen)
    monkeypatch.setattr(set_report, "_left_out", lambda _posterior, _other: "p")
    ((variable, other, at),) = set_report._confirming(cfg, two.posterior, (one,), [("bench", chosen)])
    ((name, read, _rows, record),) = at
    assert (variable, other.id, name, read.recordings) == ("p", one.id, "bench", chosen.recordings)
    assert record["text"] == experiments.experiment_text(read)
