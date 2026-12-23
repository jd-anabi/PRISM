"""The three sets of recordings a trained posterior is checked on, made from the experiment it was trained for
(core/SBI/check_sets.py), where they are read from, how the pass rule, the records and the pages use them, and the bar
on narrowing a posterior is held to there.

WHAT THESE LOCK DOWN.
    * The sets made from the hair bundle's own experiment, of one variable and of two, are the three files written for
      it by hand, recording for recording, its tones to four figures.
    * A set made from any ranges lies inside them: the check of a design never refuses it, and it can be written as a
      file and read back. Ranges that hold no such set give the nearest they hold, and its sentence says what it is.
    * A file is read as the set only when it holds the set's recordings, of the same variables, over the same ranges, at
      the same frame interval; otherwise the set is made, and the log says once which file was passed over and why. An
      experiment of any other name is read as it always was.
    * The pass rule checks a set equal to an earlier one once, and its entry names the earlier one.
    * 0.69 is judged where it was measured: tier-1's twelve parameters at two spontaneous recordings of 10 s. Any other
      posterior is held to having learned something at its own experiment's recordings, its time scale read against the
      part of its range that recordings of their length leave it.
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
from tests.test_set_pass_rule import _SMALL, _Checks, _entry, _narrowed_alike
from tests.test_set_pass_rule import cfg, held, models, two  # noqa: F401 -- its fixtures

_NAME = "HAIRBUNDLEGATINGSPRING3D"
#: Where the hair bundle's experiments written by hand stand: the one place these tests read them from.
_WRITTEN = config.experiments_folder(_NAME)


def _by_hand(name: str) -> experiments.Experiment:
    """The hair bundle's experiment ``name``, its file read where it stands."""
    return experiments.read_experiment(_WRITTEN / f"{name}.json")


def _trained_for(posterior, experiment):
    """``posterior`` read as one trained for ``experiment``, over that experiment's ranges."""
    return replace(posterior, experiment=experiment, family=experiment.family)


def _copied() -> experiments.Experiment:
    """A copy of the hair bundle's experiment, over its ranges, with a usual set of its own: two recordings of 3 s."""
    return replace(_by_hand("development"), name="copied", conditions=(), recordings=(Recording(None, 3.0),) * 2)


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
    most drives beside them, and each as many times as fits, the first drives once more where that leaves some over,
    wherever that is a set the ranges draw; its recordings are the longest of the three sets'."""
    draw = random.Random(20261222)
    seen = {"undriven": 0, "always driven": 0, "one recording": 0, "changed": 0, "the rule's own": 0,
            "one more for the first": 0}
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
        driven = min(most - quiet, drives * family.repeats[1])
        if quiet >= family.spontaneous[0] and drives >= family.conditions[0] and quiet + driven >= family.recordings[0]:
            times = tuple(driven // drives + (one < driven % drives) for one in range(drives))
            assert _counts(sets["largest"]) == (quiet, times), (at, family)
            seen["one more for the first"] += len(set(times)) > 1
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


def test_the_largest_set_holds_as_many_recordings_as_its_ranges_do():
    """Where the recordings the ranges hold are no whole number of each drive's, the first drives take one more each, so
    that no recording the ranges hold is left out: 40 of them are 8 spontaneous and 32 under 12 drives, 3 under each of
    the first 8. The hair bundle's own ranges give 8 and 12 drives of 2, as they always did."""
    trained = _by_hand("development")
    assert _counts(check_sets.made("largest", trained)) == (8, (2,) * 12)
    assert trained.family.repeats[1] >= 3
    more = check_sets.made("largest", replace(trained, family=replace(trained.family, recordings=(1, 40))))
    assert _counts(more) == (8, (3,) * 8 + (2,) * 4)
    assert "40 recordings of 10 s, 8 spontaneous and 32 driven" in more.about
    odd = check_sets.made("largest", replace(trained, family=replace(trained.family, recordings=(1, 33))))
    assert _counts(odd) == (8, (3,) + (2,) * 11)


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


def test_what_a_record_was_read_at_is_told_by_its_text_or_by_its_digest(tmp_path):
    """The text a record's entry holds says the set it was read at, whatever file the model's folder holds now. An entry
    of an earlier build holds the digest of its file's text alone: the file of that digest says it, under whatever name
    it stands now, or the set of today whose digest it is; and nothing does when neither has it, as where the text
    cannot be read and the digest is no one's. A file that cannot be read, and a folder that is not there, tell
    nothing."""
    trained, bench = _by_hand("development"), _by_hand("bench")
    made = check_sets.made("bench", trained)
    held = set_calibration.design_record(made, "bench")
    assert check_sets.digest(made) == held["sha256"] and check_sets.by_digest(tmp_path / "nowhere") == {}
    _save(tmp_path, bench, "renamed")
    (tmp_path / "broken.json").write_text("{ no experiment", encoding="utf-8")
    files = check_sets.by_digest(tmp_path)
    assert files == {check_sets.digest(bench): replace(bench, name="renamed")}
    assert check_sets.recorded_at(held) == replace(made, name="")
    old = {"name": "bench", "sha256": check_sets.digest(bench)}
    assert check_sets.recorded_at(old, (made,), files).recordings == bench.recordings
    assert check_sets.recorded_at(old, (made,)) is None
    assert check_sets.recorded_at({"name": "bench", "sha256": held["sha256"]}, (None, made)) is made
    assert check_sets.recorded_at({**held, "text": "{}"}, (made,), files) is made
    for untold in ({"name": "bench"}, {"sha256": "a" * 64}, {"text": "{}", "sha256": ["a"]}, {"text": 3}):
        assert check_sets.recorded_at(untold, (made,), files) is None, untold


def test_a_set_beside_one_of_other_recordings_says_what_it_holds():
    """What a set holds is said by its counts and its lengths; where those read the same as the other's, that its
    recordings are under other drives, or of other lengths."""
    trained = _by_hand("development")
    (tone,) = trained.conditions
    louder = replace(trained, conditions=(replace(tone, components=(
        replace(tone.components[0], settings={**tone.components[0].settings, "amp": 3e-12}),)),))
    own = "4 recordings of 10 s, 2 spontaneous and 2 driven"
    assert check_sets.told_apart(trained, check_sets.made("largest", trained)) == own
    assert check_sets.told_apart(louder, trained) == f"{own}, under other drives"

    def lasting(*lengths):
        return replace(trained, conditions=(), recordings=tuple(Recording(None, one) for one in lengths))

    assert check_sets.told_apart(lasting(3.0, 5.0, 10.0), lasting(3.0, 7.0, 10.0)) == (
        "3 spontaneous recordings of 3 to 10 s, of other lengths")


def test_a_posterior_is_driven_where_its_largest_set_holds_a_drive(cfg, held, tmp_path, monkeypatch,  # noqa: F811
                                                                   caplog):
    """Whether a posterior was ever checked on driven recordings is read off its largest set, not off the most drives
    its ranges draw: ranges that draw up to 12 drives, but one spontaneous recording at least and one recording in all,
    never hold one. The rule's last line and the line over the designs then say so, as they do for ranges that draw no
    drive; for the hair bundle's own, neither does."""
    from core.gui import set_readings
    _folder(tmp_path, monkeypatch)
    trained = _by_hand("development")
    alone = replace(trained, conditions=(), recordings=(Recording(None, 10.0),),
                    family=replace(trained.family, spontaneous=(1, 8), recordings=(1, 1)))
    assert alone.family.conditions[1] == 12
    caplog.set_level("INFO", logger="core")
    for experiment, driven in ((trained, True), (alone, False), (_quiet(), False)):
        assert check_sets.draws_a_drive(experiment) is driven
        assert set_readings.draws_a_drive(SimpleNamespace(experiment=experiment, family=experiment.family)) is driven
        _Checks(held).install(monkeypatch)
        caplog.clear()
        set_pass_rule.pass_rule_sets(cfg, _trained_for(held.posterior, experiment), store=held.store, **_SMALL)
        said = [one.getMessage() for one in caplog.records if "never checked on driven recordings" in one.getMessage()]
        assert len(said) == (0 if driven else 1), (driven, said)
    assert set_readings.draws_a_drive(SimpleNamespace()) is True


def _one_drive_a_set() -> experiments.Experiment:
    """An experiment over two drives, F and G, one at most in a set, its usual set driven on F."""
    trained = _by_hand("development")
    return replace(trained, family=replace(trained.family, entry_points=("F", "G"), conditions=(0, 1)))


def test_a_drive_no_set_holds_is_said_by_the_rule_and_kept_in_its_record(cfg, held, tmp_path, monkeypatch,  # noqa: F811
                                                                        caplog):
    """A posterior trained on drives on F and on G whose ranges draw one drive a set: every set it is checked on drives F
    alone, so the rule's last line says that it was never checked on recordings driven on G, and its record names G, at
    every design and at one alone. Ranges that draw two drives a set reach both, and nothing is said; nor of the hair
    bundle's one drive, nor of a posterior whose sets hold no drive at all, of which the rule says so in its own words, nor
    of a narrowed one, which reads recordings of its round's design alone."""
    _folder(tmp_path, monkeypatch)
    said = "It was never checked on recordings driven on G, which it was trained on."
    alone = _one_drive_a_set()
    both = replace(alone, family=replace(alone.family, conditions=(0, 2)))
    crowded = replace(alone, family=replace(alone.family, entry_points=("F", "G", "H")))
    assert check_sets.never_driven(alone) == ("G",) and check_sets.never_driven(crowded) == ("G", "H")
    assert [check_sets.never_driven(one) for one in (both, _by_hand("development"), _quiet())] == [()] * 3
    caplog.set_level("INFO", logger="core")
    for experiment, design, left in ((alone, None, ["G"]), (alone, "bench", ["G"]), (both, None, []),
                                     (_by_hand("development"), None, []), (_quiet(), None, [])):
        _Checks(held).install(monkeypatch)
        caplog.clear()
        rule = set_pass_rule.pass_rule_sets(cfg, _trained_for(held.posterior, experiment), design=design,
                                            store=held.store, **_SMALL)
        last = [one.getMessage() for one in caplog.records if "the pass rule of the posterior" in one.getMessage()][-1]
        assert rule.results["never_driven"] == left and last.endswith(said) is bool(left), last
        assert ("never checked on driven recordings" in last) is (experiment.family.conditions[1] == 0), last
    caplog.clear()
    _Checks(held).install(monkeypatch)
    set_pass_rule.pass_rule_sets(cfg, _trained_for(held.posterior, crowded), store=held.store, **_SMALL)
    assert any("driven on G or H, which it was trained on." in one.getMessage() for one in caplog.records)
    narrowed = _trained_for(_narrowed_alike(held), alone)
    rule = set_pass_rule.pass_rule_sets(cfg, narrowed, store=held.store, **_SMALL)
    assert rule.results["never_driven"] == []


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
    written = _by_hand("bench")
    made = check_sets.made("bench", trained)
    assert written.about != made.about and check_sets.equal(written, made)         # told from the made one by its words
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
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == replace(written, name="bench-a")
    _save(folder, written, "bench-b")
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == made
    _save(folder, others["a longer recording"], "elsewhere")
    assert set_pass_rule.read_design(cfg, held.posterior, "elsewhere").family.length.hi == 20.0
    with pytest.raises(Refusal) as refused:
        set_pass_rule.read_design(cfg, held.posterior, "nowhere")
    assert refused.value.field == "design"


def test_a_file_over_the_same_is(cfg, held, two, tmp_path, monkeypatch):  # noqa: F811
    """A file named for a set, or the one named after it, that holds the set's recordings, of the posterior's variables
    over its ranges at its frame interval, is read as the set, with its own words and its own digest: the hair bundle's
    own files, for a posterior of one variable and of two. How often each kind of drive and each variable is drawn is no
    part of the ranges, and an interval typed to six digits is the interval. One that holds other recordings than the
    set's is not: a posterior trained for a copy of the hair bundle's experiment with two recordings of 3 s is checked
    at its own two, never at the four of 10 s that experiment's file holds."""
    for posterior, ending in ((held.posterior, ""), (two.posterior, "-two")):
        for name in check_sets.NAMES:
            assert set_pass_rule.read_design(cfg, posterior, name) == _by_hand(f"{name}{ending}"), (name, ending)
    copied = _copied()
    mine = _trained_for(held.posterior, copied)
    for name in check_sets.NAMES:
        read = set_pass_rule.read_design(cfg, mine, name)
        assert read == check_sets.made(name, copied), name
        assert (read.recordings == copied.recordings) is (name != "largest"), name
    shorter = replace(_by_hand("development"), recordings=tuple(replace(one, length=3.0)
                                                                for one in _by_hand("development").recordings))
    mine = _trained_for(held.posterior, shorter)
    assert set_pass_rule.read_design(cfg, mine, "bench").recordings == shorter.recordings
    assert set_pass_rule.read_design(cfg, mine, "largest") == _by_hand("largest")       # which holds its largest set
    folder = _folder(tmp_path, monkeypatch)
    own = _by_hand("bench")
    for fewer in (replace(own, recordings=own.recordings[1:]), copied):
        for name in ("bench", "bench-mine"):
            path = _save(folder, fewer, name)
            assert set_pass_rule.read_design(cfg, held.posterior, "bench") == check_sets.made(
                "bench", held.posterior.experiment), name
            path.unlink()
    _save(folder, own, "bench-mine")
    assert set_pass_rule.read_design(cfg, held.posterior, "bench") == replace(own, name="bench-mine")
    kept = replace(_by_hand("bench-two"), family=replace(two.posterior.family, keep={"x": 1.0, "p": 0.25}))
    _save(folder, kept, "bench-two")
    assert set_pass_rule.read_design(cfg, two.posterior, "bench") == kept
    interval = 1 / 2400
    trained = replace(_by_hand("development"), frame_interval=interval)
    typed = replace(own, frame_interval=0.000416667, recordings=tuple(
        replace(one, length=24000 * 0.000416667) for one in own.recordings),
        family=replace(own.family, length=Box(1.0, 10.1, "log")))
    trained = replace(trained, family=typed.family)
    (folder / "bench-two.json").unlink()
    (folder / "bench-mine.json").unlink()
    _save(folder, typed, "bench")
    read = set_pass_rule.read_design(cfg, _trained_for(held.posterior, trained), "bench")
    assert read == replace(typed, name="bench")
    set_calibration.design_of(cfg.at_frame_interval(interval), _trained_for(held.posterior, trained), read)


def test_a_file_passed_over_is_named_once_with_why(cfg, held, two, tmp_path, monkeypatch, caplog):  # noqa: F811
    """A run at a set made because the files of its name are not read as it says so in one line of its log: each file,
    why it was passed over, and that the set is made instead. A set read from a file says nothing of the files of
    another posterior's variables beside it, and a file that cannot be read is named in a warning all the same. The
    window's pages, which read the sets again and again, say none of it."""
    from core.gui import set_readings
    folder = _folder(tmp_path, monkeypatch)
    own, copied = _by_hand("bench"), _copied()
    caplog.set_level("INFO", logger="core")

    def said(posterior, design="bench"):
        caplog.clear()
        checks = _Checks(held).install(monkeypatch)
        set_pass_rule.pass_rule_sets(cfg, posterior, design=design, store=held.store, **_SMALL)
        assert checks.calls
        return [(one.levelname, one.getMessage()) for one in caplog.records if ".json'" in one.getMessage()]

    instead = "[sets] the set 'bench' is made from the experiment '{}': "
    assert said(held.posterior) == []                                                   # there is no file of its name
    _save(folder, own, "bench")
    _save(folder, _by_hand("bench-two"), "bench-two")
    assert said(held.posterior) == [] and said(two.posterior) == []
    assert said(_trained_for(held.posterior, copied)) == [("INFO", instead.format("copied") + (
        "'bench.json' holds other recordings (4 recordings of 10 s, 2 spontaneous and 2 driven); 'bench-two.json' "
        "records other variables."))]
    other = replace(copied, name="longer", family=replace(own.family, length=Box(1.0, 20.0, "log")))
    assert said(_trained_for(held.posterior, other)) == [("INFO", instead.format("longer") + (
        "'bench.json' is over other ranges; 'bench-two.json' records other variables."))]
    noisy = replace(_by_hand("development"), name="noisy", channels=(replace(own.channels[0], noise=5.0),))
    assert said(_trained_for(held.posterior, noisy)) == [("INFO", instead.format("noisy") + (
        "'bench.json' records with another measurement noise; 'bench-two.json' records other variables."))]
    slower = replace(copied, name="slower", frame_interval=0.002)
    assert said(_trained_for(held.posterior, slower))[0][1].startswith(
        instead.format("slower") + "'bench.json' is at another frame interval; ")
    (folder / "bench.json").write_text("{ no experiment", encoding="utf-8")
    ((level, line),) = said(held.posterior)
    assert level == "WARNING" and line.startswith(instead.format("development") + "'bench.json' cannot be read: "), line
    ((level, line),) = said(two.posterior)
    assert level == "WARNING" and "'bench.json' cannot be read: " in line and "is made" not in line, line
    _save(folder, own, "bench")
    for name in ("spontaneous-pair", "largest"):
        _save(folder, _by_hand(name), name)
    lines = [line for _level, line in said(_trained_for(held.posterior, other), None)]
    assert [line.split("'")[1] for line in lines] == list(check_sets.NAMES), lines
    caplog.clear()
    _save(folder, other, "longer")
    held_there = SimpleNamespace(experiment="longer", read_experiment=lambda: other,
                                 experiment_path=lambda: folder / "longer.json")
    assert set(set_readings.sets_to_check(held_there)) == set(check_sets.NAMES) and not caplog.records


# ── the pass rule at the sets ────────────────────────────────────────────────────────────────────────────────────────
class _Narrowed(_Checks):
    """The two checks standing in, each parameter's narrowing read from ``narrowing``, by its name (``usual`` for one
    not named), of ``simulated`` observations and ``redrawn`` drawn again, where given, whatever was asked for."""

    def __init__(self, held_, *, narrowing=None, usual=0.5, simulated=None, redrawn=0, **tables):
        super().__init__(held_, **tables)
        self.narrowing, self.usual = dict(narrowing or {}), usual
        self.simulated, self.redrawn = simulated, redrawn

    def calibrate(self, cfg_, posterior, design, **kwargs):
        loaded = super().calibrate(cfg_, posterior, design, **kwargs)
        for parameter in loaded.results["parameters"]:
            parameter["narrowing"] = self.narrowing.get(parameter["name"], self.usual)
        if self.simulated is not None:
            loaded.results["observations"].update({"simulated": self.simulated,
                                                   set_calibration.redrawn_key(posterior): self.redrawn})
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


def test_the_measured_bar_is_judged_where_it_was_measured(cfg, held, tmp_path, monkeypatch, caplog):  # noqa: F811
    """0.69 is judged on tier-1's twelve parameters at two spontaneous recordings of 10 s, and says it was the bar
    measured. At a pair of 5 s it is not: that posterior must have learned something at its own experiment's recordings,
    as must one of eleven of the parameters, and the pair says where its bar is judged. Of the first its record and the
    log say that the bar was measured, and on what; of the second, that none was measured for its model."""
    _folder(tmp_path, monkeypatch)
    _Checks(held, spread={"spontaneous-pair": 0.69, "bench": 0.9}).install(monkeypatch)
    rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
    pair, bench, largest = (_entry(rule, name)["floor"] for name in check_sets.NAMES)
    assert (pair["judged"], pair["rule"], pair["bar"], pair["holds"]) == (True, "measured", 0.69, True)
    assert [(one["judged"], one["rule"], one["holds"], one["judged_at"]) for one in (bench, largest)] == [
        (False, None, None, "spontaneous-pair")] * 2
    assert pair["best"] == {"parameter": next(iter(cfg.params_dict)), "narrowing": 0.5} == bench["best"]
    assert [one["measured_elsewhere"] for one in (pair, bench, largest)] == [None] * 3
    caplog.set_level("INFO", logger="core")
    learned = "must have learned something: "
    none = f"no bar was measured for this model, which {learned}"
    elsewhere = ("the bar of 0.69 was measured on two spontaneous recordings of 10 s, which this posterior's are not, "
                 f"so it {learned}")
    trained = _by_hand("development")
    short = replace(trained, recordings=tuple(replace(one, length=5.0) for one in trained.recordings))
    eleven = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    for experiment, names, measured, said in ((short, None, {"bar": 0.69, "seconds": 10.0}, elsewhere),
                                              (trained, eleven, None, none)):
        _Narrowed(held, names=names, spread={"spontaneous-pair": 0.5}).install(monkeypatch)
        caplog.clear()
        rule = set_pass_rule.pass_rule_sets(cfg, _trained_for(held.posterior, experiment), store=held.store, **_SMALL)
        pair, bench, largest = (_entry(rule, name)["floor"] for name in check_sets.NAMES)
        assert (pair["judged"], pair["rule"], pair["holds"], pair["judged_at"]) == (False, None, None, "bench"), names
        assert (bench["judged"], bench["rule"], bench["bar"], bench["holds"]) == (True, "learned", 0.9, True), names
        assert (largest["judged"], largest["rule"], largest["holds"]) == (False, None, None), names
        assert [one["measured_elsewhere"] for one in (pair, bench, largest)] == [measured] * 3, names
        line, = (one.getMessage() for one in caplog.records if learned in one.getMessage())
        assert (f"; {said}of the parameters but T, k narrowed most, to 0.500 of its range's spread, against 0.9, held: "
                "passes.") in line, line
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


def test_a_temperature_never_meets_the_learning_bar_alone(cfg, held, tmp_path, monkeypatch, caplog):  # noqa: F811
    """The parameter that narrowed most is looked for among those the averaged reading counts: a temperature the model takes
    as given is told by no recording, so narrowed to 0.6 beside others at 0.95 it does not say that the posterior learned
    something, and the usual set fails, naming one of the others. One of them at 0.8 does. The record holds which parameter
    was left out, and the log names it, so that neither says of another that it narrowed most of all; of a box with no
    temperature none is left out, and the log says what it did."""
    caplog.set_level("INFO", logger="core")
    _folder(tmp_path, monkeypatch)
    others = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    (temperature,) = cfg.assumed_params
    assert temperature in others
    without = [name for name in others if name != temperature]
    for names, narrowing, best, holds, said in (
            (others, {}, others[0], False, f"of the parameters but {temperature}, {others[0]} narrowed most, to 0.950 of"),
            (others, {"beta": 0.8}, "beta", True, f"of the parameters but {temperature}, beta narrowed most, to 0.800 of"),
            (without, {}, without[0], False, f"{without[0]} narrowed most, to 0.950 of")):
        _Narrowed(held, names=names, narrowing={temperature: 0.6, **narrowing}, usual=0.95).install(monkeypatch)
        caplog.clear()
        rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
        entry = _entry(rule, "bench")
        assert (entry["floor"]["best"]["parameter"], entry["floor"]["holds"]) == (best, holds), entry["floor"]
        assert entry["floor"]["left_out"] == [name for name in names if name == temperature], entry["floor"]
        assert entry["passes"] is holds and rule.results["passes"] is holds
        line, = (one.getMessage() for one in caplog.records if "must have learned something" in one.getMessage())
        assert f"must have learned something: {said}" in line, line


def test_the_learning_bar_is_held_with_every_subset_of_the_variables(cfg, two, tmp_path, monkeypatch,  # noqa: F811
                                                                     caplog):
    """A posterior of x and p that no bar was measured for must have learned something with each subset of its
    variables its training drew. Where x alone narrowed nothing, its usual set fails, decided by x alone, though x and p
    together narrowed; and so it does the other way round, decided by both; with each narrowed it passes. Every other
    set, where the bar is not judged, passes, and the rule goes with its usual set. The log's line of each subset names
    it, and says what narrowed most with it."""
    _folder(tmp_path, monkeypatch)
    others = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    both, alone = ("x", "p"), ("x",)
    caplog.set_level("INFO", logger="core")
    for learned, deciding in (({both: 0.6, alone: 0.95}, alone), ({both: 0.95, alone: 0.6}, both),
                              ({both: 0.6, alone: 0.7}, None)):
        checks = _Narrowed(two, names=others)
        calibrate = checks.calibrate

        def of_the_subset(*given, checks=checks, calibrate=calibrate, learned=learned, **named):
            checks.usual = learned[tuple(named["variables"])]
            return calibrate(*given, **named)

        checks.calibrate = of_the_subset
        checks.install(monkeypatch)
        caplog.clear()
        rule = set_pass_rule.pass_rule_sets(cfg, two.posterior, store=two.store, **_SMALL)
        pair, bench, largest = (_entry(rule, name) for name in check_sets.NAMES)
        assert (pair["passes"], bench["passes"], largest["passes"]) == (True, deciding is None, True), learned
        assert rule.results["passes"] is (deciding is None)
        assert tuple(bench["variables"]) == (deciding or both), learned
        assert (bench["floor"]["rule"], bench["floor"]["holds"]) == ("learned", deciding is None), learned
        assert bench["coverage_holds"] and bench["predictive_passes"], learned
        held_ = {tuple(one["variables"]): one["floor"] for one in bench["subsets"]}
        assert {subset: (one["judged"], one["bar"], one["holds"], one["best"]["narrowing"])
                for subset, one in held_.items()} == {
            subset: (True, 0.9, value <= 0.9, value) for subset, value in learned.items()}, learned
        assert not any(one["floor"]["judged"] for entry in (pair, largest) for one in entry["subsets"]), learned
        lines = [one.getMessage() for one in caplog.records if "must have learned something" in one.getMessage()]
        assert [f"at the design 'bench' with {', '.join(subset)}: " in line and f"to {learned[subset]:.3f} of" in line
                and line.endswith("passes." if learned[subset] <= 0.9 else "fails.")
                for subset, line in zip((both, alone), lines)] == [True, True] and len(lines) == 2, lines


def test_a_time_scale_is_read_against_the_range_its_recordings_leave_it(cfg, held, tmp_path,  # noqa: F811
                                                                        monkeypatch, caplog):
    """Recordings too long for 18 % of the time scale's range draw it from the rest, which alone narrows it to 0.815
    with nothing learned: read against that rest it narrowed to 0.994, and the rule fails. Narrowed to 0.5, it is read
    as 0.610 and passes, as does a time scale at 0.55, read as 0.671, beside a parameter at 0.6, which is read as it
    stands and narrowed most. The log says so wherever a time scale was drawn again, and the calibration's own numbers
    stay as they are. With none drawn again everything reads as it did, and the log's line word for word."""
    _folder(tmp_path, monkeypatch)
    others = [name for name in cfg.params_dict if name != "lam"] + list(cfg.rescale_params)
    caplog.set_level("INFO", logger="core")
    left = ("these recordings are too long for 18 % of the range of t_scale, so its narrowing, {}, is read against the "
            "rest")
    of_the_rest = "of the spread of the range these recordings leave it"
    cases = (({"t_scale": 0.815}, 900, "t_scale", 0.815 / 0.82, False),
             ({"t_scale": 0.5}, 900, "t_scale", 0.5 / 0.82, True),
             ({"t_scale": 0.55, "k": 0.6}, 900, "k", 0.6, True),
             ({"t_scale": None, "k": 0.95}, 900, "k", 0.95, False),
             ({"t_scale": 0.815}, 0, "t_scale", 0.815, True))
    for narrowing, redrawn, best, reading, holds in cases:
        checks = _Narrowed(held, names=others, narrowing=narrowing, usual=1.0, simulated=4100, redrawn=redrawn)
        checks.install(monkeypatch)
        caplog.clear()
        rule = set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL)
        entry = _entry(rule, "bench")
        floor, given = entry["floor"], (narrowing, redrawn)
        assert floor["best"] == {"parameter": best, "narrowing": pytest.approx(reading, abs=1e-12)}, given
        assert (floor["rule"], floor["holds"], entry["passes"], rule.results["passes"]) == ("learned", holds, holds,
                                                                                             holds), given
        said = {name: next(one.getMessage() for one in caplog.records if one.getMessage().startswith(
            "[sets] the pass rule of the posterior") and f"at the design '{name}':" in one.getMessage())
                for name in check_sets.NAMES}
        judged = ("no bar was measured for this model, which must have learned something: "
                  f"of the parameters but T, {best} narrowed most, to {reading:.3f} "
                  + (of_the_rest if best == "t_scale" and redrawn else "of its range's spread")
                  + f", against 0.9, {'held' if holds else 'not held'}")
        ends = f": {'passes' if holds else 'fails'}."
        if redrawn:
            raw = narrowing["t_scale"]
            assert floor["time_scale"] == {"parameter": "t_scale", "drawn_again": pytest.approx(0.18), "narrowing":
                                           None if raw is None else pytest.approx(raw / 0.82)}, given
            assert _entry(rule, "largest")["floor"]["time_scale"] == floor["time_scale"], given
            sentence = left.format(f"{raw:.3f}") if raw is not None else left.replace(", {},", "")
            assert said["bench"].endswith(f"{judged} ({sentence}){ends}"), said["bench"]
            low = sentence.replace("is read against the rest", "reads low there, whatever was learned of it")
            assert said["largest"].endswith(f"the floor 0.500, not judged ({low}): passes."), said["largest"]
        else:
            assert floor["time_scale"] is None, given
            assert said["bench"].endswith(f"observations flagged); {judged}{ends}"), said["bench"]
            assert said["largest"].endswith("observations flagged); the floor 0.500, not judged: passes.")
    # the measured bar is read as it was; a narrowed posterior's rows are drawn again whole, its floor judged nowhere
    _Narrowed(held, narrowing={"t_scale": 0.4}, simulated=4100, redrawn=900,
              spread={"spontaneous-pair": 0.69}).install(monkeypatch)
    pair = _entry(set_pass_rule.pass_rule_sets(cfg, held.posterior, store=held.store, **_SMALL),
                  "spontaneous-pair")["floor"]
    assert (pair["rule"], pair["spread"], pair["bar"], pair["holds"]) == ("measured", 0.69, 0.69, True)
    rule = set_pass_rule.pass_rule_sets(cfg, _narrowed_alike(held), store=held.store, **_SMALL)
    floor = _entry(rule, "round")["floor"]
    assert floor["time_scale"] is None and floor["best"] == {"parameter": "t_scale", "narrowing": 0.4}


# ── the pages ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_record_made_before_reads_as_it_did(tmp_path, monkeypatch):
    """A pass rule's record of a build before the sets were made holds no text, no set it is the same as, and no word of
    which bar it was held to, but the digests of the model's own files, which hold the recordings of the sets of a
    posterior trained for the experiment they were written for: its page and its block say, word for word, what they
    said."""
    from core.artifacts import default_store
    from tests._fixtures import design_read, typed_cfg, write_diagnostic

    def entry(name, *, judged, spread, holds):
        return {**design_read(name, text=False), "calibration": "", "predictive": "", "coverage_holds": True,
                "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953, "line": 0.92},
                "floor": {"spread": spread, "temperature": 0.97, "judged": judged, "bar": 0.69, "holds": holds},
                "flagged": 0, "predictive_read": 100, "predictive_passes": True, "passes": holds is not False}

    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, cfg_, prior, posterior):
        screen.session.cfg = typed_cfg("master_tier1.txt")                  # the box the bar of 0.69 was judged on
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
    from tests._fixtures import design_read, write_diagnostic
    held_to = ("No bar was measured for this model. It must have learned something: at least one parameter's answers "
               "narrower than 0.9 of its range.")

    def entry(name, *, best, rule="learned", judged_at="bench"):
        judged = name == judged_at
        holds = (best <= 0.9 if rule == "learned" else True) if judged else None
        return {**design_read(name), "same_as": None, "calibration": "", "predictive": "",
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
            assert ("The floor: Reported. 0.640. It is judged at your usual set; "
                    "here it is reported, not judged.") in said["spontaneous-pair"]
            assert _floor_figure(page, "bench") == ("narrowing of beta, the narrowest", f"{best:.3f}", against)
            assert _floor_figure(page, "spontaneous-pair") == ("narrowing, reported: judged at your usual set",
                                                               "0.640", "")
            store = default_store()
            reading = set_readings.pass_rule_of([store.get("diagnostic", row.id) for row in store.list("diagnostic")],
                                                posterior.id, sets=set_readings.sets_of(posterior.experiment))
            assert reading.words == f"Passed at {2 if best <= 0.9 else 1} of 3 designs, no measured bar"


def test_the_page_says_which_parameters_were_not_looked_at():
    """Where a temperature is left out of what the bar reads, no parameter is said to have narrowed most of all: the page's
    sentence, a line for a set of variables and the block's row each name what was left out, by the model's own name. A
    record made before it was kept says it from its calibration, where that is read. With none left out the words are
    those they were."""
    from core.gui import check_readings
    from core.gui.panels.inference import check_results

    def floor(left_out):
        return {"spread": 0.97, "temperature": None, "judged": True, "rule": "learned", "bar": 0.9, "holds": False,
                "judged_at": "bench", "best": {"parameter": "k", "narrowing": 0.95}, "time_scale": None,
                **({} if left_out is None else {"left_out": left_out})}

    def calibration(*counted):
        return {"body": {"results": {"floor": {"parameters": list(counted)}, "parameters": [
            {"name": name, "narrowing": narrowing, "coverage": []}
            for name, narrowing in (("k", 0.95), ("gamma", 0.99), ("Theta", 0.6))]}}}

    held_to = ("No bar was measured for this model. It must have learned something: at least one parameter's answers "
               "narrower than 0.9 of its range. ")
    whole = calibration("k", "gamma", "Theta")
    for left_out, manifest, but in ((["Theta"], calibration("k", "gamma"), "Of the parameters but Theta, "),
                                    (["Theta"], None, "Of the parameters but Theta, "),
                                    (["Theta", "T_a"], None, "Of the parameters but Theta and T_a, "),
                                    (None, calibration("k", "gamma"), "Of the parameters but Theta, "),
                                    (None, None, ""), ([], whole, ""), (None, whole, "")):
        assert check_results.floor_section("bench", {"floor": floor(left_out)}, manifest) == (
            "Failed", f"{held_to}{but}k narrowed most, to 0.950 of its range."), (left_out, manifest)
    for left_out, but, row in ((["Theta"], "Of the parameters but Theta, ",
                                "narrowing of k, the narrowest, Theta not counted"),
                               (["Theta", "T_a"], "Of the parameters but Theta and T_a, ",
                                "narrowing of k, the narrowest, Theta and T_a not counted"),
                               ([], "", "narrowing of k, the narrowest"), (None, "", "narrowing of k, the narrowest")):
        (_state, line), = check_results.subset_lines({"variables": ["x"], "subsets": [
            {"variables": ["x"], "passes": False, "floor": floor(left_out)}]})
        assert line == (f"x alone: Failed, decided here. {but}k narrowed most, to 0.950 of its range, where one must be at "
                        "most 0.9."), left_out
        figures = check_readings.design_figures("bench", None, floor(left_out), None, None)
        assert figures[1] == ("Floor", row, "0.950", "over 0.9"), left_out


def test_the_page_says_where_the_bar_was_measured_for_its_own_model(tmp_path, monkeypatch):
    """A posterior of the parameters the bar was measured on, checked at two recordings that are not those it was
    measured on: its page, the line over the designs and the saved posteriors' column say that the bar was measured on
    others, and nowhere that none was measured for its model."""
    from core.artifacts import default_store
    from core.gui import set_readings
    from tests._fixtures import design_read, write_diagnostic
    measured_on = "was measured on two spontaneous recordings of 10 s, which this posterior's are not"

    def entry(name):
        judged = name == "bench"
        return {**design_read(name), "same_as": None, "calibration": "", "predictive": "",
                "coverage_holds": True,
                "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953, "line": 0.92},
                "floor": {"spread": 0.64, "temperature": 0.97, "judged": judged, "rule": "learned" if judged else None,
                          "bar": 0.9 if judged else 0.69, "holds": True if judged else None, "judged_at": "bench",
                          "best": {"parameter": "beta", "narrowing": 0.6}, "time_scale": None,
                          "measured_elsewhere": {"bar": 0.69, "seconds": 10.0}},
                "flagged": 0, "predictive_read": 100, "predictive_passes": True, "passes": True}

    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (_screen, page, cfg_, prior, posterior):
        write_diagnostic(default_store(), cfg_, diagnostic="sets", variant="pass rule",
                         parents={"posterior": posterior.id, "prior": prior.id},
                         results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1, "passes": True,
                                  "designs": [entry(name) for name in check_sets.NAMES]})
        page.read_facts()
        headline = page.headline_sentence.plain_text()
        assert headline.endswith(f" The bar of 0.69 on its narrowing {measured_on}, so it was held to having learned "
                                 "something.")
        page.blocks["pass_rule:bench"].name_link.click()
        said = page.design_page.words()
        page.back.click()
        assert (f"The floor: Passed. The bar of 0.69 {measured_on}. It must have learned something: at least one "
                "parameter's answers narrower than 0.9 of its range. beta narrowed most, to 0.600 of its range."
                ) in said
        store = default_store()
        reading = set_readings.pass_rule_of([store.get("diagnostic", row.id) for row in store.list("diagnostic")],
                                            posterior.id, sets=set_readings.sets_of(posterior.experiment))
        assert reading.words == "Passed at 3 of 3 designs, no bar measured on its recordings"
        assert not any("for this model" in words for words in (headline, *said))


def test_the_page_says_what_a_time_scale_drawn_again_is_read_against(tmp_path, monkeypatch):
    """Where recordings too long for a part of the time scale's range had it drawn again, a design's page says so: at
    the set the bar is judged at, that its narrowing is read against the rest, with the number so read beside the
    table's, whichever parameter narrowed most; at any other, that it reads low there. The table's number stays the
    calibration's, and with nothing drawn again the page says what it did, word for word."""
    from core.artifacts import default_store
    from core.gui.panels.inference import check_results
    from tests._fixtures import design_read, write_diagnostic
    held_to = ("No bar was measured for this model. It must have learned something: at least one parameter's answers "
               "narrower than 0.9 of its range.")
    too_long = "These recordings are too long for 18 % of the range of t_scale, so its narrowing "

    def floor(judged, best, narrowing, scale=None):
        return {"spread": 0.64, "temperature": None, "judged": judged, "rule": "learned" if judged else None,
                "bar": 0.9 if judged else 0.69, "holds": narrowing <= 0.9 if judged else None, "judged_at": "bench",
                "best": {"parameter": best, "narrowing": narrowing},
                "time_scale": None if scale is None else {"parameter": "t_scale", "drawn_again": 0.18,
                                                          "narrowing": scale}}

    def calibration(scale):
        return {"body": {"results": {"parameters": [
            {"name": name, "narrowing": narrowing, "coverage": []} for name, narrowing in (("k", 0.6),
                                                                                           ("t_scale", scale))]}}}

    cases = (("t_scale", 0.994, 0.994, 0.8151, f"{held_to} {too_long}is read against the rest: 0.994, where the table "
              "has 0.82. t_scale narrowed most, to 0.994 of the range these recordings leave it."),
             ("k", 0.6, 0.671, 0.55, f"{held_to} {too_long}is read against the rest: 0.671, where the table has 0.55. "
              "k narrowed most, to 0.600 of its range."),
             ("t_scale", 0.815, None, 0.815, f"{held_to} t_scale narrowed most, to 0.815 of its range."))
    for best, narrowing, scale, raw, said in cases:
        entry = {"floor": floor(True, best, narrowing, scale)}
        state, sentence = check_results.floor_section("bench", entry, calibration(raw))
        assert (state, sentence) == ("Passed" if narrowing <= 0.9 else "Failed", said), best
        _state, _said, table = check_results.calibration_section({"coverage_holds": True}, calibration(raw))
        assert table.rows[1][-1] == f"{raw:.2f}"
        # one of several sets of variables, in its line
        lines = check_results.subset_lines({"variables": ["x"], "subsets": [{"variables": ["x"], "passes": True,
                                                                              **entry}]})
        of = "the range these recordings leave it" if best == "t_scale" and scale is not None else "its range"
        assert lines[0][1].endswith(f"{best} narrowed most, to {narrowing:.3f} of {of}, where one must be at most "
                                    "0.9."), lines
    # with no table to stand beside, no number of it; and where the time scale's narrowing cannot be read, none at all
    _state, sentence = check_results.floor_section("bench", {"floor": floor(True, "t_scale", 0.994, 0.994)}, None)
    assert f"{too_long}is read against the rest: 0.994. t_scale narrowed most" in sentence
    unread = floor(True, "k", 0.6, 0.994)
    unread["time_scale"]["narrowing"] = None
    _state, sentence = check_results.floor_section("bench", {"floor": unread}, None)
    assert f"{too_long}is read against the rest. k narrowed most" in sentence
    reported = floor(False, "t_scale", 0.994, 0.994)
    assert check_results.floor_section("largest", {"floor": reported}, None) == (
        "Reported", "0.640. It is judged at your usual set; here it is reported, "
                    f"not judged. {too_long}reads low here, whatever was learned of it.")
    measured = {**reported, "judged": True, "rule": "measured", "holds": True, "judged_at": "spontaneous-pair"}
    assert check_results.floor_section("spontaneous-pair", {"floor": measured}, None) == (
        "Passed", "0.640. It is judged here, where it must be at most 0.69. "
                  f"{too_long}reads low here, whatever was learned of it.")
    # the page of the window says it as the record holds it
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (_screen, page, cfg_, prior, posterior):
        write_diagnostic(default_store(), cfg_, diagnostic="sets", variant="pass rule",
                         parents={"posterior": posterior.id, "prior": prior.id},
                         results={"mode": "sets", "what": "set pass rule", "full_size": True, "seed": 1,
                                  "passes": None, "designs": [
                                      {**design_read("bench"), "same_as": None,
                                       "calibration": "", "predictive": "", "coverage_holds": True,
                                       "least_coverage": {"level": 0.95, "parameter": "k_gs", "coverage": 0.953,
                                                          "line": 0.92},
                                       "floor": floor(True, "t_scale", 0.994, 0.994), "flagged": 0,
                                       "predictive_read": 100, "predictive_passes": True, "passes": False}]})
        page.read_facts()
        page.blocks["pass_rule:bench"].name_link.click()
        assert any(too_long in words for words in page.design_page.words())
        page.back.click()
        assert _floor_figure(page, "bench") == ("narrowing of t_scale, the narrowest", "0.994", "over 0.9")


def test_a_design_not_run_says_where_its_bar_will_be_judged(tmp_path, monkeypatch):
    """Before any record of the pass rule, each design's block says where the narrowing of the posterior is judged, by
    its parameters and the sets it is checked on: at two recordings for the box the bar was measured on and a pair of
    10 s; at the bench design for a pair of another length, and for a box of other parameters. A record of an earlier
    build, which names no such design, says where its own reading was judged; a design not run yet says where its next
    run's will be all the same."""
    from core.artifacts import default_store
    from tests._fixtures import build_pass_rule_record, typed_cfg
    trained = _by_hand("development")
    short = replace(trained, recordings=tuple(replace(one, length=5.0) for one in trained.recordings))
    at_two, at_bench = ("judged at two recordings", "spontaneous-pair"), ("judged at your usual set", "bench")
    with _checks_of_a_set_posterior(tmp_path, monkeypatch) as (screen, page, _cfg, prior, posterior):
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
        build_pass_rule_record(default_store(), None, posterior=posterior.id, prior=prior.id,
                               designs={"spontaneous-pair": True}, trained_for=trained)
        page.read_facts()
        assert _floor_figure(page, "spontaneous-pair") == ("narrowing", "0.100", "at most 0.2")
        assert _floor_figure(page, "bench") == ("narrowing", "no reading", "")
        assert _floor_figure(page, "largest") == ("judged at your usual set", "", "")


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
    one = _trained_for(one, replace(one.experiment, recordings=fewer.recordings))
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
