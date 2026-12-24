"""The experiment file: read strictly, every problem named by its place in the file, checked across its parts and
against its own family, and written back as the same text.

Nothing at the top of the file reaches torch: ``core/experiments.py`` is standard library on purpose, and the tests
that hold it against the configuration import it inside the test. Every file is written byte for byte (``_write``),
and every case starts from one experiment that reads (``_base``) and changes one thing, so that each rule is met alone.
"""
import ast
import hashlib
import json
import math
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from core import experiments
from core.experiments import (SETTINGS, Box, Channel, Choice, ComponentSpec, Condition, Experiment,
                              ExperimentRefusal, Family, Fixed, Recording, default_experiment, experiment_text,
                              read_experiment)
from core.refusals import Refusal

REPO = Path(__file__).resolve().parents[1]

#: The hair bundle's acceptance experiment, as its file's values say it.
ACCEPTANCE = Experiment(
    name="acceptance",
    model="HAIRBUNDLEGATINGSPRING3D",
    about=("The typed 3D model's acceptance experiment: two spontaneous recordings and two driven at the entrained "
           "cell's tone."),
    frame_interval=0.001,
    channels=(Channel("x", "x", "x_scale", 0.0, 0.0),),
    conditions=(Condition("tone", (ComponentSpec("sin", "F", {"amp": 2e-12, "freq": 31.64, "phase": 0.0,
                                                               "offset": 0.0}, 1),)),),
    recordings=(Recording(None, 10.0), Recording(None, 10.0), Recording("tone", 10.0), Recording("tone", 10.0)),
    family=Family(spontaneous=(0, 8), conditions=(0, 12), repeats=(1, 6), components=(1, 2), recordings=(1, 32),
                  kinds={"sin": 1.0}, entry_points=("F",),
                  boxes={"sin": {"amp": Box(1e-13, 6e-12, "log"), "freq": Box(2.26, 226.0, "log"),
                                 "phase": Box(0.0, 2 * math.pi, "linear"), "offset": Fixed(0.0)}},
                  length=Box(1.0, 60.0, "log"), keep={"x": 1.0}))

TONE = {"kind": "sin", "entry_point": "F", "amp": 2e-12, "freq": 31.64, "phase": 0.0, "offset": 0.0}
STEP = {"kind": "step", "entry_point": "F", "amp": 1e-12, "onset": 1.0}
EXPONENTIAL = {"kind": "exponential", "entry_point": "F", "amp": 1e-12, "onset": 1.0, "tau": 2.0, "sign": 1}
AMP = {"lo": 1e-13, "hi": 6e-12, "scale": "log"}
ONSET = {"lo": 0.0, "hi": 5.0, "scale": "linear"}
TONE_BOXES = {"amp": AMP, "freq": {"lo": 2.26, "hi": 226.0, "scale": "log"},
              "phase": {"lo": 0.0, "hi": 2 * math.pi, "scale": "linear"}, "offset": {"value": 0.0}}
#: An experiment that reads: the acceptance experiment's channel and condition, one recording of each sort, in a family
#: that draws every kind, so that a case can change a component's kind and meet one rule alone.
BASE = {
    "schema_version": 1,
    "model": "HAIRBUNDLEGATINGSPRING3D",
    "frame_interval": 0.001,
    "channels": [{"name": "x", "expr": "x", "scale": "x_scale", "offset": 0.0, "noise": 0.0}],
    "conditions": [{"name": "tone", "components": [TONE]}],
    "recordings": [{"condition": None, "length": 10.0}, {"condition": "tone", "length": 10.0}],
    "family": {
        "spontaneous": [0, 8], "conditions": [0, 12], "repeats": [1, 6], "components": [1, 2], "recordings": [1, 32],
        "kinds": {"sin": 1.0, "step": 1.0, "triangular": 1.0, "exponential": 1.0},
        "entry_points": ["F"],
        "boxes": {"sin": TONE_BOXES, "step": {"amp": AMP, "onset": ONSET}, "triangular": TONE_BOXES,
                  "exponential": {"amp": AMP, "onset": ONSET, "tau": {"lo": 2.0, "hi": 20.0, "scale": "log"},
                                  "sign": {"choice": [1, -1]}}},
        "length": {"lo": 1.0, "hi": 60.0, "scale": "log"},
        "keep": {"x": 1.0},
    },
}


def _base() -> dict:
    """A fresh copy of ``BASE``. Through JSON, so that no two parts share one dict: a deep copy keeps the sharing that
    ``TONE_BOXES`` makes, and a change to the tone's boxes would change the triangle's as well."""
    return json.loads(json.dumps(BASE))


def _component(document, index=0) -> dict:
    """The first condition's component at ``index``."""
    return document["conditions"][0]["components"][index]


def _write(folder: Path, document, name="trial") -> Path:
    """``document`` written as JSON, or a text as it is, into ``folder``, byte for byte."""
    path = folder / f"{name}.json"
    text = document if isinstance(document, str) else json.dumps(document)
    path.write_bytes(text.encode("utf-8"))
    return path


def _refused(tmp_path, document) -> ExperimentRefusal:
    with pytest.raises(ExperimentRefusal) as refused:
        read_experiment(_write(tmp_path, document))
    return refused.value


def _places(refusal) -> list:
    return [problem.where for problem in refusal.problems]


def test_the_acceptance_experiment_reads_and_writes_itself_back():
    """The acceptance experiment reads as its values, and is its writer's own text: canonical JSON, two-space indent,
    the keys in the format's order, one line end at the end. Git on Windows may check a text file out with every line
    end a CRLF, so the file is its writer's text with LF line ends, or with every one a CRLF."""
    from core import config
    path = config.experiments_folder("HairBundleGatingSpring3D") / "acceptance.json"
    experiment = read_experiment(path)
    assert experiment == ACCEPTANCE
    assert experiment.family.boxes["sin"]["phase"].hi == 2 * math.pi == 6.283185307179586
    assert list(experiment.conditions[0].components[0].settings) == list(SETTINGS["sin"])
    text = experiment_text(experiment)
    assert path.read_bytes().decode("utf-8") in (text, text.replace("\n", "\r\n"))
    assert text.endswith("}\n") and not text.endswith("\n\n")
    assert text.splitlines()[:3] == ["{", '  "schema_version": 1,', '  "model": "HAIRBUNDLEGATINGSPRING3D",']
    document = json.loads(text)
    assert list(document) == ["schema_version", "model", "about", "frame_interval", "channels", "conditions",
                              "recordings", "family"]
    assert list(document["family"]) == ["spontaneous", "conditions", "repeats", "components", "recordings", "kinds",
                                        "entry_points", "boxes", "length", "keep"]
    assert list(document["channels"][0]) == ["name", "expr", "scale", "offset", "noise"]
    assert list(document["conditions"][0]["components"][0]) == ["kind", "entry_point", "amp", "freq", "phase",
                                                                "offset"]
    assert list(document["family"]["boxes"]["sin"]["amp"]) == ["lo", "hi", "scale"]


#: One change each, and the places of the problems it makes, in the order the reader names them.
CASES = [
    # the top level
    ("an unknown key at the top", lambda d: d.update(colour="red"), ["colour"]),
    ("a version that is not 1", lambda d: d.update(schema_version=2), ["schema_version"]),
    ("no model", lambda d: d.pop("model"), ["model"]),
    ("a description that is not text", lambda d: d.update(about=["two", "lines"]), ["about"]),
    ("a frame interval of 0", lambda d: d.update(frame_interval=0), ["frame_interval"]),
    ("a frame interval of -1", lambda d: d.update(frame_interval=-1), ["frame_interval"]),
    ("a frame interval of NaN, as text", lambda d: d.update(frame_interval="NaN"), ["frame_interval"]),
    ("a frame interval of NaN, as a number", lambda d: d.update(frame_interval=math.nan), ["frame_interval"]),
    ("a frame interval of infinity", lambda d: d.update(frame_interval=math.inf), ["frame_interval"]),
    # the channels
    ("an unknown key in a channel", lambda d: d["channels"][0].update(gain=2.0), ["channels[0].gain"]),
    ("no channel", lambda d: d.update(channels=[]), ["channels"]),
    ("a channel's name given twice", lambda d: d["channels"].append(dict(d["channels"][0])), ["channels[1].name"]),
    ("a channel's name that is no name", lambda d: d["channels"][0].update(name="x y"), ["channels[0].name"]),
    ("an expression that is not text", lambda d: d["channels"][0].update(expr=1), ["channels[0].expr"]),
    ("a scale of null", lambda d: d["channels"][0].update(scale=None), ["channels[0].scale"]),
    ("an offset that is neither a number nor a name", lambda d: d["channels"][0].update(offset="2 nm"),
     ["channels[0].offset"]),
    ("a negative noise", lambda d: d["channels"][0].update(noise=-1.0), ["channels[0].noise"]),
    ("a noise of NaN", lambda d: d["channels"][0].update(noise=math.nan), ["channels[0].noise"]),
    # the conditions and their components
    ("an unknown key in a condition", lambda d: d["conditions"][0].update(label="a"), ["conditions[0].label"]),
    ("a condition with no component", lambda d: d["conditions"][0].update(components=[]),
     ["conditions[0].components"]),
    ("a condition's name given twice", lambda d: d["conditions"].append(json.loads(json.dumps(d["conditions"][0]))),
     ["conditions[1].name"]),
    ("a condition no recording names", lambda d: d["conditions"].append({"name": "kick", "components": [STEP]}),
     ["conditions[1]"]),
    ("an unknown key in a component", lambda d: _component(d).update(width=1.0),
     ["conditions[0].components[0].width"]),
    ("an unknown kind", lambda d: d["conditions"][0].update(components=[{"kind": "square", "entry_point": "F",
                                                                         "amp": 1e-12}]),
     ["conditions[0].components[0].kind"]),
    ("a step with a frequency", lambda d: d["conditions"][0].update(components=[dict(STEP, freq=10.0)]),
     ["conditions[0].components[0].freq"]),
    ("a missing amplitude", lambda d: _component(d).pop("amp"), ["conditions[0].components[0].amp"]),
    ("a frequency of 0", lambda d: _component(d).update(freq=0.0), ["conditions[0].components[0].freq"]),
    ("a phase of NaN", lambda d: _component(d).update(phase=math.nan), ["conditions[0].components[0].phase"]),
    ("a negative onset", lambda d: d["conditions"][0].update(components=[dict(STEP, onset=-1.0)]),
     ["conditions[0].components[0].onset"]),
    ("a time constant of 0", lambda d: d["conditions"][0].update(components=[dict(EXPONENTIAL, tau=0.0)]),
     ["conditions[0].components[0].tau"]),
    ("an exponential with sign 2", lambda d: d["conditions"][0].update(components=[dict(EXPONENTIAL, sign=2)]),
     ["conditions[0].components[0].sign"]),
    ("a tone with a sign", lambda d: _component(d).update(sign=1), ["conditions[0].components[0].sign"]),
    ("an entry point that is no name", lambda d: _component(d).update(entry_point=""),
     ["conditions[0].components[0].entry_point"]),
    # the recordings
    ("an unknown key in a recording", lambda d: d["recordings"][0].update(rate=1000), ["recordings[0].rate"]),
    ("no recording", lambda d: d.update(recordings=[]), ["recordings"]),
    ("a recording without its condition", lambda d: d["recordings"][0].pop("condition"),
     ["recordings[0].condition"]),
    ("a recording of a condition the file does not hold", lambda d: d["recordings"][1].update(condition="tonee"),
     ["recordings[1].condition"]),
    # the family
    ("an unknown key in the family", lambda d: d["family"].update(drift=1.0), ["family.drift"]),
    ("a range whose lo is above its hi", lambda d: d["family"].update(spontaneous=[3, 1]), ["family.spontaneous"]),
    ("repeats from 0", lambda d: d["family"].update(repeats=[0, 6]), ["family.repeats"]),
    ("a range that is no pair", lambda d: d["family"].update(recordings=[1]), ["family.recordings"]),
    ("a range of fractions", lambda d: d["family"].update(conditions=[0, 2.5]), ["family.conditions"]),
    ("a kind weighed at 0", lambda d: d["family"]["kinds"].update(sin=0.0), ["family.kinds.sin"]),
    ("an unknown kind in the family", lambda d: d["family"]["kinds"].update(sine=1.0), ["family.kinds.sine"]),
    ("no entry point while conditions are drawn", lambda d: d["family"].update(entry_points=[]),
     ["family.entry_points"]),
    ("an entry point drawn twice", lambda d: d["family"]["entry_points"].append("F"), ["family.entry_points[1]"]),
    ("a kind drawn without its boxes", lambda d: d["family"]["boxes"].pop("triangular"),
     ["family.boxes.triangular"]),
    ("a box missing a setting", lambda d: d["family"]["boxes"]["sin"].pop("phase"), ["family.boxes.sin.phase"]),
    ("a box whose lo is its hi", lambda d: d["family"]["boxes"]["sin"].update(freq={"lo": 2.0, "hi": 2.0,
                                                                                     "scale": "log"}),
     ["family.boxes.sin.freq"]),
    ("a log box from 0", lambda d: d["family"]["boxes"]["sin"].update(amp={"lo": 0.0, "hi": 6e-12, "scale": "log"}),
     ["family.boxes.sin.amp"]),
    ("a scale neither linear nor log", lambda d: d["family"]["boxes"]["sin"]["amp"].update(scale="logarithmic"),
     ["family.boxes.sin.amp.scale"]),
    ("a box of frequencies from 0", lambda d: d["family"]["boxes"]["sin"].update(
        freq={"lo": 0.0, "hi": 226.0, "scale": "linear"}), ["family.boxes.sin.freq"]),
    ("a box that is neither a range nor a value", lambda d: d["family"]["boxes"]["sin"].update(amp=[1e-13, 6e-12]),
     ["family.boxes.sin.amp"]),
    ("a fixed sign of 2", lambda d: d["family"]["boxes"]["exponential"].update(sign={"value": 2}),
     ["family.boxes.exponential.sign.value"]),
    ("a choice of one sign twice", lambda d: d["family"]["boxes"]["exponential"].update(sign={"choice": [1, 1]}),
     ["family.boxes.exponential.sign.choice"]),
    ("a sign drawn from a range", lambda d: d["family"]["boxes"]["exponential"].update(
        sign={"lo": -1, "hi": 1, "scale": "linear"}), ["family.boxes.exponential.sign"]),
    ("a box of lengths from 0", lambda d: d["family"].update(length={"lo": 0.0, "hi": 60.0, "scale": "linear"}),
     ["family.length"]),
    ("a channel the family does not keep", lambda d: d["family"].update(keep={}), ["family.keep.x"]),
    ("a kept name that is no channel", lambda d: d["family"]["keep"].update(y=1.0), ["family.keep.y"]),
    ("a chance of keeping above 1", lambda d: d["family"]["keep"].update(x=1.5), ["family.keep.x"]),
    ("no channel always kept", lambda d: d["family"]["keep"].update(x=0.5), ["family.keep"]),
    # several at once
    ("three problems at once", lambda d: (d.update(colour="red", frame_interval=0),
                                          d["channels"][0].update(noise=-1.0)),
     ["colour", "frame_interval", "channels[0].noise"]),
]


@pytest.mark.parametrize("change, places", [case[1:] for case in CASES], ids=[case[0] for case in CASES])
def test_every_problem_is_named_by_its_place(tmp_path, change, places):
    """Each change makes exactly the problems listed, each named by its place in the file, its sentence opening with
    that place, all of them in one refusal whose field is the experiment: a value refused is not judged again by the
    rules that read it, so one slip is one problem."""
    assert read_experiment(_write(tmp_path, _base(), name="base")) is not None
    document = _base()
    change(document)
    refusal = _refused(tmp_path, document)
    assert isinstance(refusal, Refusal) and refusal.field == "experiment"
    assert _places(refusal) == places, refusal.message
    assert all(problem.message.startswith(f"{problem.where}: ") for problem in refusal.problems)
    count = f"{len(places)} problem{'' if len(places) == 1 else 's'}"
    assert refusal.message.splitlines() == [f"This experiment cannot be used: {count} in trial.json.",
                                            *(problem.message for problem in refusal.problems)]


def test_a_file_that_is_no_experiment_is_one_problem_of_the_whole_file(tmp_path):
    """What is wrong with the file itself is one problem with no place: no file, no UTF-8 text, no JSON, and JSON that
    holds no object. A key given twice is named: JSON's own reader would keep the last without a word."""
    latin = tmp_path / "latin.json"
    latin.write_bytes('{"about": "é"}'.encode("latin-1"))
    for make, words in ((lambda: tmp_path / "missing.json", "was not found"), (lambda: latin, "UTF-8"),
                        (lambda: _write(tmp_path, "{"), "is not JSON"),
                        (lambda: _write(tmp_path, json.dumps([BASE])), "must hold one JSON object")):
        with pytest.raises(ExperimentRefusal) as refused:
            read_experiment(make())
        assert _places(refused.value) == [None] and words in refused.value.problems[0].message, refused.value.message
    twice = json.dumps(_base()).replace('"model": ', '"model": "SHM", "model": ', 1)
    assert _places(_refused(tmp_path, twice)) == ["model"]


def test_a_byte_order_mark_is_read_past(tmp_path):
    """Notepad can save UTF-8 with a byte-order mark; the file reads as it would without one."""
    path = tmp_path / "marked.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(_base()).encode("utf-8"))
    assert read_experiment(path) == replace(read_experiment(_write(tmp_path, _base())), name="marked")


def _lasting(length) -> dict:
    """The tone's recording at ``length``, in a family whose lengths reach down to one frame."""
    document = _base()
    document["family"]["length"] = {"lo": 0.001, "hi": 60.0, "scale": "log"}
    document["recordings"][1]["length"] = length
    return document


def test_a_recording_is_a_whole_number_of_frames(tmp_path):
    """A recording holds a whole number of frames, at least two: a length between two frames would be cut to the
    shorter one without a word, and one frame is no recording. So 10.0005 s at a frame of 1 ms, one frame and no length
    at all are refused, naming the recording's length; 10 s and two frames are read as they are. The count is held to
    a billionth of itself, not to exact division: 0.043 s divides to just under 43 frames and is read, as 43, and
    10 s + 2e-8 s, two hundred-thousandths of a frame past 10,000, is refused."""
    for length, words in ((10.0005, "not a whole number of frames"), (0.001, "at least 2"), (0, "above 0"),
                          (10 + 2e-8, "not a whole number of frames")):
        refusal = _refused(tmp_path, _lasting(length))
        assert _places(refusal) == ["recordings[1].length"], (length, refusal.message)
        assert words in refusal.problems[0].message, refusal.message
    for length in (10.0, 0.002):
        assert read_experiment(_write(tmp_path, _lasting(length))).recordings[1].length == length
    assert 0.043 / 0.001 < 43 and round(0.043 / 0.001) == 43
    assert read_experiment(_write(tmp_path, _lasting(0.043))).recordings[1].length == 0.043


def _kicked(component, *lengths) -> dict:
    """A second condition, ``kick``, of the one ``component``, recorded once for each of ``lengths``, in a family whose
    onsets reach 20 s."""
    document = _base()
    document["conditions"].append({"name": "kick", "components": [component]})
    document["recordings"] += [{"condition": "kick", "length": length} for length in lengths]
    for kind in ("step", "exponential"):
        document["family"]["boxes"][kind]["onset"] = {"lo": 0.0, "hi": 20.0, "scale": "linear"}
    return document


def test_an_onset_lies_inside_every_recording_of_its_condition(tmp_path):
    """A step's or an exponential's onset at or past the end of a recording of its condition drives nothing that
    recording holds, so it is refused, naming the condition and the recording; one recording too short is enough. A
    negative onset is refused as well, before the recording is thought of."""
    refusal = _refused(tmp_path, _kicked(dict(STEP, onset=10.0), 10.0))
    assert _places(refusal) == ["conditions[1].components[0].onset"]
    assert "'kick'" in refusal.problems[0].message and "recordings[2]" in refusal.problems[0].message
    read = read_experiment(_write(tmp_path, _kicked(dict(STEP, onset=9.999), 10.0)))
    assert read.conditions[1].components[0].settings["onset"] == 9.999
    refusal = _refused(tmp_path, _kicked(dict(STEP, onset=15.0), 20.0, 10.0))
    assert _places(refusal) == ["conditions[1].components[0].onset"] and "recordings[3]" in refusal.message
    assert _places(_refused(tmp_path, _kicked(dict(EXPONENTIAL, onset=10.0), 10.0))) == [
        "conditions[1].components[0].onset"]
    assert _places(_refused(tmp_path, _kicked(dict(STEP, onset=-1.0), 10.0))) == ["conditions[1].components[0].onset"]


def _rising(length, onset, tau, sign) -> dict:
    """A second condition, ``rise``, of one exponential, recorded once for ``length``, in a family whose exponential
    boxes fix its onset, time constant and sign at its own."""
    document = _base()
    document["conditions"].append({"name": "rise", "components": [dict(EXPONENTIAL, onset=onset, tau=tau,
                                                                       sign=sign)]})
    document["recordings"].append({"condition": "rise", "length": length})
    document["family"]["boxes"]["exponential"].update(onset={"value": onset}, tau={"value": tau}, sign={"value": sign})
    return document


def _drawn(tau_lo, sign) -> dict:
    """No exponential in the experiment's own conditions, and a family that draws one at an onset of 0 and a time
    constant from ``tau_lo``, with ``sign``'s box, over its recordings of up to 60 s."""
    document = _base()
    document["family"]["boxes"]["exponential"].update(onset={"value": 0.0},
                                                      tau={"lo": tau_lo, "hi": 10.0 * tau_lo, "scale": "log"},
                                                      sign=sign)
    return document


def test_a_growing_exponential_is_bounded(tmp_path):
    """A growing exponential may grow by at most e^50 within a recording, so that the drive stays a finite number: 60 s
    from an onset of 0 at a time constant of 1 s is e^60, and is refused in the condition that holds it and in the
    family's boxes, which hold it too; in the boxes alone it is refused there, whether the sign is fixed at 1 or drawn.
    At a time constant of 2 s it is e^30 and is read, and a decaying one is read at any time constant. The bound itself
    is e^50, in the condition and in the boxes alike: at a time constant of 1 s, a longest recording of 50 s grows by
    exactly e^50 and is read, and one of 50.001 s is refused, in both places, and in the boxes alone."""
    refusal = _refused(tmp_path, _rising(60.0, 0.0, 1.0, 1))
    assert _places(refusal) == ["conditions[1].components[0]", "family.boxes.exponential"]
    assert "'rise'" in refusal.problems[0].message and "e^60" in refusal.problems[0].message
    for sign in ({"value": 1}, {"choice": [1, -1]}):
        assert _places(_refused(tmp_path, _drawn(1.0, sign))) == ["family.boxes.exponential"], sign
    for document in (_rising(60.0, 0.0, 2.0, 1), _rising(60.0, 0.0, 1.0, -1), _drawn(2.0, {"value": 1}),
                     _drawn(1.0, {"value": -1})):
        assert read_experiment(_write(tmp_path, document)) is not None
    for longest in (50.0, 50.001):
        rising, drawn = _rising(longest, 0.0, 1.0, 1), _drawn(1.0, {"value": 1})
        for document in (rising, drawn):
            document["family"]["length"]["hi"] = longest           # the longest recording either can hold
        if longest == 50.0:
            assert read_experiment(_write(tmp_path, rising)) is not None, "growth of exactly e^50 was refused"
            assert read_experiment(_write(tmp_path, drawn)) is not None, "growth of exactly e^50 was refused"
        else:
            assert _places(_refused(tmp_path, rising)) == ["conditions[1].components[0]", "family.boxes.exponential"]
            assert _places(_refused(tmp_path, drawn)) == ["family.boxes.exponential"]


def _with_kinds_of_sin_alone(document):
    document["family"]["kinds"] = {"sin": 1.0}
    _component(document)["kind"] = "triangular"


def _exponential_decaying_in_a_growing_box(document):
    document["conditions"][0]["components"] = [dict(EXPONENTIAL, sign=-1)]
    document["family"]["boxes"]["exponential"]["sign"] = {"value": 1}


#: One change each, the place the stated design leaves its family at, and words the sentence says.
OUTSIDE = [
    ("three spontaneous recordings against at most two", lambda d: (
        d["family"].update(spontaneous=[0, 2]),
        d.update(recordings=[{"condition": None, "length": 10.0}] * 3 + [{"condition": "tone", "length": 10.0}])),
     "recordings", "family.spontaneous"),
    ("an amplitude above its box", lambda d: _component(d).update(amp=1e-11), "conditions[0].components[0].amp",
     "family.boxes.sin.amp"),
    ("a kind the family does not draw", _with_kinds_of_sin_alone, "conditions[0].components[0].kind",
     "family.kinds"),
    ("an entry point the family does not draw", lambda d: _component(d).update(entry_point="F_y"),
     "conditions[0].components[0].entry_point", "family.entry_points"),
    ("a setting other than its fixed value", lambda d: _component(d).update(offset=1e-13),
     "conditions[0].components[0].offset", "family.boxes.sin.offset"),
    ("a sign outside its box", _exponential_decaying_in_a_growing_box, "conditions[0].components[0].sign",
     "family.boxes.exponential.sign"),
    ("a length outside the box of lengths", lambda d: d["recordings"][0].update(length=70.0), "recordings[0].length",
     "family.length"),
    ("a condition recorded more often than it repeats", lambda d: d["recordings"].extend(
        [{"condition": "tone", "length": 10.0}] * 6), "conditions[0]", "family.repeats"),
    ("more components than a condition holds", lambda d: d["conditions"][0].update(components=[TONE] * 3),
     "conditions[0].components", "family.components"),
    ("more conditions than the family draws", lambda d: d["family"].update(conditions=[0, 0]), "conditions",
     "family.conditions"),
    ("more recordings than the family draws", lambda d: d["family"].update(recordings=[1, 1]), "recordings",
     "family.recordings"),
]


@pytest.mark.parametrize("change, place, words", [case[1:] for case in OUTSIDE], ids=[case[0] for case in OUTSIDE])
def test_the_stated_design_lies_inside_its_family(tmp_path, change, place, words):
    """The experiment's own recordings are one of the designs its family draws: their counts within its ranges, every
    component's kind, entry point and settings inside its boxes, and every length inside its box of lengths. Each is
    refused at the place of the experiment's own that leaves the family, naming the part of the family it leaves."""
    document = _base()
    change(document)
    refusal = _refused(tmp_path, document)
    assert _places(refusal) == [place], refusal.message
    assert words in refusal.problems[0].message, refusal.message


def test_the_default_experiment_is_spontaneous_and_round_trips(tmp_path):
    """Any model's first experiment: its first variable at the model's x_scale, one spontaneous recording of 10 s, and a
    family of 1 to 8 spontaneous recordings of 1 to 60 s, drawn log-uniformly, with no condition. Its frame and its
    lengths are the configuration's, which the module, reading no configuration, holds as literals."""
    from core import config
    default = default_experiment("SHM", "x")
    text = experiment_text(default)
    path = tmp_path / f"{default.name}.json"
    path.write_bytes(text.encode("utf-8"))
    assert read_experiment(path) == default
    assert default.model == "SHM"
    assert default.channels == (Channel("x", "x", "x_scale", 0.0, 0.0),)
    assert default.conditions == ()
    assert default.recordings == (Recording(None, 10.0),)
    family = default.family
    assert (family.spontaneous, family.recordings, family.conditions) == ((1, 8), (1, 8), (0, 0))
    assert (family.kinds, family.entry_points, family.boxes, family.keep) == ({}, (), {}, {"x": 1.0})
    assert default.frame_interval == config.DT_EXP_S
    assert family.length == Box(config.T_MIN_EXP_S, config.T_MAX_EXP_S, "log")
    assert default_experiment("HairBundleGatingSpring3D", "y").channels == (Channel("y", "y", "x_scale", 0.0, 0.0),)


def test_the_acceptance_experiment_lives_in_its_model_s_folder(tmp_path):
    """The acceptance experiment stands in the typed 3D model's own folder of experiments and reads there. A copy in
    another model's folder of experiments is refused, naming the model: a file stands in its own model's folder. A file
    that stands in no folder of experiments is not judged by its folder."""
    from core import config
    its_file = config.experiments_folder("HairBundleGatingSpring3D") / "acceptance.json"
    assert its_file.is_file()
    assert read_experiment(its_file).model == "HAIRBUNDLEGATINGSPRING3D"
    for folder, refused in (("shm", True), ("HairBundleGatingSpring3D", False)):
        copy = tmp_path / folder / "experiments" / "acceptance.json"
        copy.parent.mkdir(parents=True)
        shutil.copyfile(its_file, copy)
        if refused:
            with pytest.raises(ExperimentRefusal) as refusal:
                read_experiment(copy)
            assert _places(refusal.value) == ["model"] and "'shm'" in refusal.value.problems[0].message
        else:
            assert read_experiment(copy) == ACCEPTANCE
    loose = tmp_path / "acceptance.json"
    shutil.copyfile(its_file, loose)
    assert read_experiment(loose) == ACCEPTANCE


def test_the_hair_bundles_four_experiments_of_one_variable_load_with_their_counts():
    """Beside the acceptance experiment, the typed 3D model's folder holds four of one variable: the development
    experiment, the acceptance experiment with its family's recordings 1 to 10 s long; and three designs of that family,
    each an experiment whose recordings are the design and whose family is the development family, so that the reader
    checks the design is one of its family's: two spontaneous recordings; the acceptance experiment's four; and the
    largest, 32 recordings, 8 spontaneous and 24 driven, two at each of 12 tones of 2 pN on F, their frequencies
    log-spaced from 2.26 to 226 Hz to four significant figures. Every recording is 10 s long, and each file is its
    writer's text, with LF line ends or with every one a CRLF."""
    from core import config
    folder = config.experiments_folder("HairBundleGatingSpring3D")
    names = ("development", "spontaneous-pair", "bench", "largest")
    read = {name: read_experiment(folder / f"{name}.json") for name in names}
    development = read["development"]
    assert development.family == replace(ACCEPTANCE.family, length=Box(1.0, 10.0, "log"))
    assert replace(development, name="acceptance", about=ACCEPTANCE.about, family=ACCEPTANCE.family) == ACCEPTANCE
    for name, experiment in read.items():
        text = experiment_text(experiment)
        assert (folder / f"{name}.json").read_bytes().decode("utf-8") in (text, text.replace("\n", "\r\n")), name
        assert (experiment.name, experiment.model, experiment.family) == (name, ACCEPTANCE.model, development.family)
        assert (experiment.channels, experiment.frame_interval) == (ACCEPTANCE.channels, 0.001), name
        assert {recording.length for recording in experiment.recordings} == {10.0}, name
        assert experiment.about and experiment.about != ACCEPTANCE.about, name
    counts = {name: (len(experiment.recordings), sum(one.condition is None for one in experiment.recordings))
              for name, experiment in read.items()}
    assert counts == {"development": (4, 2), "spontaneous-pair": (2, 2), "bench": (4, 2), "largest": (32, 8)}
    assert read["spontaneous-pair"].conditions == ()
    assert (read["bench"].conditions, read["bench"].recordings) == (ACCEPTANCE.conditions, ACCEPTANCE.recordings)
    largest = read["largest"]
    frequencies = [float(f"{2.26 * 100 ** (i / 11):.4g}") for i in range(12)]
    assert (frequencies[0], frequencies[-1]) == (2.26, 226.0)
    assert largest.conditions == tuple(
        Condition(f"tone_{i + 1:02d}", (ComponentSpec("sin", "F", {"amp": 2e-12, "freq": frequency, "phase": 0.0,
                                                                   "offset": 0.0}, 1),))
        for i, frequency in enumerate(frequencies))
    assert largest.recordings == (Recording(None, 10.0),) * 8 + tuple(
        Recording(f"tone_{i:02d}", 10.0) for i in range(1, 13) for _ in range(2))


def test_the_development_experiment_of_two_variables_is_developments_with_p_kept_half_the_time():
    """The hair bundle's development experiment of two variables, read through the reader: the development experiment's
    channel, the position, and beside it the open probability ``p``, its expression ``p``, at a scale of 1 and an offset
    of 0, with a measurement noise of 0.05; its family keeps the position in every design and ``p`` in half of them,
    and is otherwise development's, as are its conditions, its recordings and its frame interval; so it draws both
    variables and the position alone. The file is its writer's text, with LF line ends or with every one a CRLF."""
    from core import config
    folder = config.experiments_folder("HairBundleGatingSpring3D")
    two, development = read_experiment(folder / "development-two.json"), _development()
    assert two.channels == development.channels + (Channel("p", "p", None, 0.0, 0.05),)
    assert two.family.keep == {"x": 1.0, "p": 0.5} and tuple(two.family.keep) == ("x", "p")
    assert replace(two.family, keep=development.family.keep) == development.family
    assert (two.name, two.model, two.frame_interval) == ("development-two", development.model,
                                                         development.frame_interval)
    assert (two.conditions, two.recordings) == (development.conditions, development.recordings)
    assert two.about and two.about != development.about
    assert experiments.drawn_subsets(two) == (("x", "p"), ("x",))
    text = experiment_text(two)
    assert (folder / "development-two.json").read_bytes().decode("utf-8") in (text, text.replace("\n", "\r\n"))


def test_each_pass_rule_design_has_a_twin_of_two_variables_with_the_same_recordings():
    """Each of the pass rule's designs has a twin of two variables, ``<design>-two``: the same conditions and the same
    recordings, as many and as many of them spontaneous, recording the channels of the development experiment of two
    variables under its family, which keeps the position in every design and the open probability in half of them;
    each file its writer's text."""
    from core import config
    from core.SBI import set_pass_rule
    folder = config.experiments_folder("HairBundleGatingSpring3D")
    two = read_experiment(folder / "development-two.json")
    assert set_pass_rule.DESIGNS == ("spontaneous-pair", "bench", "largest")

    def counted(experiment):
        return len(experiment.recordings), sum(one.condition is None for one in experiment.recordings)

    for name in set_pass_rule.DESIGNS:
        design, twin = read_experiment(folder / f"{name}.json"), read_experiment(folder / f"{name}-two.json")
        assert (twin.name, twin.model, twin.frame_interval) == (f"{name}-two", two.model, two.frame_interval), name
        assert (twin.conditions, twin.recordings) == (design.conditions, design.recordings), name
        assert counted(twin) == counted(design), name
        assert (twin.channels, twin.family) == (two.channels, two.family), name
        assert twin.family.keep == {"x": 1.0, "p": 0.5}, name
        assert twin.about and twin.about not in (design.about, two.about), name
        text = experiment_text(twin)
        assert (folder / f"{name}-two.json").read_bytes().decode("utf-8") in (text, text.replace("\n", "\r\n")), name


def test_the_writer_refuses_what_it_could_not_read_back():
    """``experiment_text`` reads its own text back: what the reader would refuse, or read as something else, is a
    refusal and no text. A list where the experiment holds a tuple, a frame interval that is no number, a sign on a
    kind that has none, and a value JSON cannot write."""
    tone = ACCEPTANCE.conditions[0]
    cases = (
        (replace(ACCEPTANCE, channels=list(ACCEPTANCE.channels)), "channels"),
        (replace(ACCEPTANCE, frame_interval=math.nan), "frame_interval"),
        (replace(ACCEPTANCE, conditions=(replace(tone, components=(replace(tone.components[0], sign=-1),)),)),
         "conditions[0]"),
        (replace(ACCEPTANCE, channels=(Channel("x", "x", "x_scale", object()),)), None),
    )
    for experiment, place in cases:
        with pytest.raises(ExperimentRefusal) as refused:
            experiment_text(experiment)
        assert refused.value.field == "experiment"
        assert _places(refused.value) == [place], refused.value.message
        assert refused.value.message.startswith("This experiment cannot be written: 1 problem.")


def test_each_kind_holds_its_settings(tmp_path):
    """The settings of each kind, in the order a file writes them; an exponential's sign stands apart, a key of its
    component in the file and a field of its own in code, 1 for every other kind. The kinds are the drive's carriers.
    A sign drawn from a choice reads as the choice's signs."""
    from core import forcing
    assert SETTINGS == {"sin": ("amp", "freq", "phase", "offset"), "step": ("amp", "onset"),
                        "triangular": ("amp", "freq", "phase", "offset"), "exponential": ("amp", "onset", "tau")}
    assert tuple(SETTINGS) == forcing.FORCE_KINDS
    document = _base()
    document["conditions"][0]["components"] = [dict(EXPONENTIAL, sign=-1), STEP]
    read = read_experiment(_write(tmp_path, document))
    exponential, step = read.conditions[0].components
    assert exponential == ComponentSpec("exponential", "F", {"amp": 1e-12, "onset": 1.0, "tau": 2.0}, -1)
    assert step == ComponentSpec("step", "F", {"amp": 1e-12, "onset": 1.0}, 1)
    assert read.family.boxes["exponential"]["sign"] == Choice((1, -1))


def test_reading_an_experiment_imports_no_torch():
    """The reader costs the standard library and the registry, so that a front end can read an experiment before torch
    is imported. Two pins: every import statement of the file, closed to those, and a fresh interpreter that imports it
    holding neither torch, nor the toolkit, nor the configuration, which imports torch. The subprocess is the real pin:
    in this process they are long since loaded."""
    tree = ast.parse((REPO / "core" / "experiments.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "written out in full, so this list reads what the file reads"
            imported.add(node.module)
    assert "core.refusals" in imported
    assert {name.split(".")[0] for name in imported - {"core.refusals"}} <= set(sys.stdlib_module_names), imported
    probe = ("import sys; import core.experiments; "
             "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'PySide6') or m == 'core.config'); "
             "sys.exit(repr(bad) if bad else 0)")
    result = subprocess.run([sys.executable, "-c", probe], cwd=str(REPO), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


# ── the variables a stage reads, and those a family draws ────────────────────────────────────────────────────────────
def _recording(names, keep) -> Experiment:
    """The acceptance experiment recording the variables ``names``, in their order, each its own expression and the
    position at its scale, its family keeping each at its chance in ``keep``."""
    channels = tuple(Channel(name, name, "x_scale" if name == "x" else None, 0.0, 0.0) for name in names)
    return replace(ACCEPTANCE, channels=channels, family=replace(ACCEPTANCE.family, keep=dict(keep)))


def test_a_subset_is_the_names_given_in_the_channels_order_and_every_channel_by_default():
    """A subset of an experiment's variables is named when a stage runs: none named is every channel's name, in the
    channels' order; the names given are given back in the channels' order, whatever the order they are given in."""
    three = _recording(("x", "p", "q"), {"x": 1.0, "p": 0.5, "q": 0.5})
    assert experiments.subset_of(three, None) == ("x", "p", "q")
    assert experiments.subset_of(three, ["q", "x"]) == ("x", "q")
    assert experiments.subset_of(three, ("p",)) == ("p",)
    assert experiments.subset_of(three, ["q", "p", "x"]) == ("x", "p", "q")
    assert experiments.subset_of(ACCEPTANCE, None) == ("x",) == experiments.subset_of(ACCEPTANCE, ["x"])


def test_a_subset_naming_no_channel_or_one_twice_or_none_is_refused():
    """A subset that names a variable the experiment does not record, names one twice, or names none is a ValueError
    saying which and naming the experiment's variables; and so is one name given as a text, whose letters would read as
    names."""
    two = _recording(("x", "p"), {"x": 1.0, "p": 0.5})
    for named, words in ((["x", "q"], "'q'"), (["p", "x", "p"], "'p' is named twice"), ([], "no variable was named"),
                         ((), "no variable was named"), ("xp", "list of")):
        with pytest.raises(ValueError, match=words) as refused:
            experiments.subset_of(two, named)
        assert "x and p" in str(refused.value), (named, str(refused.value))


def test_the_subsets_drawn_hold_every_channel_kept_at_1():
    """The subsets a family's chances can draw: each holds every channel kept at 1, with one of the sets of those kept
    below it; the whole set first, then fewer variables, ties in the channels' order, each subset in the channels'
    order. The hair bundle's development experiment draws its position alone; one that keeps the open probability half
    the time draws both and the position alone, and never the open probability alone."""
    assert experiments.drawn_subsets(_development()) == (("x",),)
    assert experiments.drawn_subsets(_recording(("x", "p"), {"x": 1.0, "p": 0.5})) == (("x", "p"), ("x",))
    assert experiments.drawn_subsets(_recording(("x", "p", "q"), {"x": 1.0, "p": 0.5, "q": 0.25})) == (
        ("x", "p", "q"), ("x", "p"), ("x", "q"), ("x",))
    assert experiments.drawn_subsets(_recording(("x", "p", "q"), {"x": 0.5, "p": 1.0, "q": 1.0})) == (
        ("x", "p", "q"), ("p", "q"))
    assert experiments.drawn_subsets(_recording(("x", "p"), {"x": 1.0, "p": 1.0})) == (("x", "p"),)


def test_keep_is_read_in_the_channels_order_whatever_the_files_order(tmp_path):
    """A family's chances are read in the order of the experiment's channels, whatever order its file gives them in, so
    that the family's variables, ``tuple(family.keep)``, are the channels in their order; and the writer writes them
    so."""
    document = _base()
    document["channels"].append({"name": "p", "expr": "p", "offset": 0.0, "noise": 0.05})
    document["family"]["keep"] = {"p": 0.5, "x": 1.0}
    read = read_experiment(_write(tmp_path, document))
    assert tuple(read.family.keep) == ("x", "p") and read.family.keep == {"x": 1.0, "p": 0.5}
    assert list(json.loads(experiment_text(read))["family"]["keep"]) == ["x", "p"]


# ── the bench experiment, from a table of recordings ─────────────────────────────────────────────────────────────────
def _development():
    from core import config
    return read_experiment(config.experiments_folder("HairBundleGatingSpring3D") / "development.json")


def _bench_rows():
    """A table of four bench recordings at frames of 1 ms: a spontaneous one of 10 s, two at a tone of 31.64 Hz of 2 pN
    on F, of 10 s and 5 s, and one of 8 s at two tones, 100 Hz of 1 pN at a phase of 0.5 rad and 10 Hz of 3 pN."""
    from core.experiments import BenchRecording, Tone
    return [BenchRecording("quiet.npy", 10_000, (), 0.001),
            BenchRecording("a.npy", 10_000, (Tone(31.64, 2e-12),), 0.001),
            BenchRecording("b.npy", 5_000, (Tone(31.64, 2e-12),), 0.001),
            BenchRecording("c.npy", 8_000, (Tone(100.0, 1e-12, 0.5), Tone(10.0, 3e-12)), 0.001)]


def test_a_bench_experiment_is_written_from_a_table_in_canonical_form(tmp_path):
    """A table of bench recordings is an experiment of its own: one condition a distinct drive, each tone a ``sin`` on
    the family's entry point, its offset 0, named ``tone_<hz>`` for one tone and ``tones_<hz>_<hz>`` for several, the
    frequencies from the lowest, a point written p; two recordings at one drive share its condition and a spontaneous
    one has none; each length the recording's frames times the training's frame interval. A second drive of the same
    frequencies is named apart. Written, it is its file's canonical text, and reads back equal."""
    from core.experiments import BenchRecording, Tone, bench_experiment, write_bench_experiment
    trained_for = _development()
    experiment = bench_experiment("bench_1", trained_for=trained_for, recordings=_bench_rows())
    tone = Condition("tone_31p64", (ComponentSpec("sin", "F", {"amp": 2e-12, "freq": 31.64, "phase": 0.0,
                                                               "offset": 0.0}, 1),))
    two = Condition("tones_10_100", (ComponentSpec("sin", "F", {"amp": 3e-12, "freq": 10.0, "phase": 0.0, "offset": 0.0},
                                                   1),
                                     ComponentSpec("sin", "F", {"amp": 1e-12, "freq": 100.0, "phase": 0.5,
                                                                "offset": 0.0}, 1)))
    assert experiment.conditions == (tone, two)
    assert experiment.recordings == (Recording(None, 10.0), Recording("tone_31p64", 10.0),
                                     Recording("tone_31p64", 5.0), Recording("tones_10_100", 8.0))
    assert (experiment.name, experiment.model) == ("bench_1", trained_for.model)
    path = write_bench_experiment(experiment, tmp_path / "bench")
    assert path == tmp_path / "bench" / "bench_1.json"
    assert path.read_bytes().decode("utf-8") == experiment_text(experiment)
    assert read_experiment(path) == experiment
    louder = bench_experiment("bench_2", trained_for=trained_for,
                              recordings=[*_bench_rows(), BenchRecording("d.npy", 2_000, (Tone(31.64, 4e-12),), 0.001)])
    assert [condition.name for condition in louder.conditions] == ["tone_31p64", "tones_10_100", "tone_31p64_v2"]
    assert louder.recordings[-1] == Recording("tone_31p64_v2", 2.0)
    assert read_experiment(write_bench_experiment(louder, tmp_path / "bench")) == louder


def test_the_same_bench_experiment_is_reused_and_another_of_its_name_refused(tmp_path):
    """Written again, the same experiment finds its own text there, with LF line ends or every one a CRLF, and is reused:
    nothing is written. Another experiment of the same name is refused under the observation's name, whose name it
    takes, the file left as it was."""
    from core.experiments import BenchRecording, bench_experiment, write_bench_experiment
    experiment = bench_experiment("bench_1", trained_for=_development(), recordings=_bench_rows())
    folder = tmp_path / "bench"
    path = write_bench_experiment(experiment, folder)
    written = path.read_bytes()
    stamp = path.stat().st_mtime_ns
    assert write_bench_experiment(experiment, folder) == path
    assert path.read_bytes() == written and path.stat().st_mtime_ns == stamp
    path.write_bytes(written.replace(b"\n", b"\r\n"))
    crlf = path.read_bytes()
    assert write_bench_experiment(experiment, folder) == path and path.read_bytes() == crlf
    other = bench_experiment("bench_1", trained_for=_development(),
                             recordings=[BenchRecording("quiet.npy", 2_000, (), 0.001)])
    with pytest.raises(Refusal) as refused:
        write_bench_experiment(other, folder)
    assert refused.value.field == "observation_name" and "'bench_1'" in str(refused.value), str(refused.value)
    assert path.read_bytes() == crlf
    assert sorted(one.name for one in folder.iterdir()) == ["bench_1.json"]


def test_a_bench_experiment_holds_the_trainings_channel_interval_and_family():
    """A bench experiment records the channel the training recorded, at its frame interval, and its family is the
    training's, so that a design of it is checked against the family the posterior was trained on; its tones are on
    the family's entry point. The training's own conditions and recordings are not carried."""
    from core.experiments import BenchRecording, Tone, bench_experiment
    development = _development()
    trained_for = replace(development, name="trained", channels=(Channel("x", "x", "x_scale", 0.0, 0.5),),
                          family=replace(development.family, entry_points=("F",), length=Box(1.0, 20.0, "log")))
    experiment = bench_experiment("bench_3", trained_for=trained_for,
                                  recordings=[BenchRecording("a.npy", 15_000, (Tone(31.64, 2e-12),), 0.001)])
    assert experiment.channels == trained_for.channels
    assert experiment.frame_interval == trained_for.frame_interval == 0.001
    assert experiment.family == trained_for.family
    assert [component.entry_point for condition in experiment.conditions for component in condition.components] == ["F"]
    assert experiment.recordings == (Recording("tone_31p64", 15.0),)
    assert experiment.about and experiment.about != development.about
    experiment_text(experiment)


def test_the_bench_folder_is_not_a_family_of_the_models_top_folder(tmp_path, monkeypatch):
    """The bench experiments stand in the ``bench`` folder inside the model's folder of experiments: a listing of the
    model's experiments, which reads that folder alone and not the folders inside it, holds none of them. A bench
    experiment written there reads back, its folder not taken for a model's."""
    from core import config
    from core.experiments import BENCH_FOLDER, bench_experiment, write_bench_experiment
    development = _development()
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path)
    model = "HairBundleGatingSpring3D"
    assert config.bench_experiments_folder(model) == config.experiments_folder(model) / BENCH_FOLDER
    assert BENCH_FOLDER == "bench"
    top = config.experiments_folder(model)
    top.mkdir(parents=True)
    (top / "development.json").write_bytes(experiment_text(development).encode("utf-8"))
    experiment = bench_experiment("bench_1", trained_for=development, recordings=_bench_rows())
    path = write_bench_experiment(experiment, config.bench_experiments_folder(model))
    assert path.parent == top / "bench" and read_experiment(path) == experiment
    assert sorted(one.name for one in top.glob("*.json")) == ["development.json"]


def test_a_bench_row_at_another_frame_interval_is_refused_naming_its_place(tmp_path):
    """The training read its recordings at its own frame interval, so a row of the table at another is refused under
    the recordings, naming the row by its place, from 1, and its file, with both intervals; nothing is written. A row
    at the training's interval up to its last bits is taken. So are a row of fewer than two frames, and a row of
    tones on a family that drives no entry point, each refused naming its place. Its writer holds a table to the
    family's lengths, whatever its intervals: a recording longer than the family draws is refused under the experiment,
    and its folder is left empty."""
    from core.experiments import BenchRecording, Tone, bench_experiment, write_bench_experiment
    trained_for = _development()
    rows = _bench_rows()
    rows[1] = replace(rows[1], frame_interval=0.002)
    with pytest.raises(Refusal) as refused:
        bench_experiment("bench_1", trained_for=trained_for, recordings=rows)
    said = str(refused.value)
    assert refused.value.field == "recordings" and "Recording 2 ('a.npy')" in said, said
    assert "0.002" in said and "0.001" in said, said
    rows[1] = replace(rows[1], frame_interval=0.001 * (1 + 1e-12))
    assert bench_experiment("bench_1", trained_for=trained_for, recordings=rows).recordings[1].length == 10.0
    for bad, place in (([BenchRecording("q.npy", 1, (), 0.001)], "Recording 1 ('q.npy')"),
                       ([BenchRecording("q.npy", 100, (), 0.001), BenchRecording("t.npy", 100.5, (), 0.001)],
                        "Recording 2 ('t.npy')")):
        with pytest.raises(Refusal) as refused:
            bench_experiment("bench_1", trained_for=trained_for, recordings=bad)
        assert refused.value.field == "recordings" and place in str(refused.value), str(refused.value)
    quiet = replace(trained_for, family=replace(trained_for.family, entry_points=(), kinds={}, boxes={},
                                                conditions=(0, 0)))
    with pytest.raises(Refusal) as refused:
        bench_experiment("bench_1", trained_for=quiet,
                         recordings=[BenchRecording("q.npy", 2_000, (), 0.001),
                                     BenchRecording("t.npy", 2_000, (Tone(31.64, 2e-12),), 0.001)])
    assert refused.value.field == "recordings" and "Recording 2 ('t.npy')" in str(refused.value), str(refused.value)
    folder = tmp_path / "bench"
    folder.mkdir()
    longer = bench_experiment("bench_1", trained_for=trained_for,
                              recordings=[BenchRecording("long.npy", 12_000, (), 0.001)])
    with pytest.raises(ExperimentRefusal) as refused:
        write_bench_experiment(longer, folder)
    assert refused.value.field == "experiment", str(refused.value)
    assert list(folder.iterdir()) == [], "a refused bench experiment left a file"


@pytest.mark.parametrize("interval, length, frames, end, past", [
    (0.001, Box(0.23, 2.3, "log"), 2_300, 2.3, 2_301), (0.001, Box(0.07, 0.7, "log"), 700, 0.7, 701),
    (0.001, Box(0.51, 5.1, "log"), 5_100, 5.1, 5_101), (0.001, Fixed(2.3), 2_300, 2.3, 2_301),
    (1 / 3000, Box(1.1, 11.0, "log"), 3_300, 1.1, 3_299)])
def test_a_bench_recording_as_long_as_an_end_of_the_range_is_taken(interval, length, frames, end, past):
    """A recording of as many frames as an end of the family's range of lengths holds, at either end or at the one length
    of a range of one, is that long, spontaneous or driven, whatever its frames times their interval round to: 2,300
    frames of 1 ms are 2.3 s and not a rounding more, which no range that ends at 2.3 s would hold. The range is no wider
    for it: a recording one frame past that end is refused."""
    from core.experiments import BenchRecording, Tone, bench_experiment
    development = _development()
    trained_for = replace(development, frame_interval=interval, family=replace(development.family, length=length))

    def made(count):
        return bench_experiment("bench_1", trained_for=trained_for, recordings=[
            BenchRecording("q.npy", count, (), interval),
            BenchRecording("t.npy", count, (Tone(31.64, 2e-12),), interval)])

    assert frames * interval != end, "a length no rounding moves tells nothing here"
    held = made(frames)
    assert [one.length for one in held.recordings] == [end, end]
    assert experiments.read_text(experiment_text(held), "bench_1") == held
    with pytest.raises(ExperimentRefusal) as refused:
        experiment_text(made(past))
    assert _places(refused.value) == ["recordings[0].length", "recordings[1].length"], str(refused.value)


def test_a_bench_experiment_of_ten_second_recordings_is_written_as_it_always_was():
    """The text of a bench experiment of 10 s recordings, letter for letter: an inference made with it before finds its
    file again, and does not find another of its name."""
    from core.experiments import bench_experiment
    held = bench_experiment("bench_1", trained_for=_development(), recordings=_bench_rows()[:2])
    assert hashlib.sha256(experiment_text(held).encode("utf-8")).hexdigest() == (
        "2c29504b0fe80c904c7da4212c16ca1c3a0aa619402f7af772e0f446c94094e4")


def test_a_bench_recordings_tone_says_which_drive_it_is_on():
    """Where the family draws drives on several entry points a tone names the one it is on, and its condition drives that
    one; two drives of one frequency on two of them are two conditions. A tone that names none there, or one the family
    draws no drive on, is refused under the recordings, naming the row; where there is one alone, naming it or none is the
    same drive; and a family that names an entry point and draws no condition drives nothing."""
    from core.experiments import BenchRecording, Tone, bench_experiment
    one = _development()
    (drive,) = one.family.entry_points
    two = replace(one, family=replace(one.family, entry_points=(drive, "G")))
    quiet = replace(one, family=replace(one.family, conditions=(0, 0)))
    assert (one.family.driven, two.family.driven, quiet.family.driven) == ((drive,), (drive, "G"), ())

    def made(trained_for, *tones):
        rows = [BenchRecording("q.npy", 2_000, (), 0.001),
                *(BenchRecording(f"t{at}.npy", 2_000, held, 0.001) for at, held in enumerate(tones))]
        return bench_experiment("bench_1", trained_for=trained_for, recordings=rows)

    both = made(two, (Tone(30.0, 2e-12, entry_point="G"),), (Tone(30.0, 2e-12, entry_point=drive),))
    held = {condition.name: [part.entry_point for part in condition.components] for condition in both.conditions}
    assert [held.get(row.condition) for row in both.recordings] == [None, ["G"], [drive]]
    assert list(held) == ["tone_30", "tone_30_v2"]
    assert made(one, (Tone(30.0, 2e-12, entry_point=drive),)) == made(one, (Tone(30.0, 2e-12),))
    for trained_for, tone, said in ((two, Tone(30.0, 2e-12), f"drives {drive} and G: say which of them each tone is on"),
                                    (one, Tone(30.0, 2e-12, entry_point="G"), f"drives {drive} alone"),
                                    (quiet, Tone(30.0, 2e-12), "read spontaneous recordings alone")):
        with pytest.raises(Refusal) as refused:
            made(trained_for, (tone,))
        assert refused.value.field == "recordings", refused.value
        assert "Recording 2 ('t0.npy') was driven by 1 tone" in str(refused.value) and said in str(refused.value)


def test_a_bench_table_of_no_row_or_of_a_tone_past_its_numbers_is_refused_naming_its_place():
    """A bench experiment is written from at least one recording, so a table of none is refused under the recordings;
    so is a row driven by a tone whose frequency, amplitude or phase is not a finite number or whose frequency is not
    above 0, naming the row by its place, from 1, and its file."""
    from core.experiments import BenchRecording, Tone, bench_experiment
    trained_for = _development()
    with pytest.raises(Refusal) as refused:
        bench_experiment("bench_1", trained_for=trained_for, recordings=[])
    assert refused.value.field == "recordings" and "none was given" in str(refused.value), str(refused.value)
    for tone in (Tone(math.nan, 2e-12), Tone(31.64, math.inf), Tone(31.64, 2e-12, math.nan), Tone(0.0, 2e-12),
                 Tone(-5.0, 2e-12)):
        rows = [BenchRecording("quiet.npy", 2_000, (), 0.001), BenchRecording("t.npy", 2_000, (tone,), 0.001)]
        with pytest.raises(Refusal) as refused:
            bench_experiment("bench_1", trained_for=trained_for, recordings=rows)
        said = str(refused.value)
        assert refused.value.field == "recordings" and said.startswith("Recording 2 ('t.npy')"), (tone, said)


def test_a_bench_experiment_named_as_no_file_can_be_or_as_a_device_is_refused_by_the_observations_name(tmp_path):
    """A bench experiment takes its observation's name, typed in the window, as its file's: a name no file can have, and
    a name Windows keeps for a device (CON, PRN, AUX, NUL, COM1 to COM9, LPT1 to LPT9, in any case, alone or before a
    point), are refused under the observation's name, and nothing is written; a name that only begins as one does is
    taken."""
    from core.experiments import bench_experiment, write_bench_experiment
    folder = tmp_path / "bench"
    for name in ("", ".", "..", "a/b", "a\\b", "what?", "trailing.", "trailing ", "tab\tin", "CON", "con", "Prn",
                 "aux", "NUL", "nul.backup", "COM1", "com9", "LPT1", "lpt9", "Lpt5.x"):
        experiment = bench_experiment(name, trained_for=_development(), recordings=_bench_rows())
        with pytest.raises(Refusal) as refused:
            write_bench_experiment(experiment, folder)
        assert refused.value.field == "observation_name", (name, str(refused.value))
        assert not folder.exists(), name
    for name in ("console", "COM10", "LPT0", "aux_1", "nuller"):
        experiment = bench_experiment(name, trained_for=_development(), recordings=_bench_rows())
        assert write_bench_experiment(experiment, folder) == folder / f"{name}.json"


def test_a_bench_experiment_whose_place_holds_no_readable_file_is_refused_by_the_observations_name(tmp_path):
    """A folder standing where the bench experiment's file would be, or a file there that cannot be read, is refused
    under the observation's name, whose name it takes, naming the place, and nothing is written or moved."""
    from core.experiments import bench_experiment, write_bench_experiment
    folder = tmp_path / "bench"
    (folder / "bench_1.json").mkdir(parents=True)
    experiment = bench_experiment("bench_1", trained_for=_development(), recordings=_bench_rows())
    with pytest.raises(Refusal) as refused:
        write_bench_experiment(experiment, folder)
    said = str(refused.value)
    assert refused.value.field == "observation_name" and "bench_1.json" in said, said
    assert (folder / "bench_1.json").is_dir() and sorted(one.name for one in folder.iterdir()) == ["bench_1.json"]


def test_a_bench_experiment_is_judged_by_the_model_whose_experiments_folder_holds_its_folder(tmp_path):
    """A bench experiment stands in the bench folder inside a model's folder of experiments, so it is read as an
    experiment of that model: one of another model standing there is refused, naming the model, as one standing in the
    folder of experiments itself is."""
    from core.experiments import BENCH_FOLDER, bench_experiment, write_bench_experiment
    experiment = bench_experiment("bench_1", trained_for=_development(), recordings=_bench_rows())
    own = tmp_path / "HairBundleGatingSpring3D" / "experiments" / BENCH_FOLDER
    assert read_experiment(write_bench_experiment(experiment, own)) == experiment
    other = tmp_path / "Hopf" / "experiments" / BENCH_FOLDER
    path = write_bench_experiment(experiment, other)
    with pytest.raises(ExperimentRefusal) as refused:
        read_experiment(path)
    assert _places(refused.value) == ["model"] and "'Hopf'" in str(refused.value), str(refused.value)
    loose = tmp_path / "Hopf" / "elsewhere" / BENCH_FOLDER
    assert read_experiment(write_bench_experiment(experiment, loose)) == experiment, "a bench folder of no model's"


def test_a_bench_recordings_tones_are_annotated_as_tones():
    """A bench recording's tones are a tuple of tones, as its annotation says to a reader of the code."""
    import typing
    from core.experiments import BenchRecording, Tone
    assert typing.get_type_hints(BenchRecording)["tones"] == tuple[Tone, ...]
