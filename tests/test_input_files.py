"""Bounds, cells and units files as JSON (``core.Helpers.input_files``), read wherever their text form is read.

What is held to here:

    * the typed model's own files, written as JSON and read back, give the same names, numbers and order as their text,
      and a configuration built from them is the configuration the text builds;
    * a JSON file typed wrongly is refused with the file's name and the place at fault, never read as something else:
      Python's own reader takes a name given twice, NaN and true for a number without a word;
    * a name that stands in both formats is refused wherever the name is read, naming both files;
    * PRISM overwrites only a file it wrote and nobody changed since, the order of its entries included, and knows
      when the file of a name, in either format, already holds what it would write;
    * a cell is listed, named and read by its name in either format.

Every file is written in a folder of the test's own; the typed model's own files are only read.
"""
import json
import logging
import re
import shutil

import pytest

from core import cli, config
from core.Helpers import file_manager, input_files, model_store
from core.refusals import Refusal
from tests._fixtures import TYPED_MODEL, bounds_as_json, erased, inputs_of_your_own, sets_draft, typed_cfg

_PARSERS = {"bounds": file_manager.parse_bounds_file, "cell": file_manager.parse_values_file,
            "units": file_manager.parse_units_file}
#: One small file of each kind, as a person may type it: no word of who wrote it.
_TYPED = {"bounds": '{"parameters": {"k": [0.01, 5], "n": [10, 300]}, "scales": {"x_scale": [10, 100]}}',
          "cell": '{"initial": {"x_init": 0}, "parameters": {"k": 0.8, "n": 50}, "scales": {"x_scale": 62.14}}',
          "units": '{"units": ["nm", "ms", "pN", "kHz"]}'}
#: The same values as text.
_AS_TEXT = {"bounds": "# Parameters\nk in (0.01, 5)\nn in (10, 300)\n# Dimensional Parameters\nx_scale in (10, 100)\n",
            "cell": ("# Initial Conditions\nx_init = 0\n# Parameters\nk = 0.8\nn = 50\n"
                     "# Dimensional Parameters\nx_scale = 62.14\n"),
            "units": "# Units\nnm ms pN kHz\n"}


def _written(kind: str) -> str:
    """The text PRISM writes for the values of ``_TYPED[kind]``."""
    held = json.loads(_TYPED[kind])
    if kind == "units":
        return input_files.units_text(held["units"])
    if kind == "bounds":
        return input_files.bounds_text(held["parameters"], held["scales"], {})
    return input_files.cell_text(held["initial"], held["parameters"], held["scales"], {})


def _file(folder, name: str, text: str):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def _in_order(parts) -> list:
    """What a parser gives with its order kept in the comparison: each mapping as its pairs."""
    return [list(part.items()) if isinstance(part, dict) else part for part in parts]


def _as_json(path) -> str:
    """The JSON of the text file ``path``, by the functions that write it."""
    if path.parent.name == "bounds":
        return bounds_as_json(path)
    if path.parent.name == "cells":
        return input_files.cell_text(*file_manager.parse_values_file(path))
    return input_files.units_text(file_manager.parse_units_file(path))


# ── the two formats read the same ────────────────────────────────────────────────────────────────────────────────────
def test_the_hair_bundles_files_read_the_same_as_json(tmp_path):
    """Each bounds, cell and units file of the typed model, written as JSON and read back by the same parser, gives the
    same names, the same numbers as floats, and the same order."""
    files = {"bounds": sorted(config.bounds_folder(TYPED_MODEL).glob("*.txt")),
             "cell": sorted(config.cells_folder(TYPED_MODEL).glob("*.txt")),
             "units": [config.units_file(TYPED_MODEL)]}
    assert [len(found) for found in files.values()] == [3, 4, 1], files
    for kind, found in files.items():
        parse = _PARSERS[kind]
        for path in found:
            held = parse(path)
            made = _file(tmp_path, f"{path.stem}-{kind}.json", _as_json(path))
            read = parse(made)
            assert _in_order(read) == _in_order(held), path.name
            assert (type(read), list(map(type, read))) == (type(held), list(map(type, held))), path.name
            assert parse(str(made)) == read, path.name
            if kind == "cell":
                assert all(type(value) is float for part in read for value in part.values()), path.name
            if kind == "bounds":
                assert all(type(limit) is float for part in read[:3] for _none, limits in part.values()
                           for limit in limits), path.name


def test_a_configuration_built_from_json_is_the_one_the_text_builds(tmp_path, monkeypatch):
    """The typed model's configuration, its units found by the model's name and a cell put in, built from its files as
    text and again from the same files as JSON alone: the same parameters, limits, values and units, in the same
    order."""
    from core import registry
    from tests._fixtures import models_of_your_own
    models = inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    folder = models / TYPED_MODEL.lower()

    def built(ending: str):
        with models_of_your_own():
            labels = config.VALID_LABELS[config.VALID_MODELS.index(TYPED_MODEL)]
            made = cli.make_sim_config(TYPED_MODEL, labels, registry.state_dep_drift(TYPED_MODEL),
                                       str(folder / "bounds" / f"master{ending}"), hw=config.cpu_device())
        cell = str(folder / "cells" / f"master_weak{ending}")
        assert cli.validate_gt_file(made, cell) == []
        cli.load_and_validate_gt(made, cell)
        return made

    text = built(".txt")
    for path in (folder / "bounds" / "master.txt", folder / "cells" / "master_weak.txt", folder / "units.txt"):
        _file(path.parent, f"{path.stem}.json", _as_json(path))
        path.unlink()
    made = built(".json")
    for name in ("inits_dict", "params_dict", "rescale_params", "force_params_dict"):
        assert list(getattr(made, name).items()) == list(getattr(text, name).items()) != [], name
    assert made.units_dict == text.units_dict == ("nm", "ms", "pN", "kHz")
    assert (made.dt_exp, made.t_min_exp, made.t_max_exp) == (text.dt_exp, text.t_min_exp, text.t_max_exp)
    assert made.sources["units"] == str(folder / "units.json")


def test_the_text_functions_write_the_format_in_the_order_given():
    """Each text is the format as it is documented: its parts and their entries in the order given, numbers as floats,
    ``drives`` written though it is empty, and last the mark PRISM knows its own file by, which follows the values."""
    texts = {"bounds": input_files.bounds_text({"n": (10, 300), "k": (0.01, 5)}, {"x_scale": (10, 100)}, {}),
             "cell": input_files.cell_text({"x_init": 0}, {"n": 50, "k": 0.8}, {"x_scale": 62.14}, {"amp": 2}),
             "units": input_files.units_text(("nm", "ms", "pN", "kHz"))}
    wanted = {"bounds": {"parameters": {"n": [10.0, 300.0], "k": [0.01, 5.0]}, "scales": {"x_scale": [10.0, 100.0]},
                         "drives": {}},
              "cell": {"initial": {"x_init": 0.0}, "parameters": {"n": 50.0, "k": 0.8}, "scales": {"x_scale": 62.14},
                       "drives": {"amp": 2.0}},
              "units": {"units": ["nm", "ms", "pN", "kHz"]}}
    for kind, text in texts.items():
        held = json.loads(text)
        mark = held.pop("written_by_prism")
        assert json.dumps(held) == json.dumps(wanted[kind]), kind        # as text, so that order and 10.0 are compared
        assert re.fullmatch(r"[0-9a-f]{64}", mark) and list(json.loads(text))[-1] == "written_by_prism", kind
    assert '    "n": [10.0, 300.0],\n' in texts["bounds"], "a parameter's limits stand on one line, to be read"
    other = input_files.bounds_text({"k": (0.01, 5), "n": (10, 300)}, {"x_scale": (10, 100)}, {})
    assert json.loads(other)["written_by_prism"] != json.loads(texts["bounds"])["written_by_prism"], \
        "two orders of the parameters bear one mark, and the order decides which column each parameter is"


def test_the_text_functions_write_nothing_their_readers_would_refuse():
    """A value no reader takes back is refused as it is written, under the kind's own key, and never raises another
    error: a limit that is no number, None as a field left blank gives and a whole number past any float among them; a
    name that is none, or that stands under two parts; a unit given twice, no unit at all, and one text in place of the
    list, whose letters are not its units."""
    for field, write in (("bounds", lambda: input_files.bounds_text({"k": (0.0, float("inf"))}, {}, {})),
                         ("bounds", lambda: input_files.bounds_text({"k": (0.0,)}, {}, {})),
                         ("bounds", lambda: input_files.bounds_text({"k 1": (0.0, 1.0)}, {}, {})),
                         ("cell", lambda: input_files.cell_text({"x_init": float("nan")}, {}, {}, {})),
                         ("bounds", lambda: input_files.bounds_text({"k": (0.0, None)}, {}, {})),
                         ("bounds", lambda: input_files.bounds_text({"k": None}, {}, {})),
                         ("bounds", lambda: input_files.bounds_text({"k": (0, 10 ** 400)}, {}, {})),
                         ("bounds", lambda: input_files.bounds_text({"T": (1, 2)}, {"T": (1, 2)}, {})),
                         ("cell", lambda: input_files.cell_text({}, {"k": True}, {}, {})),
                         ("cell", lambda: input_files.cell_text({}, {"k": None}, {}, {})),
                         ("cell", lambda: input_files.cell_text({}, {"k": 10 ** 400}, {}, {})),
                         ("cell", lambda: input_files.cell_text({}, {"T": 1}, {"T": 1}, {})),
                         ("units", lambda: input_files.units_text(("nm", "nm"))),
                         ("units", lambda: input_files.units_text(("nm", None))),
                         ("units", lambda: input_files.units_text(())),
                         ("units", lambda: input_files.units_text(None)),
                         ("units", lambda: input_files.units_text("nm"))):
        with pytest.raises(Refusal, match="cannot be written") as refused:
            write()
        assert refused.value.field == field


# ── what is typed wrongly ────────────────────────────────────────────────────────────────────────────────────────────
_WRONG = {
    # a name given twice, which Python's reader takes, keeping the last
    ("bounds", "a name given twice"): ('{"parameters": {"k": [0, 1], "n": [1, 2], "k": [0, 5]}, "scales": {}}', "'k'"),
    ("cell", "a name given twice"): ('{"initial": {}, "parameters": {"k": 1, "k": 2}, "scales": {}}', "'k'"),
    ("units", "a name given twice"): ('{"units": ["nm", "ms", "nm"]}', "'nm'"),
    ("bounds", "a part given twice"): ('{"parameters": {"k": [0, 1]}, "scales": {}, "parameters": {}}', "'parameters'"),
    ("units", "a part given twice"): ('{"units": ["nm"], "units": ["nm", "ms"]}', "'units'"),
    # a name under two parts, each of which would be read
    ("bounds", "a name under two parts"): ('{"parameters": {"T": [1, 2]}, "scales": {"T": [1, 3]}}', "'T'"),
    ("cell", "a name under two parts"): ('{"initial": {}, "parameters": {"k": 0.8}, "scales": {"k": 0.9}}', "'k'"),
    # what Python's reader takes for a number and JSON does not hold, or holds as another thing
    ("bounds", "NaN"): ('{"parameters": {"k": [NaN, 1]}, "scales": {}}', "'k'"),
    ("cell", "NaN"): ('{"initial": {"x_init": NaN}, "parameters": {}, "scales": {}}', "'x_init'"),
    ("units", "NaN"): ('{"units": ["nm", NaN]}', "NaN"),
    ("bounds", "an infinity"): ('{"parameters": {"k": [0, Infinity]}, "scales": {}}', "'k'"),
    ("cell", "a number past any float"): ('{"initial": {}, "parameters": {"k": 1e999}, "scales": {}}', "'k'"),
    ("cell", "a whole number past any float"): ('{"initial": {}, "parameters": {"k": 1' + "0" * 400
                                                + '}, "scales": {}}', "'k'"),
    ("bounds", "true"): ('{"parameters": {"k": [0, true]}, "scales": {}}', "'k'"),
    ("cell", "true"): ('{"initial": {}, "parameters": {}, "scales": {"x_scale": true}}', "'x_scale'"),
    ("units", "true"): ('{"units": ["nm", true]}', "true"),
    ("bounds", "a text for a number"): ('{"parameters": {"k": ["0", "1"]}, "scales": {}}', "'k'"),
    ("cell", "a text for a number"): ('{"initial": {}, "parameters": {"k": "0.8"}, "scales": {}}', "'k'"),
    ("bounds", "one limit"): ('{"parameters": {"n": [1, 2], "k": [5]}, "scales": {}}', "'k'"),
    ("bounds", "a number for two limits"): ('{"parameters": {"k": 5}, "scales": {}}', "'k'"),
    ("cell", "two limits for a number"): ('{"initial": {}, "parameters": {"k": [0, 1]}, "scales": {}}', "'k'"),
    ("bounds", "no name"): ('{"parameters": {"k ": [0, 1]}, "scales": {}}', "'k '"),
    ("units", "two words in one"): ('{"units": ["nm ms"]}', "nm ms"),
    ("units", "a power"): ('{"units": ["nm", "ms^-1"]}', "ms^-1"),
    ("units", "one text for the list"): ('{"units": "nm ms pN"}', "'units'"),
    ("units", "no unit"): ('{"units": []}', "'units'"),
    # the parts
    ("bounds", "an unknown key"): ('{"parameters": {}, "scales": {}, "scale": {"x_scale": [1, 2]}}', "'scale'"),
    ("cell", "an unknown key"): ('{"initial": {}, "parameters": {}, "scales": {}, "note": "mine"}', "'note'"),
    ("units", "an unknown key"): ('{"units": ["nm"], "unit": "ms"}', "'unit'"),
    ("bounds", "a part left out"): ('{"parameters": {"k": [0, 1]}}', "'scales'"),
    ("cell", "a part left out"): ('{"parameters": {"k": 1}, "scales": {}}', "'initial'"),
    ("bounds", "a list for a part"): ('{"parameters": [["k", 0, 1]], "scales": {}}', "'parameters'"),
    ("bounds", "a list for the whole"): ('[1, 2]', "[1, 2]"),
    # text that is not JSON: the line
    ("bounds", "a trailing comma"): ('{"parameters": {\n  "k": [0, 1],\n  "n": [1, 2],\n}, "scales": {}}', "line 3"),
    ("cell", "a trailing comma"): ('{"initial": {},\n "parameters": {},\n "scales": {"x_scale": 1},\n\n}', "line 3"),
    ("units", "a trailing comma"): ('{\n"units": ["nm", "ms",]}', "line 2"),
    ("bounds", "no comma"): ('{"parameters": {\n  "k": [0, 1]\n  "n": [1, 2]}, "scales": {}}', "line 3"),
    ("bounds", "the text format"): ("# Parameters\nk in (0, 1)\n", "line 1"),
    ("units", "nothing at all"): ("", "line 1"),
    ("cell", "more digits than Python reads"): ('{"initial": {}, "parameters": {"k": ' + "1" * 5000
                                                + '}, "scales": {}}', "digits"),
    ("bounds", "parts without end"): ("[" * 200_000, "deep"),
}


@pytest.mark.parametrize("kind, case", list(_WRONG))
def test_a_json_file_typed_wrongly_is_refused_with_its_place(kind, case, tmp_path):
    """The refusal carries the kind's own key and names the file and what is at fault in it, or, for text that is not
    JSON, its line; the line of a comma left after the last entry is the comma's own."""
    text, place = _WRONG[kind, case]
    path = _file(tmp_path, f"typed-{kind}.json", text)
    with pytest.raises(Refusal) as refused:
        _PARSERS[kind](path)
    said = str(refused.value)
    assert refused.value.field == kind and f"'typed-{kind}.json'" in said and place in said, said
    assert len(said) < 400, f"the refusal repeats the file: {said[:500]}"


def test_a_json_file_that_is_not_utf_8_is_refused_and_one_that_is_missing_is_not_found(tmp_path):
    """Bytes that are no UTF-8 text are refused under the kind, saying so; the byte-order mark Notepad can write is read
    past; a file that is not there raises what a text file that is not there raises."""
    for kind, parse in _PARSERS.items():
        path = tmp_path / f"{kind}.json"
        path.write_bytes(b"\xff\xfe\x00\x01")
        with pytest.raises(Refusal, match="UTF-8") as refused:
            parse(path)
        assert refused.value.field == kind
        path.write_bytes(b"\xef\xbb\xbf" + _TYPED[kind].replace(", ", ",\r\n").encode("utf-8"))
        assert _in_order(parse(path)) == _in_order(parse(_file(tmp_path, f"{kind}-plain.json", _TYPED[kind]))), kind
        with pytest.raises(FileNotFoundError, match="File not found"):
            parse(tmp_path / f"no-{kind}.json")


def test_a_broken_bounds_file_read_as_it_stands_keeps_each_name_at_fault_with_no_limits(tmp_path):
    """Read as it stands, for a page that shows a broken file so that it can be mended: a name at fault, one given twice
    among them, keeps its place with no limits, as a line of a text file with one limit does, so that a page has a blank
    row to show and nothing is built a parameter short. Whatever has no name to keep is refused as it always is: a part
    misspelt, left out, given twice or no part at all, a name under two parts, and text that is not JSON."""
    path = _file(tmp_path, "broken.json",
                 '{"parameters": {"k": [0, 1], "n": [5], "beta": [NaN, 2], "s": [1, 2], "tau": [0, 1], "tau": [0, 2],'
                 ' "lam": [3, true], "f_max": [1, 3]}, "scales": {"T": [280.0, "310"], "x_scale": [1, 2]}}')
    params, scales, drives, units = file_manager.parse_bounds_file(path, strict=False)
    assert list(params.items()) == [("k", (None, (0.0, 1.0))), ("n", (None, ())), ("beta", (None, ())),
                                    ("s", (None, (1.0, 2.0))), ("tau", (None, ())), ("lam", (None, ())),
                                    ("f_max", (None, (1.0, 3.0)))]
    assert list(scales.items()) == [("T", (None, ())), ("x_scale", (None, (1.0, 2.0)))]
    assert (drives, units) == ({}, ())
    for text in ('{"parameters": {"k": [0, 1],}, "scales": {}}', '{"parameters": 3, "scales": {}}', "[]",
                 '{"parameters": {"k": [0, 1]}, "parameters": {}, "scales": {}}', '{"parameters": {"k": [0, 1]}}',
                 '{"parameter": {"k": [0, 1]}, "scales": {}}',
                 '{"parameters": {"k": [0, 1]}, "scale": {}, "scales": {}}',
                 '{"parameters": {"k": [0, 1]}, "scales": {"k": [0, 1]}}'):
        with pytest.raises(Refusal) as refused:
            file_manager.parse_bounds_file(_file(tmp_path, "worse.json", text), strict=False)
        assert refused.value.field == "bounds", text


def test_a_broken_text_bounds_file_read_as_it_stands_drops_no_line_of_a_parameter(tmp_path):
    """Read as it stands, a line of a parameter section of a text file that is no parameter with its limits is never
    left out without a word: its first word stands with no limits, in its place among the rest, and where that word is no
    name, or the file gives the same name limits on another line, before it or after, in any section, the file is refused
    under the bounds in the words it is always refused in for that line. A heading, a blank line and a line under no
    section are read past."""
    path = _file(tmp_path, "broken.txt",
                 "written above every heading\n# Parameters\n\nk in (0, 1)\nn 5 6\nbeta\nbeta 2 3\ns in (1, 2)\n# Notes\n"
                 "k was 3 to 4\n# Dimensional Parameters\nx_scale in (1, 2)\nT 280 310\n# Forcing Parameters\namp = 3\n")
    params, scales, drives, units = file_manager.parse_bounds_file(path, strict=False)
    assert list(params.items()) == [("k", (None, (0.0, 1.0))), ("n", (None, ())), ("beta", (None, ())),
                                    ("s", (None, (1.0, 2.0)))]
    assert list(scales.items()) == [("x_scale", (None, (1.0, 2.0))), ("T", (None, ()))]
    assert (list(drives.items()), units) == ([("amp", (None, ()))], ())
    for text, number, line in (("# Parameters\n(1, 2)\n", 2, "(1, 2)"), ("# Parameters\n- 1 2\n", 2, "- 1 2"),
                               ("# Parameters\nk: 1 2\n", 2, "k: 1 2"),
                               ("# Parameters\nk in (0, 1)\nk 3 4\n", 3, "k 3 4"),
                               ("# Parameters\nk 3 4\nk in (0, 1)\n", 2, "k 3 4"),
                               ("# Parameters\nk in (0, 1)\nk in (a, b)\n", 3, "k in (a, b)"),
                               ("# Parameters\nk in (0, 1)\n# Dimensional Parameters\nk 3 4\n", 4, "k 3 4")):
        path = _file(tmp_path, "worse.txt", text)
        for strict in (True, False):
            with pytest.raises(Refusal) as refused:
                file_manager.parse_bounds_file(path, strict=strict)
            assert (refused.value.field, str(refused.value)) == (
                "bounds", f"The bounds file 'worse.txt' cannot be read at line {number}: {line!r} is not a parameter "
                          f"with its two limits, written as 'name in (lower, upper)'."), (text, strict)


@pytest.mark.parametrize("comment", ["# the bath, room temperature", "# Units: K"])
def test_a_comment_inside_a_part_of_a_text_bounds_file_hides_no_name(comment, tmp_path):
    """A # line ends the part above it. A name with brackets that stands under one that opens no part would be left out of
    the box, a scale or a drive without a word: the file is refused, in both ways of reading, naming the line and the #
    line it stands under; so the Prior step and the check of an import say it too."""
    text = (config.bounds_folder(TYPED_MODEL) / "master_tier1.txt").read_text(encoding="utf-8")
    path = _file(tmp_path, "warm.txt", text.replace("T in (280, 310)", f"{comment}\n\nT in (280, 310)"))
    lines = path.read_text(encoding="utf-8").split("\n")
    at = lines.index("T in (280, 310)") + 1
    said = (f"The bounds file 'warm.txt' cannot be read at line {at}: 'T in (280, 310)' stands under line {at - 2}, "
            f"{comment!r}, which names no part of a bounds file, so nothing would read it. A line that starts with # ends "
            f"the part above it: take line {at - 2} out, or put it above the name of a part.")
    for strict in (True, False):
        with pytest.raises(Refusal) as refused:
            file_manager.parse_bounds_file(path, strict=strict)
        assert (refused.value.field, refused.value.message) == ("bounds", said), strict
    from core.gui.panels.inference import prior_tab
    assert prior_tab._read_as_it_stands(path) == (None, said)
    doc = model_store.load_user_model(config.model_file(TYPED_MODEL))
    assert model_store.bounds_trouble(doc, path, ("nm", "ms", "pN", "kHz")) == said

    with pytest.raises(Refusal, match="at line 1: 'k in \\(0, 1\\)' stands under the name of no part"):
        file_manager.parse_bounds_file(_file(tmp_path, "bare.txt", "k in (0, 1)\n"))


@pytest.mark.parametrize("comment", ["# the bath, room temperature", "# Initial Conditions are drawn, not read"])
@pytest.mark.parametrize("line", ["T 280 310", "T = 300 in (280, 310)", "T (K) = 300 (280, 310)", "T in [2.8e2, 310]",
                                  "T in (280, 31O)", "T in (280, )", "T in (, 310)", "T in (-inf, 5)", "T in ()",
                                  "T (K) in [280; 31o]", "T = 300 in (280, 31O)", "T (280, 31O)", "T (28O, 310)",
                                  "T [280 31o]", "T (K) (280; 3l0)", "T = 300 (280, 31O)", "T (280, 310", "t_scale (1, 4O)"])
def test_a_scale_under_a_comment_is_refused_however_it_is_written(line, comment, tmp_path):
    """A name with its two limits that nothing would read is refused in each spelling a person gives it, a bare pair and one
    beside a value among them, and under a comment that speaks of the starts, whose own lines are read past; and so is one
    followed by "in" and brackets, whatever a slip of the hand left in them, or by brackets alone, with a letter typed for
    a digit of either limit or the last bracket left out: such a line is the last of its part, so no other says that it is
    there."""
    text = (config.bounds_folder(TYPED_MODEL) / "master_tier1.txt").read_text(encoding="utf-8")
    path = _file(tmp_path, "warm.txt", text.replace("T in (280, 310)", f"{comment}\n{line}"))
    for strict in (True, False):
        with pytest.raises(Refusal) as refused:
            file_manager.parse_bounds_file(path, strict=strict)
        assert refused.value.field == "bounds" and f"{line!r} stands under line" in refused.value.message, strict


def test_a_comment_that_hides_nothing_reads_as_before(tmp_path):
    """A comment above a part's name, one with no name with brackets under it, and the starts an older file gives with
    limits beside them are read past, in both ways of reading; so is each of the hair bundle's own files."""
    text = ("# a bundle of the older kind\n\n# Initial Conditions\nx_init in (0, 1)\n# Parameters\nk in (0, 1)\n"
            "# Dimensional Parameters\nx_scale in (1, 2)\n# measured on a Monday\nby two people (Bundle 3)\n"
            "Cell (frog sacculus)\nmeasured in water (at 21 C)\nSmith (2012, Nature)\nSmith (2012)\nBundle (cell 3, day 2)\n"
            "Temperature (K, measured)\n# Forcing Parameters\n"
            "amp in (0, 6)\n# the end\n")
    path = _file(tmp_path, "older.txt", text)
    for strict in (True, False):
        parts = file_manager.parse_bounds_file(path, strict=strict)
        assert [list(part) for part in parts[:3]] == [["k"], ["x_scale"], ["amp"]], strict
        for name, scales in (("master", 3), ("master_spont", 2), ("master_tier1", 3)):
            parts = file_manager.parse_bounds_file(config.bounds_folder(TYPED_MODEL) / f"{name}.txt", strict=strict)
            assert (len(parts[0]), len(parts[1])) == (10, scales), name


def test_the_prior_step_says_what_is_wrong_with_a_json_bounds_file(tmp_path, monkeypatch):
    """The Prior step's one reading of a bounds file, on JSON: the page's own words for limits the wrong way round, the
    refusal's, with its place, for an entry that cannot be read and for a misspelt part, and the configuration for a
    file with nothing wrong. A file from which no parameter could be read is said with the place its reader refuses, in
    either format, and only one its reader refuses nowhere is said to name no parameter."""
    from core.gui.panels.inference.prior_tab import configuration_on
    from tests._fixtures import models_of_your_own
    text = _as_json(config.bounds_folder(TYPED_MODEL) / "master_tier1.txt")
    with models_of_your_own():
        def said(name: str, was: str, now: str) -> tuple:
            assert was in text
            path = _file(tmp_path, name, text.replace(was, now))
            return configuration_on(sets_draft(), bounds_path=str(path), hw=config.cpu_device())

        assert said("crossed.json", '"k": [0.01, 5.0]', '"k": [5.0, 0.01]') == (
            None, "The bounds file cannot be used. The lower limit of k, 5, must be less than its upper limit, 0.01.")
        made, why = said("typed.json", '"k": [0.01, 5.0]', '"k": [0.01, true]')
        assert made is None and "'typed.json'" in why and "'k'" in why and "true" in why, why
        made, why = said("twice.json", '"k": [0.01, 5.0]', '"k": [0.01, 5.0], "k": [0.01, 5.0]')
        assert made is None and "'twice.json'" in why and "'k'" in why and "given twice" in why, why
        made, why = said("part.json", '"parameters"', '"parameter"')
        assert made is None and "'part.json'" in why and "'parameter'" in why, why
        made, why = said("whole.json", '"k": [0.01, 5.0]', '"k": [0.01, 6]')
        assert why == "" and made.params_dict["k"] == (None, (0.01, 6.0)), why

        scales = "# Dimensional Parameters\nx_scale in (10, 100)\nt_scale in (1, 40)\n"
        for name, one, place in (("one.json", '{"parameters": {"k": [0.01]}, "scales": {"t_scale": [1, 40]}}', "'k'"),
                                 ("one.txt", f"# Parameters\nk 0.01 5\n{scales}", "line 2"),
                                 ("none.txt", scales, ""), ("units.txt", _AS_TEXT["units"], "")):
            (tmp_path / "alone").mkdir(exist_ok=True)
            path = _file(tmp_path / "alone", name, one)
            made, why = configuration_on(sets_draft(), bounds_path=str(path), hw=config.cpu_device())
            assert made is None, name
            if place:
                assert f"'{name}'" in why and place in why and "names no parameter" not in why, why
            else:
                assert why == "The bounds file cannot be used. It names no parameter of the model.", (name, why)
            path.unlink()


def test_a_cell_that_gives_no_starts_is_taken_as_a_run_takes_it(tmp_path):
    """No simulation reads a cell's starts, so a cell without them is no trouble, as the reading of a run has it."""
    text = (config.cells_folder(TYPED_MODEL) / "master_spont.txt").read_text(encoding="utf-8")
    path = _file(tmp_path, "bare.txt", re.sub(r"(?m)^\w+_init .*\n", "", text))
    cfg = typed_cfg("master_spont.txt")
    assert not file_manager.parse_values_file(path)[0] and cli.validate_gt_file(cfg, path) == []
    cli.load_and_validate_gt(cfg, str(path))


def test_a_cell_that_cannot_be_read_is_said_once(tmp_path):
    """The check of a cell as it is picked gives the refusal's own words for a JSON file at fault, with no second
    opening before them and no stop at their end, since the page sets both."""
    cell = _file(tmp_path, "typed.json", '{"initial": {}, "parameters": {"k": true}, "scales": {}}')
    problems = cli.validate_gt_file(typed_cfg("master.txt"), str(cell))
    assert len(problems) == 1 and problems[0].startswith("The cell file 'typed.json' cannot be read at 'k'"), problems
    assert not problems[0].endswith("."), problems


# ── one name, one file ───────────────────────────────────────────────────────────────────────────────────────────────
def test_a_name_in_both_formats_is_refused_naming_both(tmp_path, monkeypatch):
    """A name that stands as text and as JSON is refused wherever it is read, both files named, whichever of them was
    asked for and though both hold the same values: by the three parsers, by the search for a model's units, and by the
    local map for a cell it is named. Either file taken away, the other is read."""
    from core.SBI import local_map
    for kind, parse in _PARSERS.items():
        text, made = _file(tmp_path, "twice.txt", _AS_TEXT[kind]), _file(tmp_path, "twice.json", _TYPED[kind])
        for path in (text, made):
            with pytest.raises(Refusal) as refused:
                parse(path)
            said = str(refused.value)
            assert refused.value.field == kind and "'twice.json'" in said and "'twice.txt'" in said, said
        made.unlink()
        alone = _in_order(parse(text))
        text.unlink()
        assert _in_order(parse(_file(tmp_path, "twice.json", _TYPED[kind]))) == alone, kind
        made.unlink()
    models = inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    folder = models / TYPED_MODEL.lower()
    cfg = typed_cfg("master_tier1.txt")
    _file(folder, "units.json", _as_json(folder / "units.txt"))
    with pytest.raises(Refusal) as refused:
        cli.resolve_units_file(TYPED_MODEL)
    said = str(refused.value)
    assert refused.value.field == "units" and "'units.json'" in said and "'units.txt'" in said, said
    _file(folder / "cells", "master_spont_tier1.json", _as_json(folder / "cells" / "master_spont_tier1.txt"))
    with pytest.raises(Refusal) as refused:
        local_map._cell_path(cfg, "master_spont_tier1")
    said = str(refused.value)
    assert refused.value.field == "cell" and "'master_spont_tier1.json'" in said and "'master_spont_tier1.txt'" in said


def test_a_file_of_another_ending_is_read_as_text_and_has_no_other_format(tmp_path):
    """A file whose ending is neither is text, as it always was, whatever stands beside it; an ending is read in any
    case."""
    _file(tmp_path, "mine.json", _TYPED["units"])
    assert file_manager.parse_units_file(_file(tmp_path, "mine.dat", "# Units\nnm s\n")) == ("nm", "s")
    assert file_manager.parse_units_file(_file(tmp_path, "mine", "# Units\nnm s\n")) == ("nm", "s")
    assert file_manager.parse_units_file(_file(tmp_path, "LOUD.JSON", _TYPED["units"])) == ("nm", "ms", "pN", "kHz")
    with pytest.raises(Refusal, match="LOUD"):
        file_manager.parse_units_file(_file(tmp_path, "LOUD.TXT", "# Units\nnm s\n"))


def test_the_units_of_a_model_are_found_in_either_format(tmp_path, monkeypatch):
    """A model's units file is the JSON one where it is there, else the text one where that is, else the JSON one, the
    one PRISM writes; with neither there the refusal names both; and deleting a model takes the one that is there."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path)
    folder = tmp_path / "hopf"
    folder.mkdir()
    assert config.units_file("HOPF") == folder / "units.json"
    with pytest.raises(Refusal) as refused:
        cli.resolve_units_file("HOPF")
    assert refused.value.field == "units" and "units.json" in str(refused.value) and "units.txt" in str(refused.value)
    text = _file(folder, "units.txt", _AS_TEXT["units"])
    assert config.units_file("HOPF") == text and cli.resolve_units_file("HOPF") == str(text)
    made = _file(folder, "units.json", _TYPED["units"])
    assert config.units_file("HOPF") == made
    text.unlink()
    assert cli.resolve_units_file("HOPF") == str(made)
    model_store.delete_user_model("HOPF", recycle=erased)
    assert not folder.exists()


def test_a_model_saved_holds_its_units_as_json_under_the_name_of_json(tmp_path, monkeypatch):
    """A save writes its units as JSON, under the JSON file's name, the force a drive may need among them; the units are
    found and read, and a delete takes them out with the rest."""
    monkeypatch.setattr(config, "MODELS_PATH", tmp_path)
    doc = {"schema_version": 1, "name": "KEPT",
           "variables": [{"name": "x", "drift": "-k*x", "D": "d0", "init": 0.5, "forcing": None}],
           "params": {"k": 1.0, "d0": 0.05}, "rescale": {"x_scale": 10.0, "t_scale": 0.01}}
    for _again in range(2):
        model_store.save_user_model(doc)
        assert sorted(path.name for path in (tmp_path / "kept").iterdir()) == ["KEPT.json", "bounds", "cells",
                                                                               "units.json"]
        assert file_manager.parse_units_file(cli.resolve_units_file("KEPT")) == ("nm", "s", "pN")
    model_store.delete_user_model("KEPT", recycle=erased)
    assert not (tmp_path / "kept").exists()


# ── whose file it is ─────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("kind", list(_TYPED))
def test_prism_overwrites_only_what_it_wrote(kind, tmp_path):
    """PRISM writes where nothing stands, over a file it wrote that holds other values, and over the same values typed
    by hand; it says why not, naming the file, beside the text file of that name, though that holds the same values, and
    over a file it wrote that was changed by hand and one it never wrote. What to do is said too, and fits the file:
    another name for a bounds or a cell file, and for a units file, which has only one, to rename or remove it. A reader
    minds none of this."""
    advice, other = "another name", "rename or remove it"
    if kind == "units":
        advice, other = other, advice
    path = tmp_path / "default.json"
    new = {"bounds": lambda: input_files.bounds_text({"k": (0.02, 5), "n": (10, 300)}, {"x_scale": (10, 100)}, {}),
           "cell": lambda: input_files.cell_text({"x_init": 0}, {"k": 0.9, "n": 50}, {"x_scale": 62.14}, {}),
           "units": lambda: input_files.units_text(("um", "ms", "pN", "kHz"))}[kind]()
    assert input_files.may_write(path, new) is None                             # nothing there
    path.write_text(_written(kind), encoding="utf-8")
    assert input_files.may_write(path, new) is None                             # its own, of other values
    path.write_text("\ufeff" + _written(kind).replace("\n", "\r\n"), encoding="utf-8", newline="")
    assert input_files.may_write(path, new) is None                             # its own, saved again unchanged
    changed = {"bounds": ("5.0]", "6.0]"), "cell": ("0.8", "0.7"), "units": ('"ms"', '"s"')}[kind]
    assert changed[0] in _written(kind)
    path.write_text(_written(kind).replace(*changed), encoding="utf-8")
    _PARSERS[kind](path)                                                        # read as any other
    why = input_files.may_write(path, new)
    assert why and "default.json" in why and "by hand" in why, why              # its own, changed by hand
    assert advice in why and other not in why, why
    path.write_text(_TYPED[kind], encoding="utf-8")
    why = input_files.may_write(path, new)
    assert why and "default.json" in why and "by hand" in why, why              # never its own
    assert input_files.may_write(path, _written(kind)) is None                  # typed by hand, the same values
    path.unlink()
    _file(tmp_path, "default.txt", _AS_TEXT[kind])
    for text in (new, _written(kind)):
        why = input_files.may_write(path, text)
        assert why and "default.txt" in why and advice in why and other not in why, why


def test_starts_are_no_reason_to_refuse_a_cell(tmp_path):
    """No run reads the starts a cell gives. A person's cell that differs in them alone holds what PRISM would write, so it
    is left as it is and stops nothing, in either format, and so does one that gives a scale or a drive beside; PRISM's own
    is written again, so that it says what the model does. One with other variables' starts is another cell."""
    path, text = tmp_path / "default.json", _written("cell")
    start = next(line for line in _AS_TEXT["cell"].splitlines() if "_init" in line)
    moved = start.replace(start.split("=")[1], " 0.625")
    assert start != moved
    there = _file(tmp_path, "default.txt", _AS_TEXT["cell"].replace(start, moved))
    assert input_files.already_holds(path, text)
    there.write_text(_AS_TEXT["cell"].replace(start, moved.replace("_init", "z_init")), encoding="utf-8")
    assert not input_files.already_holds(path, text)
    there.write_text(_AS_TEXT["cell"] + "f_scale = 10\n# Forcing Parameters\namp = 0\n", encoding="utf-8")
    assert input_files.already_holds(path, text)                                    # all PRISM would write, and more
    there.write_text(_AS_TEXT["cell"].replace("x_scale", "f_scale"), encoding="utf-8")
    assert not input_files.already_holds(path, text)
    there.unlink()
    document = json.loads(_TYPED["cell"])
    name = next(iter(document["initial"]))
    document["initial"][name] = 0.625
    path.write_text(json.dumps(document), encoding="utf-8")                         # typed by hand
    assert input_files.already_holds(path, text) and input_files.may_write(path, text)
    values = file_manager.parse_values_file(path)
    path.write_text(input_files.cell_text(*values), encoding="utf-8")               # PRISM's own
    assert not input_files.already_holds(path, text) and input_files.may_write(path, text) is None


def test_a_text_file_is_not_said_to_be_a_persons(tmp_path):
    """A text file of a name may be a person's, or one an earlier PRISM wrote: the sentence says only that it is text."""
    for kind, holds in (("bounds", "other ranges"), ("cell", "other usual values"), ("units", "other units")):
        _file(tmp_path, "default.txt", _AS_TEXT[kind])
        why = input_files.may_write(tmp_path / "default.json", _written(kind))
        assert why.startswith(f"default.txt holds {holds} than this page, and PRISM does not write over a text file"), why
        assert "you wrote" not in why


def test_a_file_is_prisms_own_until_a_person_changes_it(tmp_path):
    """A cell PRISM wrote is its own, saved again with other line ends too; one changed by hand, one typed by hand in
    either format, one that does not read and one that is not there are not."""
    path = tmp_path / "default.json"
    assert not input_files.is_prisms_own(path)
    for text, own in ((_written("cell"), True), (_written("cell").replace("\n", "\r\n"), True),
                      (_written("cell").replace("0.8", "0.7"), False), (_TYPED["cell"], False), ("{", False), ("[]", False)):
        path.write_text(text, encoding="utf-8", newline="")
        assert input_files.is_prisms_own(path) is own, text
    _file(tmp_path, "typed.txt", _AS_TEXT["cell"])
    assert not input_files.is_prisms_own(tmp_path / "typed.txt")


def test_a_file_changed_without_its_values_seeming_to_change_is_still_a_persons(tmp_path):
    """Three changes by hand that a careless mark would miss: the order of the parameters, which decides each one's
    column; a name given twice, whose last value Python's reader keeps, so that the values read are PRISM's; and a word
    of the person's own beside the values. So are a file that no longer reads, and a folder of that name."""
    path = tmp_path / "default.json"
    own = _written("bounds")
    new = input_files.bounds_text({"k": (0.02, 5)}, {}, {})
    k, n = '    "k": [0.01, 5.0]', '    "n": [10.0, 300.0]'
    assert f"{k},\n{n}\n" in own
    for changed in (own.replace(f"{k},\n{n}\n", f"{n},\n{k}\n"), own.replace(k, f'    "k": [1.0, 2.0],\n{k}'),
                    own.replace("{\n", '{\n  "note": "mine",\n', 1), own.replace("5.0]", "5.0")):
        assert changed != own
        path.write_text(changed, encoding="utf-8")
        assert "by hand" in (input_files.may_write(path, new) or ""), changed
    path.unlink()
    path.mkdir()
    assert "default.json" in (input_files.may_write(path, new) or "")


@pytest.mark.parametrize("kind", list(_TYPED))
def test_the_same_values_are_known_in_either_format(kind, tmp_path):
    """The file of a name holds what PRISM would write when its names, numbers and order are the same, whether it is
    PRISM's own, typed by hand or text; not when nothing is there, when a value or the order differs, when it cannot be
    read, or when both formats stand."""
    path, text = tmp_path / "default.json", _written(kind)
    assert input_files.already_holds(path, text) is False
    for name, held in (("default.json", text), ("default.json", _TYPED[kind]), ("default.txt", _AS_TEXT[kind])):
        there = _file(tmp_path, name, held)
        assert input_files.already_holds(path, text) is True, (name, held)
        there.unlink()
    swapped = {"bounds": ("k in (0.01, 5)\nn in (10, 300)", "n in (10, 300)\nk in (0.01, 5)"),
               "cell": ("k = 0.8\nn = 50", "n = 50\nk = 0.8"), "units": ("nm ms", "ms nm")}[kind]
    other = {"bounds": ("0.01", "0.02"), "cell": ("0.8", "0.9"), "units": ("nm", "um")}[kind]
    for change in (swapped, other):
        assert change[0] in _AS_TEXT[kind]
        there = _file(tmp_path, "default.txt", _AS_TEXT[kind].replace(*change))
        assert input_files.already_holds(path, text) is False, change
        there.unlink()
    there = _file(tmp_path, "default.json", _TYPED[kind][:-1])
    assert input_files.already_holds(path, text) is False
    there.write_text(text, encoding="utf-8")
    twin = _file(tmp_path, "default.txt", _AS_TEXT[kind])
    assert input_files.already_holds(path, text) is False
    twin.write_bytes(b"\xff\xfe\x00")
    there.unlink()
    assert input_files.already_holds(path, text) is False


# ── the lists ────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_a_folder_lists_its_files_of_either_format_by_name(tmp_path):
    """The files at the folder's top of either ending, by name; no file in a folder within, no folder, no other ending;
    nothing for a folder that is not there. A stem names its one file, None when there is none."""
    for name in ("b.txt", "a.json", "c.JSON", "notes.md", "b.txt.tmp"):
        _file(tmp_path, name, "")
    (tmp_path / "within").mkdir()
    _file(tmp_path / "within", "d.json", "")
    (tmp_path / "folder.txt").mkdir()
    assert [path.name for path in input_files.listed(tmp_path)] == ["a.json", "b.txt", "c.JSON"]
    assert input_files.listed(tmp_path / "nowhere") == []
    assert input_files.named(tmp_path, "a", "cell") == tmp_path / "a.json"
    assert input_files.named(tmp_path, "b", "cell") == tmp_path / "b.txt"
    assert input_files.named(tmp_path, "folder", "cell") is None and input_files.named(tmp_path, "z", "cell") is None
    _file(tmp_path, "b.json", "")
    with pytest.raises(Refusal, match="'b.json'.*'b.txt'") as refused:
        input_files.named(tmp_path, "b", "cell")
    assert refused.value.field == "cell"


def test_a_cell_is_found_by_its_name_in_either_format(tmp_path, monkeypatch, caplog):
    """A JSON cell beside text ones, in a copy of the model's folder: the local map takes it by its name and, with none
    named, among the folder's cells; a name no file has is refused with the names there are, the JSON one's too; and the
    page that offers the cells reads and offers it. One that stands in both formats is left out of the folder's cells,
    warned of, and the page reads it as no cell."""
    from core.experiments import read_experiment
    from core.gui.panels.inference.report_page import cells_holding, cells_read
    from core.SBI import design_draws, local_map
    from tests._fixtures import models_of_your_own
    models = inputs_of_your_own(monkeypatch, tmp_path / "inputs")
    folder = models / TYPED_MODEL.lower() / "cells"
    held = _as_json(folder / "master_spont_tier1.txt")
    assert '"k": 0.8' in held
    _file(folder, "typed.json", held.replace('"k": 0.8', '"k": 0.9'))
    cfg = typed_cfg("master_tier1.txt")
    experiment = read_experiment(config.experiments_folder(TYPED_MODEL) / "spontaneous-pair.json")
    designs = design_draws.designs_of(experiment)

    def points(cells):
        with models_of_your_own():
            return local_map.points_of(cfg, local_map.BoxDraws(cfg, experiment), experiment, designs, cells=cells,
                                       prior_draws=0, seed=1, margin=0.01)

    assert [point.cells for point in points(("typed",))] == [("typed",)]
    assert [point.cells for point in points(None)] == [("master_spont_tier1",), ("typed",)]
    assert points(("typed",))[0].physical[list(cfg.params_dict).index("k")] == 0.9
    with pytest.raises(Refusal) as refused:
        points(("nosuch",))
    assert refused.value.field == "cell" and "master_weak, typed" in str(refused.value), refused.value
    (folder / "typed.json").write_text(held.replace('"k": 0.8', '"k": true'), encoding="utf-8")
    with pytest.raises(Refusal) as refused:
        points(("typed",))
    said = str(refused.value)
    assert refused.value.field == "cell" and said.startswith("The cell file 'typed.json' cannot be read at 'k'"), said
    assert said.count("cannot be read") == 1, f"the sentence opens twice: {said}"
    (folder / "typed.json").write_text(held.replace('"k": 0.8', '"k": 0.9'), encoding="utf-8")
    read = cells_read(cfg)
    assert list(read) == ["master_entrained", "master_spont", "master_spont_tier1", "master_weak", "typed"]
    assert read["typed"]["k"] == 0.9 and cells_holding(cfg, read) == ("master_spont_tier1", "typed")
    shutil.copy(folder / "master_spont_tier1.txt", folder / "typed.txt")
    caplog.set_level(logging.WARNING, logger="core")
    assert [point.cells for point in points(None)] == [("master_spont_tier1",)]
    warned = [record.getMessage() for record in caplog.records if record.name == local_map.__name__]
    assert any("'typed.json'" in one and "'typed.txt'" in one for one in warned), warned
    assert cells_holding(cfg, cells_read(cfg)) == ("master_spont_tier1",)
