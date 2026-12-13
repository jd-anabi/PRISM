"""How every flag of ``python -m core`` states its default: one table, keyed by subcommand and flag.

Each flag that takes a value is in exactly one of three classes.

- VALUE: the help ends with "(default X)", written by ``core.refusals.default_clause`` or
  ``default_text`` -- the same helpers that end a refusal line -- so a help page and a refusal never
  state one default two ways. X is, in this order: the parser's own default, when it is neither None
  nor ''; else the literal this table pins for that subcommand and flag; else the refusal registry's
  default for the flag's field key, found by reading ``core/tool/fields.py``'s FLAG in reverse.
- BEHAVIOUR: what happens without the flag is not a value but a rule ("the model folder the bounds
  file is in, upper-cased"), and the help ends with "(default <that phrase>)".
- NONE: no default clause at all. A required flag, a flag that only names an input, and --name and
  --note, whose help says instead what an empty value means ("unnamed", "no note").

WHY A PINNED LITERAL OUTRANKS THE REGISTRY. The registry's default is the one a refusal line prints,
and a few of its keys are worded for another subcommand: the seed's reads "none: one is drawn and
recorded", which is what validate does, while the diagnostics seed with 0. A literal
pinned here says what THIS subcommand does, and tests/test_tool.py checks each one against the
signature or constant that owns it.

Every value flag of every subcommand has an entry: a flag added without one fails that test, naming
the subcommand and the flag, rather than printing a help page with no default.

TORCH-FREE, like the parsers it describes: ``--help`` must never import ``core.config``, which
imports torch, so this module imports only ``core.refusals`` and ``core.tool.fields``, and both of
those import nothing but the standard library.
"""
from core.refusals import default_clause, default_text

from .fields import FLAG

VALUE, BEHAVIOUR, NONE = "value", "behaviour", "none"


def _value(*flags) -> dict:
    """Value flags whose default the parser or the refusal registry states truly."""
    return {f: (VALUE, None) for f in flags}


def _none(*flags) -> dict:
    """Flags that state no default: required ones, and those that only name an input."""
    return {f: (NONE, None) for f in flags}


# the groups the shared flag helpers add (core/tool/config_args.py)
_CONFIG = {"--bounds": (NONE, None),                       # add_config_flags
           "--model": (BEHAVIOUR, "the model folder the bounds file is in, upper-cased"),
           "--chi": (VALUE, "--no-chi"), "--chi-k": (VALUE, None), "--device": (VALUE, None)}
_CONFIG_NO_CHI = {f: e for f, e in _CONFIG.items() if f not in ("--chi", "--chi-k")}   # chi=False
_NAMES = {"--name": (NONE, None), "--note": (NONE, None)}
_TRAINING = _value("--num-runs", "--run-size", "--hidden-features", "--num-transforms",
                   "--learning-rate", "--stop-after-epochs", "--max-epochs", "--checkpoint-every")
_FISHER = _value("--fisher-m", "--fisher-dz", "--fisher-points")
_RESUME = {"--resume": (VALUE, None)}
_RESUME_FIT = {"--resume-fit": (BEHAVIOUR, "a new training")}            # train, tsnpe and sets train only
_PROBE = {"--m": (VALUE, None), "--m-noise": (VALUE, None), "--rel": (VALUE, None),
          "--min-valid": (VALUE, "0.5"), "--seed": (VALUE, "0")}

_PER_LEAF = {
    "prior": {**_CONFIG_NO_CHI, **_NAMES,
              **_value("--num-iterations", "--sweep-batch", "--max-sets", "--walk-step",
                       "--stability-units", "--min-cluster-size", "--min-samples")},
    "train": {**_CONFIG, **_NAMES, **_none("--prior"), **_TRAINING, **_FISHER, **_RESUME, **_RESUME_FIT},
    "validate": {**_CONFIG, **_NAMES, **_none("--posterior"),
                 **_value("--n-cal", "--cal-n-scales", "--posterior-samples"), "--seed": (VALUE, None)},
    "infer": {**_CONFIG, **_NAMES,
              **_none("--posterior", "--cell", "--spont", "--t-obs", "--forced", "--drive",
                      "--f0-si"),
              **_value("--n-samples")},
    "tsnpe": {**_CONFIG, **_NAMES, **_none("--posterior", "--observation"),
              **_value("--directions", "--level"), **_TRAINING, **_RESUME, **_RESUME_FIT},
    # the family of sets of recordings: the trainer's budget is given in minutes and handed on in seconds, and its
    # frames are measured on the card when not given
    "sets train": {**_CONFIG_NO_CHI, **_NAMES, **_none("--prior", "--experiment"),
                   "--set": (BEHAVIOUR, "the generic set, whole"),
                   "--seed": (BEHAVIOUR, "none: one is drawn and recorded, or a resumed training's own"),
                   "--budget-minutes": (VALUE, "360"), **_value("--pass-rows", "--validation-rows", "--max-passes"),
                   "--batch-frames": (BEHAVIOUR, "measured on the card, or a resumed training's own"),
                   "--call-frames": (BEHAVIOUR, "measured on the card, or a resumed training's own"),
                   **_value("--trainings"), **_RESUME_FIT, "--continue-after": (BEHAVIOUR, "a new training")},
    # an average of set trainings: its members are named, once each, and nothing else is set but the consent to
    # average the narrowed trainings of a round
    "sets average": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior")},
    # an inference from recordings, or from a cell simulated at a design, whose seed is drawn and recorded when not given
    "sets infer": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior", "--experiment", "--recording"),
                   "--frame-interval": (BEHAVIOUR, "none: each recording gives its own after @"),
                   **_none("--cell", "--design"), "--seed": (VALUE, None),
                   **_value("--n-samples"), **_none("--observation-name")},
    "sets sbc": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior", "--design"),
                 **_value("--observations", "--n-samples"), "--seed": (VALUE, None)},
    "sets ppc": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior", "--design", "--observation"),
                 "--observations": (VALUE, "100"),
                 "--draws": (BEHAVIOUR, "a hundred times the tests, three a recording"), "--seed": (VALUE, None)},
    # the pass rule: its sizes the checks' full sizes, which the registry states, and every design without --design
    "sets pass-rule": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior"),
                       "--design": (BEHAVIOUR, "every design of the posterior, a narrowed one's round's alone"),
                       **_value("--observations", "--n-samples", "--predictive-observations"), "--seed": (VALUE, None)},
    "sets step": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior", "--design"),
                  "--observations": (VALUE, "2000"), "--seed": (VALUE, None)},
    "sets input-use": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior"),
                       "--rows": (VALUE, "8192"), "--seed": (VALUE, None)},
    # a narrowing round: its level and count of directions answer to the names a refusal of them gives, so their
    # defaults are pinned here, and its budget and frames are the set trainer's
    "sets round": {**_CONFIG_NO_CHI, **_NAMES, **_none("--posterior", "--prior", "--observation"),
                   "--hpd-level": (VALUE, "0.999"), "--n-directions": (VALUE, "5"),
                   "--seed": (BEHAVIOUR, "none: one is drawn and recorded, or a resumed round's own"),
                   "--budget-minutes": (VALUE, "360"), **_value("--pass-rows", "--validation-rows", "--max-passes"),
                   "--batch-frames": (BEHAVIOUR, "measured on the card, or a resumed round's own"),
                   "--resume-fit": (BEHAVIOUR, "a new round"), "--continue-after": (BEHAVIOUR, "a new round")},
    # the timing of a short set training takes the trainer's flags but the resumption of a kept training
    "sets timing": {**_CONFIG_NO_CHI, **_NAMES, **_none("--prior", "--experiment"),
                    "--set": (BEHAVIOUR, "the generic set, whole"),
                    "--seed": (BEHAVIOUR, "none: one is drawn and recorded"),
                    "--budget-minutes": (VALUE, "360"), **_value("--pass-rows", "--validation-rows", "--max-passes"),
                    "--batch-frames": (BEHAVIOUR, "measured on the card"),
                    "--call-frames": (BEHAVIOUR, "measured on the card")},
    # the card test of sets of recordings: its own store, as smoke's, and the model's own prior built unless one is named
    "sets smoke": {"--device": (VALUE, None), "--seed": (VALUE, None),
                   "--store-root": (BEHAVIOUR, "a fresh temporary directory, left on disk"),
                   "--prior": (BEHAVIOUR, "the model's own, built on its kernel over the same box")},
    "sbc": {**_CONFIG, **_NAMES, **_none("--posterior"), **_value("--repeats", "--cal-n-scales"),
            "--n-cal": (VALUE, "2000"), "--posterior-samples": (VALUE, "1000"),
            "--chi-k-fixed": (BEHAVIOUR, "pooled over the training mixture"),
            "--seed": (VALUE, "0")},
    "identifiability rotation": {**_CONFIG, **_NAMES, **_none("--posterior"),
                                 **_value("--n-worst", "--top-n")},
    "identifiability laplace": {**_CONFIG, **_NAMES, **_none("--posterior", "--cell", "--t-obs"),
                                **_value("--n-points"), **_PROBE,
                                "--sd-identified": (VALUE, "0.3")},
    "identifiability jacobian": {**_CONFIG, **_NAMES, **_none("--cell", "--t-obs"), **_PROBE,
                                 "--zero-tol": (VALUE, "0.05"), "--noise-eps": (VALUE, "1e-06")},
    "ablation": {**_CONFIG, **_NAMES, **_none("--posterior"), **_value("--rows", "--n-sweep")},
    "probes band": {**_CONFIG_NO_CHI, **_NAMES, **_none("--cell"),
                    "--lengths": (BEHAVIOUR, "five log-spaced from the shortest expected recording to "
                                             "this cell's training ceiling"),
                    "--multipliers": (BEHAVIOUR, "four across the configured band plus one control at "
                                                 "twice its top"),
                    "--drives": (BEHAVIOUR, "the configured chi drive"),
                    "--repeats": (VALUE, "24"),
                    "--cycle-caps": (BEHAVIOUR, "the configured cycle ceiling only"),
                    "--cv-max": (VALUE, "0.2"),
                    "--phase-max": (BEHAVIOUR, "not judged"),
                    "--snr-min": (VALUE, "3.0"),
                    "--sup-min": (VALUE, "0.5"),
                    "--peak-window": (VALUE, "0.1"),
                    "--seed": (VALUE, "0")},
    "probes mask": {**_CONFIG_NO_CHI, **_NAMES, **_none("--prior"),
                    "--num-runs": (VALUE, "12"),
                    "--run-size": (VALUE, "32"),
                    "--chi-k-fixed": (BEHAVIOUR, "pooled over the training mixture"),
                    "--seed": (VALUE, "0")},
    "probes drive": {**_CONFIG_NO_CHI, **_NAMES, **_none("--cell"),
                     "--t-obs": (VALUE, "5.0"),
                     "--repeats": (VALUE, "16"),
                     "--detune": (VALUE, "1.4"),
                     "--strengths": (BEHAVIOUR, "sixteen from 0.01 to 20, plus the configured chi drive"),
                     "--free-min": (VALUE, "0.7"),
                     "--captured-max": (VALUE, "0.1"),
                     "--peak-window": (VALUE, "0.02"),
                     "--clarity-min": (VALUE, "3.0"),
                     "--seed": (VALUE, "0")},
    "smoke": {**_CONFIG, **_none("--cell", "--prior"), "--t-obs": (VALUE, "1.0"),
              **_value("--seed", "--stages", "--num-runs", "--run-size", "--n-cal", "--max-epochs",
                       "--hidden-features", "--num-transforms"),
              "--store-root": (BEHAVIOUR, "a fresh temporary directory, left on disk"), **_RESUME},
    # the artifacts family names its kind and artifact positionally; only two modes take a value flag
    "artifacts list": {},
    "artifacts show": {},
    "artifacts note": _none("--note"),
    "artifacts rm": {},
    "artifacts sweep": {},
    "artifacts summary": _none("--out"),
}

LEAVES = tuple(_PER_LEAF)
DEFAULT_CLASS: dict[tuple[str, str], tuple[str, str | None]] = {
    (leaf, flag): entry for leaf, flags in _PER_LEAF.items() for flag, entry in flags.items()}


def default_for(leaf_path: str, action) -> str | None:
    """The whole default clause for one flag, leading space included (" (default X)"), or None for
    a flag of class NONE. ``leaf_path`` is the subcommand as typed after ``python -m core``
    ("sbc", "identifiability laplace"); ``action`` is the argparse action the flag built.

    A flag with no entry raises KeyError, and a value default with no single field key to read it
    from raises LookupError, each naming the subcommand and the flag."""
    flag = action.option_strings[0]
    try:
        cls, text = DEFAULT_CLASS[(leaf_path, flag)]
    except KeyError:
        raise KeyError(f"{leaf_path} {flag}: no entry in DEFAULT_CLASS") from None
    if cls == NONE:
        return None
    if cls == BEHAVIOUR:
        return default_text(text)
    if cls != VALUE:
        raise ValueError(f"{leaf_path} {flag}: unknown default class {cls!r}")
    if action.default not in (None, ""):
        return default_text(str(action.default))
    if text is not None:
        return default_text(text)
    keys = [key for key, f in FLAG.items() if f == flag]
    if len(keys) > 1:
        keys = [key for key in keys if key == action.dest.lower()]
    if len(keys) != 1 or not default_clause(keys[0]):
        raise LookupError(f"{leaf_path} {flag}: no single field key with a default states this "
                          f"flag's default (found {keys}); pin its value in DEFAULT_CLASS")
    return default_clause(keys[0])
