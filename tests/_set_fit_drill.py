"""Run ``python -m core`` and end it at once, as a power cut would, right after a chosen pass of a training on sets of
recordings is saved.

A training of seconds cannot be stopped at an exact pass from outside, so this script runs the command-line tool with
the arguments it is given (``sets train`` and its flags) and, the moment the training's chosen pass is saved whole (its
state, its record and its line), ends the process at once, with exit code 9 and nothing cleaned up: no stop is
recorded, so the kept training reads as stopped unexpectedly, and its lock is freed by the system as the process dies.
A power cut also loses what the system had not yet written to disk; every file a resume reads is flushed to disk before
it is renamed into place, so the drill stands for one. The same command with ``--resume-fit`` and the kept training's
id then carries it on in a new process.

    python tests/_set_fit_drill.py --stop-after-pass N <the arguments of python -m core>

The store is the one the tool writes to (``PRISM_ARTIFACTS``), and the inputs are the suites' own, ``tests/inputs``,
read where they stand, unless ``PRISM_RESOURCES`` names a folder: never the models a person keeps unless they name
them. The resume, which this script does not run, reads the same with ``PRISM_RESOURCES`` naming ``tests/inputs``. Its
name does not start with ``test_``, so the suites
never collect it; ``tests/test_set_fit_drill.py`` runs it.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the repository root, from this file's place
os.environ.setdefault("PRISM_RESOURCES", str(Path(__file__).resolve().parent / "inputs"))     # read once, at an import
import core.__main__  # noqa: E402,F401 -- the OpenMP setting and the Agg backend, before torch; runs nothing

#: The exit code of a process the drill ended.
ENDED = 9


def main(argv: "list[str] | None" = None) -> int:
    """``--stop-after-pass N`` and then ``python -m core``'s own arguments; the tool's exit code, unless the training
    saves pass ``N``, when the process ends there with the exit code ``ENDED``."""
    parser = argparse.ArgumentParser(prog="_set_fit_drill", add_help=False, allow_abbrev=False)
    parser.add_argument("--stop-after-pass", dest="stop_after_pass", type=int, required=True, metavar="N")
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))

    from core.SBI import fit_state
    from core.tool import main as tool_main
    # A set training keeps its fit through a session of the kept-fit module's (set_fit_state.SetFitSession), whose
    # save after each pass is the base session's own.
    real = fit_state.FitSession.save_pass

    def save_pass(self, take):
        real(self, take)
        if self.passes == args.stop_after_pass:     # the last pass whose save went through whole
            # os._exit skips Python's own flush, and the last saved pass's line must reach the log; a flush that
            # fails (a console pipe closed early) must not turn the sudden end into an error stop.
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os._exit(ENDED)

    fit_state.FitSession.save_pass = save_pass
    try:
        return tool_main(rest)
    finally:
        fit_state.FitSession.save_pass = real


if __name__ == "__main__":
    raise SystemExit(main())
