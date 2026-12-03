"""A set training's kept fit: the set trainer's (core/SBI/set_training.py) training kept partway, in the file layout of
today's kept fits (core/SBI/fit_state.py), and the list of the ones kept.

THE RECORD. A record of the store's kind ``fit``, as today's: its header, its two states, its lock, its manifest and its
log, saved after every pass by the three-step atomic save inside the deferred-cancel section, made at the first pass
saved and removed once the training's posterior is written (``SetFitSession``, today's session with this design's
identity). Its identity holds ``design``, ``DESIGN``, and the parts the set trainer fills (``IDENTITY_PARTS``): the
prior, the family, the statistic sets, the simulator, the clock, the training's settings, the code, the libraries and
the network's shape. Today's lists of kept trainings skip a record whose identity names a design (``fit_state.kept_fits``
and the two that read it), and this module's list holds only the records of this design (``kept_set_fits``).

THE CODE. A kept set training is resumed only while the code that draws its rows, simulates and reads them, encodes them
and trains the flow is the code it was kept with: ``SET_FIT_CODE`` names it, each name a function, a class or a whole
module whose source is digested, as this process loaded it (``present_code``). An edit inside any of it, a comment
even, leaves every set training kept before it one that cannot be resumed. The libraries are held as today's are.

A resume's other checks (the prior, the family, the sets, the simulator, the clock and the settings) are the trainer's,
made before anything is built; the network's shape is checked once the networks are built. Nothing here touches the
card, and no front end reaches this module.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

from core.refusals import Refusal
from core.SBI import fit_state

log = logging.getLogger(__name__)

#: The design a set training's kept fit names in its identity.
DESIGN = "sets/1"

#: The parts of a kept set training's identity, in the order they are compared.
IDENTITY_PARTS = ("design", "prior", "family", "sets", "simulator", "clock", "settings", "code", "libraries", "network")

#: The functions, classes and modules whose source makes up a kept set training's code: every function and class of the
#: trainer's own, in its order, the set encoder and the convolutions it builds, the generic set's computations, the
#: draws of designs and their tags, the set simulation call and its reduction, and the flow's builder.
SET_FIT_CODE: tuple[str, ...] = (
    "core.SBI.set_training.SetRecipe",
    "core.SBI.set_training.log_params_of",
    "core.SBI.set_training.latent_prior_and_transform",
    "core.SBI.set_training.to_typed",
    "core.SBI.set_training.Rows",
    "core.SBI.set_training.RowDraws",
    "core.SBI.set_training.batch_length",
    "core.SBI.set_training.call_length",
    "core.SBI.set_training.pass_calls",
    "core.SBI.set_training.split_batches",
    "core.SBI.set_training.split_calls",
    "core.SBI.set_training.cut_call",
    "core.SBI.set_training.encoder_shape",
    "core.SBI.set_training._peak",
    "core.SBI.set_training.measured_frames",
    "core.SBI.set_training._whole",
    "core.SBI.set_training._knobs",
    "core.SBI.set_training._chosen",
    "core.SBI.set_training._clock_of",
    "core.SBI.set_training.fit_identity",
    "core.SBI.set_training._refuse_what_cannot_train",
    "core.SBI.set_training._refuse_a_changed_identity",
    "core.SBI.set_training.Validation",
    "core.SBI.set_training._state_of",
    "core.SBI.set_training._Training",
    "core.SBI.set_training.train_sets",
    "core.SBI.set_encoder.SetEncoder",
    "core.SBI.set_encoder.fit_set_scaling",
    "core.SBI.set_encoder.flags_of",
    "core.SBI.hybrid.convolutions",
    "core.SBI.generic_set",
    "core.SBI.design_draws.draw_designs",
    "core.SBI.design_draws.tag_features",
    "core.SBI.set_simulation.SetSimulator",
    "core.SBI.set_simulation.reduce_group",
    "core.SBI.set_simulation.normalised",
    "core.SBI.hybrid_training.build_flow",
)


def present_code() -> dict[str, str]:
    """``{dotted name: digest}`` of ``SET_FIT_CODE`` as this process loaded it (``fit_state.loaded_code``): what a set
    training records as its code, and what a kept one is held to."""
    return fit_state.loaded_code(SET_FIT_CODE)


class SetFitSession(fit_state.FitSession):
    """The kept record of one set training: today's session (``fit_state.FitSession``), its identity's parts this
    design's, and its lines of a resume and of a stop before the first pass its own. Made as today's is, with the parts
    known before the fit (every part but the settings and the network's shape, which come from the fit's start at its
    first save), or reopened by ``reopen`` to resume a kept one; ``identity`` must hold ``design``."""

    identity_parts = IDENTITY_PARTS

    @classmethod
    def _say_resuming(cls, fit_id: str, passes: int, best: "float | None", since: int) -> None:
        """Say the pass the resume starts after and the best validation loss so far. A set training draws fresh rows
        every batch, so nothing is read back first."""
        log.info(f"[sets] resuming the kept training {fit_id} after pass {passes} ("
                 + (f"best validation loss {best:.4g}, {since} passes since the best" if best is not None
                    else "no finite validation loss yet")
                 + "); nothing is read back first.")

    def _say_nothing_kept(self) -> None:
        """Say that a stop came before the first pass was kept: a set training keeps no simulation set, so nothing of
        it is left."""
        log.info("[sets] the training stopped before its fit saved a pass, so no kept training was made.")

    def _say_kept_epoch(self) -> None:
        """Nothing: the set trainer says each pass's line before the pass is saved, so a stop at the save's own line
        never ends the run before it."""


def _held(value, *kinds):
    """``value`` when it is exactly of one of ``kinds``, else None: a hand edit can leave anything in a record, and a
    truth value is no number."""
    return value if type(value) in kinds else None


def _number(value) -> "float | None":
    """A float, or None for what is not a finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _why_not(state: str, body: dict, identity: dict, now: dict) -> "str | None":
    """Why the kept set training cannot be resumed now, or None when it can: the first that holds of a running
    training, a record marked so, and the code or the libraries changed since it was kept."""
    if state == "running":
        return "a running process is training it"
    if body.get("unresumable"):
        return str(body["unresumable"])
    difference = fit_state.first_difference(identity, now, parts=("code", "libraries"))
    if difference is None:
        return None
    if difference.part == "code":
        return (f"the code that draws, simulates, reads or trains has changed since this training was kept "
                f"({difference.name})")
    if difference.name == "sbi_trainer_files":
        return "the installed sbi trainer files have changed since this training was kept"
    return f"{difference.name} was {difference.kept} when this training was kept, and is {difference.now} now"


def kept_set_fits(store) -> "list[fit_state.KeptFit]":
    """Every kept set training with a record, newest first, read as today's list reads a kept training
    (``fit_state.KeptFit``), with whether it can be resumed now and, when it cannot, why. Only records whose identity
    names ``DESIGN`` are listed; the code and the libraries are read once per call, as this process loaded them."""
    now = {"code": present_code(), "libraries": fit_state.loaded_libraries()}
    out = []
    for row in store.list("fit"):
        if not row.complete:
            continue
        try:
            m = store.get("fit", row.id)
        except Exception:                           # noqa: BLE001 -- removed since it was listed
            continue
        body = m.body
        identity = body.get("identity") if isinstance(body.get("identity"), dict) else {}
        if identity.get("design") != DESIGN:
            continue
        progress = body.get("progress") if isinstance(body.get("progress"), dict) else {}
        stopped = body.get("stopped") if isinstance(body.get("stopped"), dict) else {}
        state = row.fit_state or fit_state.state_word(row.path, body)
        why = _why_not(state, body, identity, now)
        out.append(fit_state.KeptFit(
            id=m.id, path=Path(row.path), created=m.created, posterior_name=body.get("posterior_name") or "",
            note=m.note, state=state, passes=progress.get("passes"),
            best_validation_loss=progress.get("best_validation_loss"),
            passes_since_best=progress.get("passes_since_best"), saved_at=progress.get("saved_at"),
            parents=dict(m.parents), inputs=dict(m.inputs), identity=identity, region=body.get("region"),
            config=dict(m.config), can_resume=why is None, why_not=why,
            stopped_on_purpose=_held(stopped.get("on_purpose"), bool), stopped_at=_held(stopped.get("at"), str),
            stop_reason=_held(stopped.get("reason"), str), processes=_held(progress.get("processes"), int),
            wall_seconds=_number(_held(progress.get("wall_seconds"), float, int)),
            save_error=_held(body.get("save_error"), str)))
    return out


def kept_set_fit(store, ref: str) -> fit_state.KeptFit:
    """The kept set training whose id is ``ref``, read as the list reads it. Refused, naming the kept training to
    resume, when the store keeps no set training with that id."""
    ref = str(ref).strip()
    for kept in kept_set_fits(store):
        if kept.id == ref:
            return kept
    raise Refusal(f"There is no kept set training with the id {ref!r} in the store.", field="resume_fit")
