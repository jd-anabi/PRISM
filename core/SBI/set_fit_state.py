"""A set training's kept fit: the set trainer's (core/SBI/set_training.py) training kept partway, in the file layout of
today's kept fits (core/SBI/fit_state.py), and the list of the ones kept.

THE RECORD. A record of the store's kind ``fit``, as today's: its header, its two states, its lock, its manifest and its
log, saved after every pass by the three-step atomic save inside the deferred-cancel section, made at the first pass
saved and removed once the training's posterior is written (``SetFitSession``, today's session with this design's
identity). Its identity holds ``design``, ``DESIGN``, and the parts the set trainer fills (``IDENTITY_PARTS``): the
prior, the family, the statistic sets, the simulator, the clock, the training's settings, the code, the libraries, the
network's shape and the kernels (a digest of each kernel's source the set simulation call built, NVRTC's version and the
card's driver's). Today's lists of kept trainings skip a record whose identity names a design (``fit_state.kept_fits``
and the two that read it), and this module's list holds only the records of this design (``kept_set_fits``). A
narrowing round's kept training (core/SBI/set_rounds.py) holds its region whole, which the round that resumes it reads
back, and its region's digest among its settings; its parents are the prior, the parent posterior and the observation.
A training of an average of several trainings run in turn (core/SBI/set_average.py) holds its place there in its
configuration, under ``averaging`` (``set_training.Averaging``): the average's name, the count of trainings, its number
among them, every one's seed, the ids of those finished before it, every training's name and the name the average was
asked for, which a resume reads back to go on to the average; a training of a narrowing round of an average holds its
place so beside the round's region.

THE CODE. A kept set training is resumed only while the code that draws its rows, simulates and reads them, encodes them
and trains the flow is the code it was kept with: ``SET_FIT_CODE`` names it, each name a function, a class or a whole
module whose source is digested, as this process loaded it (``present_code``): the trainer's import keeps every name
but those held in modules that import the trainer, which each of those keeps at the end of its own import
(``LOADED_BESIDE``, ``remember_loaded``). An edit inside any of it, a comment
even, leaves every set training kept before it one that cannot be resumed. A name's digest covers its own source
alone, so the list names, beside every function and class of the trainer: the set path's own modules and the
simulator the set call runs, each whole, their helpers and their constants with them (the set encoder, the design
draws, the set simulation call, the generic set, the statistic sets and their graphs; the fused simulator, the module
that prints its kernel and the record clock); and each shared function and class the trainer's draws, its simulation
call, the features it reads and its networks run, with the helpers each calls in its own module, down to a library:
the kernel's compiler, the generators' seeding, the prior's product and log-uniform draws, the box's bijections and the
parameters put in log space, a pass's keys and the validation's generator, the starts, the settling, the channel's and
the drives' scales and their units, today's features, the builders of the networks, and a narrowing round's one design,
built from its region's record with each recording's condition rebuilt from its own. It leaves out the shared
modules' constants (a constant has no source of its own, and naming such a module whole would tie every set training to
today's code beside it; the one the design draws read, each kind of component's settings in their order, the identity's
family holds by value), and what
decides no bit of a pass or decides it through a value the identity holds: the checks that only refuse, the memory's
planning (a call's bits do not depend on how memory cuts it), the code that builds what the trainer is handed (the
prior from its record, the model from its file, the experiment from its file, each held by the identity), the end
(the element spread and the record) and the kept record's own saving. The libraries are held as today's are.

A resume's other checks (the prior, the family, the sets, the simulator, the clock and the settings) are the trainer's,
made before anything is built; the network's shape is checked once the networks are built, and the kernels once the
set simulation call is built, each before any pass: another shape, a kernel of another source or another NVRTC marks the
kept training as one that cannot be resumed, and another driver is warned about. Nothing here touches the
card; the command line's ``sets train`` and ``sets round`` (core/tool/sets.py) reach this module through the averaged
training (core/SBI/set_average.py) and the round, and so does the window: its lists of kept trainings and of kept rounds
read the kept set trainings, and its Training and Narrowing round steps resume them through the averaged training and
the round.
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
IDENTITY_PARTS = ("design", "prior", "family", "sets", "simulator", "clock", "settings", "code", "libraries", "network",
                  "kernel")

#: The functions, classes and modules whose source makes up a kept set training's code (the module's account): every
#: function and class of the trainer's own, in its order; the set path's own modules and the simulator the set call
#: runs, each whole; then the shared functions and classes the trainer's draws, its simulation call, the features it
#: reads and its networks run, and those that build a narrowing round's design. The first name is the trainer's, whose
#: import brings every module named whole with it.
SET_FIT_CODE: tuple[str, ...] = (
    # the trainer
    "core.SBI.set_training.SetRecipe",
    "core.SBI.set_training.log_params_of",
    "core.SBI.set_training.latent_prior_and_transform",
    "core.SBI.set_training.to_typed",
    "core.SBI.set_training.Rows",
    "core.SBI.set_training.inside_region",
    "core.SBI.set_training.RegionRefusal",
    "core.SBI.set_training.RegionPrior",
    "core.SBI.set_training._repeated",
    "core.SBI.set_training.RowDraws",
    "core.SBI.set_training.batch_length",
    "core.SBI.set_training.call_length",
    "core.SBI.set_training.pass_calls",
    "core.SBI.set_training.split_batches",
    "core.SBI.set_training.split_calls",
    "core.SBI.set_training.cut_call",
    "core.SBI.set_training.encoder_shape",
    "core.SBI.set_training._peak",
    "core.SBI.set_training.longest_row",
    "core.SBI.set_training.measured_frames",
    "core.SBI.set_training._whole",
    "core.SBI.set_training.resolved_knobs",
    "core.SBI.set_training.chosen_sets",
    "core.SBI.set_training._clock_of",
    "core.SBI.set_training.Narrowing",
    "core.SBI.set_training.Averaging",
    "core.SBI.set_training.fit_identity",
    "core.SBI.set_training._refuse_what_cannot_train",
    "core.SBI.set_training._refuse_a_changed_identity",
    "core.SBI.set_training.kernel_identity",
    "core.SBI.set_training._layout",
    "core.SBI.set_training._hold_to_the_kept_kernels",
    "core.SBI.set_training.Validation",
    "core.SBI.set_training._state_of",
    "core.SBI.set_training._Training",
    "core.SBI.set_training.train_sets",
    "core.SBI.set_training.trained_posterior",
    "core.SBI.set_training._TimedTraining",
    "core.SBI.set_training.timing_estimate",
    "core.SBI.set_training.time_sets",
    # the set path's own modules, whole: the set encoder, the design draws, the set simulation call, the generic set,
    # the statistic sets and their graphs
    "core.SBI.set_encoder",
    "core.SBI.design_draws",
    "core.SBI.set_simulation",
    "core.SBI.generic_set",
    "core.SBI.statistic_sets",
    "core.SBI.statistics_graphs",
    # the simulator the set call runs, whole: the fused simulator, the module that prints its kernel, and the record
    # clock that decides each recording's strides and steps; and the compiler's options
    "core.Solvers.fused",
    "core.Models.cuda_model",
    "core.SBI.clock",
    "core.Solvers.nvrtc.compile_ptx",
    # the rows' draws: the generators' seeding, the prior's product and log-uniform draws, the box's bijections and the
    # parameters it puts in log space, a pass's keys and the validation's generator
    "core.rng.seeded",
    "core.SBI.Priors.Product Prior.product_prior.ProductPrior",
    "core.SBI.Priors.log_uniform.LogUniform",
    "core.SBI.reparam.UnitToBoxTransform",
    "core.SBI.reparam.build_box_bijection",
    "core.SBI.reparam._resolve_log_params",
    "core.SBI.reparam.resolved_log_params",
    "core.SBI.reparam._log_mask",
    "core.SBI.reparam.build_rescale_bijection",
    "core.SBI.reparam.KeptInverse",
    "core.SBI.reparam.kept_inverse",
    "core.SBI.reparam.build_inferred_bijection",
    "core.SBI.training_rows.pass_keys",
    "core.SBI.training_rows.fixed_generator",
    # the set call's starts, its kernel's preparation, its settling, its channel's and its drives' scales, and their
    # units
    "core.SBI.Priors.user_prior.declared_inits",
    "core.SBI.Priors.user_prior.drawn_inits",
    "core.Helpers.model_store.is_random_start",
    "core.SBI.recordings.card_kernel",
    "core.SBI.recordings.channel_columns",
    "core.SBI.recordings.entry_scales",
    "core.SBI.recordings.into_entry_units",
    "core.SBI.recordings.settling",
    "core.drives.Component",
    "core.drives._drive_unit",
    "core.drives.scale_source",
    "core.drives.entry_scale",
    "core.drives._setting_names",
    "core.drives.component_in_cell_units",
    "core.drives.constants_in_cell_units",
    "core.Helpers.units.dimension",
    "core.Helpers.units._token_dimensions",
    "core.Helpers.units._first_of",
    "core.Helpers.units._power",
    "core.Helpers.units.cell_unit",
    "core.Helpers.units.to_cell",
    # today's features, which the features set reads
    "core.SBI.summaries.gen_stats",
    "core.SBI.statistics._logp",
    "core.SBI.statistics._cossin",
    "core.SBI.statistics._resolve_dt",
    "core.SBI.statistics.SummaryStatistics",
    "core.SBI.statistics.derive_valid_flags",
    # the networks' builders
    "core.SBI.hybrid.convolutions",
    "core.SBI.hybrid_training.build_flow",
    "core.SBI.set_records.build_networks",
    # a narrowing round's one design, built from its region's record, each recording's condition rebuilt from its own
    "core.SBI.set_rounds.designs_at",
    "core.SBI.set_inference.condition_of",
)


#: The names of ``SET_FIT_CODE`` held in modules that import the trainer. The trainer's import cannot keep them as they
#: were loaded, since their modules are not loaded whole when it ends: each of those modules keeps its own at the end of
#: its import (``remember_loaded``), and one never imported is read at its first use.
LOADED_BESIDE: tuple[str, ...] = ("core.SBI.set_rounds.designs_at", "core.SBI.set_inference.condition_of")


def remember_loaded(module: str) -> None:
    """Keep the names of ``SET_FIT_CODE`` that the module ``module`` (a dotted path) keeps as this process loaded them
    (``fit_state.remember_loaded_code``): the trainer's, every name but those of ``LOADED_BESIDE``; any other module's,
    its own names among those. Called as the last statement of the trainer's module and of each module
    ``LOADED_BESIDE`` names."""
    if module == "core.SBI.set_training":
        names = tuple(name for name in SET_FIT_CODE if name not in LOADED_BESIDE)
    else:
        names = tuple(name for name in LOADED_BESIDE if name.rpartition(".")[0] == module)
    fit_state.remember_loaded_code(names)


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
