"""Session state for Parameter inference: the config + the artifacts produced by each stage, held so the
GUI can drive the pipeline one stage at a time (build prior -> train posterior -> validate -> infer)."""
from dataclasses import dataclass
from typing import Any

#: The statistic sets a draft reads unless it is told otherwise, beside the learned part: the generic set, whole. With
#: the learned part, the hybrid.
HYBRID = (("generic", None),)
#: The name of the experiment a model's list opens on when nothing is remembered, where the model has one of that name.
USUAL_EXPERIMENT = "development"
#: Said, under the model, of a draft whose model the registry does not hold: no configuration can be made of it.
UNKNOWN_MODEL_TEXT = "PRISM holds no model named {}, so no configuration can be made of it."


def opens_on(names) -> str:
    """The experiment of ``names``, those of a model in their order, that its list opens on when nothing is remembered, and
    that a plan which names none is filled with: the one named ``development``, where there is one, else the first; the name
    itself where there is none."""
    return USUAL_EXPERIMENT if USUAL_EXPERIMENT in names or not names else names[0]


def usual_sets(variables: int) -> tuple:
    """The statistic sets step 1 opens at for an experiment that records ``variables`` variables, beside the learned
    part: ``HYBRID`` for one, and for several the between set beside it, whole, the numbers read off each pair of them.
    Those the trainer reads when it is named none."""
    return HYBRID + ((("between", None),) if variables > 1 else ())


@dataclass
class ConfigDraft:
    """The MODEL-level choices made in step 1, Model and options, before a bounds file exists.

    A SimConfig cannot be built without bounds -- the bounds file is what declares which parameters are
    inferred, in what order, and over what range. So step 1 records intent here, and the Prior step turns it
    into a SimConfig once a bounds file is chosen.

    ``experiment`` is the experiment the posterior is trained for, by its file's stem in the model's folder of
    experiments; ``sets`` the statistic sets read, each a set's name and the numbers or groups chosen from it
    (None for the whole set); ``learned`` whether the learned part is read. The configuration it makes is of the
    design on sets of recordings: no frequency response and no rotation, which no draft holds.
    """
    model: str
    experiment: str
    sets: tuple = HYBRID
    learned: bool = True
    units_override: Any = None          # units file path / token tuple; None => the per-model default

    def make_config(self, bounds_path: str = None, *, bounds_dicts=None, hw=None):
        """Turn this draft + a bounds source into a SimConfig (the Prior step's first act), with the model's own
        labels and its noise's dependence on the state, as the registry holds them.

        Pass either a bounds FILE path or hand-entered ``bounds_dicts`` -- exactly one. ``hw``, the device the
        configuration is made for, None for the one this computer offers, as with no ``hw`` at all. A model the
        registry does not hold is refused under the model, before anything is read. The file is taken in whatever
        order it lists the parameters: the Prior step lists the model's own folder, and a typed model's prior is built
        over a file of that folder alone, each parameter screened under its own name. The frame interval is the
        experiment's, read from its file now, so that a prior is screened at the step its training takes, and its record
        keeps that file: a file that cannot be read is refused under the experiment, and a time scale too long for its
        frames under the bounds."""
        from core import cli, registry
        from core.refusals import Refusal
        spec = registry.get(self.model)
        if spec is None:
            raise Refusal(UNKNOWN_MODEL_TEXT.format(self.model), field="model")
        experiment = self.read_experiment() if self.experiment else None
        return cli.make_sim_config(
            self.model, list(spec.labels), registry.state_dep_drift(self.model), bounds_path, bounds_dicts=bounds_dicts,
            units_override=self.units_override, hw=hw,
            frame_interval=None if experiment is None else experiment.frame_interval, framed_by=experiment)

    def experiment_path(self):
        """The file of the experiment the draft trains for, at the top of the model's folder of experiments."""
        from core import config
        return config.experiments_folder(self.model) / f"{self.experiment}.json"

    def read_experiment(self):
        """The experiment the draft trains for, read from its file (``experiment_path``): an ``ExperimentRefusal``, under
        the experiment, for a file that cannot be read or holds a problem."""
        from core import experiments
        return experiments.read_experiment(self.experiment_path())


@dataclass
class SbiSession:
    draft: Any = None               # ConfigDraft from step 1, Model and options (model + units + knobs)
    cfg: Any = None                 # SimConfig (built at the Prior stage, once bounds are chosen)
    inf_prior: Any = None           # artifacts.LoadedPrior -- .prior (ProductPrior), .id, .manifest
    posterior: Any = None           # set_records.LoadedSetPosterior -- .encoder, .estimator, .experiment,
                                    # .region (a narrowed one's), .members, .id, .manifest
    observation: Any = None         # set_inference.LoadedSetObservation -- the Inference step's last product; the
                                    # Narrowing round's input

    def reset_downstream(self, from_stage: str) -> None:
        """Invalidate artifacts that depend on an earlier stage when it is re-run. Everything here is
        already on disk (every stage writes at completion), so this only drops the session's handles."""
        order = ["config", "prior", "posterior", "validate"]
        i = order.index(from_stage)
        if i <= order.index("prior"):
            self.inf_prior = self.observation = None     # an observation is tied to a config's conditioning
        if i <= order.index("posterior"):
            self.posterior = None
