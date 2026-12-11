"""Session state for Parameter inference: the config + the artifacts produced by each stage, held so the
GUI can drive the pipeline one stage at a time (build prior -> train posterior -> validate -> infer)."""
from dataclasses import dataclass
from typing import Any

#: The statistic sets a draft reads unless it is told otherwise, beside the learned part: the generic set, whole. With
#: the learned part, the hybrid.
HYBRID = (("generic", None),)
#: Said, under the model, of a draft whose model the registry does not hold: no configuration can be made of it.
UNKNOWN_MODEL_TEXT = "PRISM holds no model named {}, so no configuration can be made of it."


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
        registry does not hold is refused under the model, before anything is read.

        A model whose prior its twin's stability screen screens (``set_models.twin_of``) is configured over a bounds
        file of its twin's folder alone (``set_models.bounds_model``): that screen hands its model the box's columns by
        their place in the twin's own order, which the twin's files keep and the model's own files do not, so a file of
        any other folder is refused under the bounds, saying why."""
        from pathlib import Path
        from core import cli, config, registry
        from core.refusals import Refusal
        from core.SBI import set_models
        from .chain import model_label
        spec = registry.get(self.model)
        if spec is None:
            raise Refusal(UNKNOWN_MODEL_TEXT.format(self.model), field="model")
        twin = set_models.twin_of(self.model)
        if twin is not None and bounds_path is not None:
            if config.bounds_folder(twin).resolve() not in Path(bounds_path).resolve().parents:
                raise Refusal(
                    f"{model_label(self.model)} is configured on one of the {model_label(twin)} model's bounds files: "
                    f"that model's stability screen, which screens this model's prior, takes the parameters by their "
                    f"place in its own order, which its files keep and this model's own do not. {bounds_path} is not "
                    f"one of them.", field="bounds")
        return cli.make_sim_config(
            self.model, list(spec.labels), registry.state_dep_drift(self.model), bounds_path, bounds_dicts=bounds_dicts,
            units_override=self.units_override, chi_mode=False, reparam_rotate=False, hw=hw)

    def read_experiment(self):
        """The experiment the draft trains for, read from its file at the top of the model's folder of experiments: an
        ``ExperimentRefusal``, under the experiment, for a file that cannot be read or holds a problem."""
        from core import config, experiments
        return experiments.read_experiment(config.experiments_folder(self.model) / f"{self.experiment}.json")


@dataclass
class SbiSession:
    draft: Any = None               # ConfigDraft from step 1, Model and options (model + units + knobs)
    cfg: Any = None                 # SimConfig (built at the Prior stage, once bounds are chosen)
    inf_prior: Any = None           # artifacts.LoadedPrior -- .prior (ProductPrior), .force_prior, .id, .manifest
    posterior: Any = None           # artifacts.LoadedPosterior -- .posterior (TransformedPosterior, carrying
                                    # .T, .truncation, .x_obs_digest), .latent, .id, .manifest, .diagnostics
    observation: Any = None         # artifacts.LoadedObservation -- the Inference step's last product; the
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
