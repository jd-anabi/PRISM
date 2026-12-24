"""The inference steps' "?"-badge help copy, keyed by field. Shared: a key may serve several
steps, so there is one table rather than one per step. Also listed in Help, through the
inference_tabs module path, each entry under the name its setting has on its page (``NAMES``)."""

# Help text shown by the "?" badge next to each option. Drafted from the code/science; user reviews.
HELP = {
    "model": "Which model to train a posterior for. Listed are the models you typed, each with its prior screened on its "
             "own simulator. A training needs one with at least one experiment that can be used.",
    "experiment": "The experiment the posterior is trained for, typed under Your own models or here, and kept in "
                  "the model's folder of experiments (Resources/Models/<model>/experiments). Its family is the "
                  "range of the sets of recordings a training draws — how many, how long, spontaneous or driven, "
                  "at which tones — and its frame interval the time between two frames. A posterior reads only "
                  "sets of recordings its family holds.",
    "sets": "What each recording is read by. The generic numbers are computed the same way for any model, "
            "whole or by group; the numbers between variables say how each pair of variables moves together, "
            "for an experiment that records several; the learned part reads each recording's trace and "
            "spectrogram; the hand-made features are 30 summary statistics of a recording's trace, in groups A "
            "to F, and their 8 validity flags. The hybrid, the generic numbers and the learned part, with the "
            "numbers between variables for an experiment of several, is the default and opens at every launch. "
            "At least one must be read.",
    "bounds": "Parameter-bounds file (Resources/Models/<model>/bounds) defining the inference box: which "
              "parameters are inferred and the prior range of each.",
    "cell": "A cell file (Resources/Models/<model>/cells) whose parameter values are the ground truth — the "
            "simulator uses them to generate a synthetic observation.",
    "n_samples": "How many draws are taken from the posterior for the estimates, the corner plot and the check of "
                 "what it predicts. More draws make the percentiles steadier and the run longer.",
    "prior": "A prior saved in Records, to load in place of building a new one. It holds the parameters "
             "that keep the model stable, over the ranges of the bounds file it was built on.",
    "tsnpe_obs": "The observation to narrow around. An inference in step 5 makes one -- an amortized "
                 "posterior has none when it is SAVED, which is why there is a list here rather than an "
                 "automatic choice. A posterior already narrowed takes only the observation it was "
                 "narrowed around.",
    "tsnpe_hpd": "How much of the posterior's credible mass the truncated region must contain. "
                 "0.999 by default and deliberately generous: truncation permanently deletes prior "
                 "support, and no later round can recover it. A region that is too WIDE only costs "
                 "simulations.",
    "tsnpe_dirs": "How many directions to narrow: the principal axes of the posterior's draws at the "
                  "observation, best-constrained first (in its standardized parameters); the rest keep "
                  "full prior width. Narrowing every axis would cut the least-constrained directions, "
                  "which sit at or near the prior, on noise rather than on information. At most the "
                  "model's parameters.",
    "sweep_iters": "GLOBAL sweep rounds. Total candidates screened for stability = rounds x "
                   "candidates-per-round, so this is the coverage of the broad Sobol census that "
                   "SEEDS the local flood-fill. The sweep is ITERATION-bounded, which is why the "
                   "next field is not a speed dial.",
    "sweep_batch": "Candidates per global round; 0 = follow the hardware batch. NOT a speed knob — "
                   "the sweep is iteration-bounded, so shrinking this makes the prior WORSE without "
                   "making it faster.",
    "sweep_max_sets": "Accepted parameter sets that STOP the local flood-fill. This is the point "
                      "cloud HDBSCAN clusters and the GMM is fitted to, so it buys COVERAGE of the "
                      "stable manifold rather than statistical precision — a 10-D GMM with a few "
                      "components needs nothing like 175,000 points.",
    "sweep_step": "Random-walk stride for the flood-fill, in PHYSICAL parameter units. Too small and "
                  "the walk never leaves its seed points; too large and it steps ACROSS the stable "
                  "manifold instead of tracing it.",
    "sweep_units": "ND time units the stability screen integrates each candidate over. This defines "
                   "what 'stable' MEANS, so it changes the prior's support and not just how long the "
                   "sweep takes — a longer screen rejects slow instabilities a short one accepts.",
    "cluster_size": "HDBSCAN's floor on what counts as an ISLAND of stable parameters. Its label "
                    "count is the number of components the GMM is fitted with, so this sets how "
                    "many MODES the prior has — a different component count is a different prior, "
                    "not a faster one.",
    "cluster_samples": "How conservative HDBSCAN's density estimate is. Higher declares more "
                       "points NOISE and so changes how many clusters it finds. The cluster labels "
                       "set only the GMM's component count: the GMM is then fitted to EVERY "
                       "accepted point, noise included, so this changes how many modes the prior "
                       "has, never which points it is fitted to.",
    "bounds_source": "Pick a bounds file, or edit the numbers directly. Direct entry starts FROM the "
                     "selected file, because the parameter names and their order are fixed by the model "
                     "(simulators bind parameter columns by position) — only the numbers are yours to "
                     "change. Switching to “Edit values” reloads from whichever file is selected.",
    "units": "The units the numbers in your bounds and cell files are written in. This DECLARES what "
             "those numbers mean — it never converts them, so changing it re-interprets your files "
             "rather than rescaling them. Plot axes and unit labels follow this choice. Frequency is "
             "special: the pipeline consumes a drive frequency as inverse cell TIME, so for an `ms` cell "
             "the frequency unit must be kHz — a mismatch is said when a prior is built or loaded.",
    "units_mode": "Take the units from the model's units file (units.json or units.txt in "
                  "Resources/Models/<model>), or type them directly as space-separated tokens.",
    "units_text": "Space-separated unit tokens, one per physical dimension — e.g. “nm ms pN kHz”. Any "
                  "unit pint understands works; they are matched to quantities by DIMENSION, not order.",
}

#: The name each entry has in Help: the control whose label it is called by there, by its field key
#: (``core.gui.fields.label``), or the words themselves where several entries are of one control.
NAMES = {"tsnpe_obs": ("observation",), "tsnpe_hpd": ("hpd_level",), "tsnpe_dirs": ("n_directions",),
         "sweep_iters": ("num_iterations",), "sweep_max_sets": ("max_sets",), "sweep_step": ("walk_step",),
         "sweep_units": ("stability_units",), "cluster_size": ("min_cluster_size",), "cluster_samples": ("min_samples",),
         "bounds_source": "Bounds file, chosen or typed", "units_mode": "Units, from the file or typed",
         "units_text": "Units, as they are typed"}
