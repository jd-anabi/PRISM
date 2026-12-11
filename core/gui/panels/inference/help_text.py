"""The inference steps' "?"-badge help copy, keyed by field. Shared: several keys serve two or
three steps (tobs, num_runs, run_size), so there is one table rather than one per step. Also
listed in Help, through the inference_tabs module path."""


# Help text shown by the "?" badge next to each option. Drafted from the code/science; user reviews.
HELP = {
    "model": "Which model to train a posterior for. Listed are the models of your own a training on sets of "
             "recordings trains: each drives the model at its entry points, shares its parameters with a built-in "
             "model whose stability screen makes its prior, and has at least one experiment file in its folder. The "
             "built-in models, Nadrowski, Hopf and BP, are trained by today's design, from the command line.",
    "experiment": "The experiment the posterior is trained for: a file at the top of the model's folder of "
                  "experiments (Resources/Models/<model>/experiments). Its family is the range of designs a "
                  "training draws its recordings from — how many, how long, spontaneous or driven, at which "
                  "tones — and its frame interval the time between two frames. A posterior reads only "
                  "recordings of a design its family holds.",
    "sets": "What each recording is read by. The generic numbers are computed the same way for any model, "
            "whole or by group; the learned part reads each recording's trace and spectrogram; today's "
            "hand-made features are the numbers today's design reads. The hybrid, the generic numbers and "
            "the learned part, is the default and opens at every launch. At least one must be read.",
    "bounds": "Parameter-bounds file (Resources/Models/<model>/bounds) defining the inference box: which "
              "parameters are inferred and the prior range of each.",
    "cell": "A cell file (Resources/Models/<model>/cells) whose parameter values are the ground truth — the "
            "simulator uses them to generate a synthetic observation.",
    "n_samples": "How many draws are taken from the posterior for the estimates, the corner plot and the check of "
                 "what it predicts. More draws make the percentiles steadier and the run longer.",
    "prior": "Load a saved prior from the store, or choose “(from scratch)” to construct a new "
             "stability-screened parameter prior.",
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
                   "making it faster (measured 527 s at 2048 against >70 min and unfinished at 32).",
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
                    "count is handed straight to the GMM's n_components, so this sets how many "
                    "MODES the prior has — a different component count is a different prior, not "
                    "a faster one.",
    "cluster_samples": "How conservative HDBSCAN's density estimate is. Higher declares more "
                       "points NOISE and so changes how many clusters it finds. The cluster labels "
                       "set only the GMM's component count: the GMM is then fitted to EVERY "
                       "accepted point, noise included, so this changes how many modes the prior "
                       "has, never which points it is fitted to.",
    "chi_f0": "Non-dimensional drive amplitude for every χ probe, FIXED BY MEASUREMENT (config.CHI_F0: "
              "the largest amplitude that is still reproducible everywhere in the band while the "
              "bundle runs free -- the measurement record is the comment beside it in config.py). "
              "It is baked into every trained posterior's encoder, so a different value means "
              "editing config.py deliberately, for every future run, and retraining.",
    "chi_range": "The K probe frequencies are placed log-spaced across this band, as MULTIPLES of each "
                 "observation's own measured spontaneous peak Ω₀ — so the probes track the resonance "
                 "wherever t_scale puts it, instead of sitting at fixed absolute frequencies. The band "
                 "is FIXED BY MEASUREMENT (config.CHI_FREQ_BOUNDS): it fixes the encoder's frequency "
                 "normalisation, so a different band means editing config.py deliberately, for every "
                 "future run, and retraining.",
    "bounds_source": "Pick a bounds file, or edit the numbers directly. Direct entry starts FROM the "
                     "selected file, because the parameter names and their order are fixed by the model "
                     "(simulators bind parameter columns by position) — only the numbers are yours to "
                     "change. Switching to “Edit values” reloads from whichever file is selected.",
    "units": "The units the numbers in your bounds and cell files are written in. This DECLARES what "
             "those numbers mean — it never converts them, so changing it re-interprets your files "
             "rather than rescaling them. Plot axes and unit labels follow this choice. Frequency is "
             "special: the pipeline consumes a drive frequency as inverse cell TIME, so for an `ms` cell "
             "the frequency unit must be kHz — a mismatch is reported when the config is built.",
    "units_mode": "Take the units from the model's units file (Resources/Models/<model>/units.txt), or "
                  "type them directly as space-separated tokens.",
    "units_text": "Space-separated unit tokens, one per physical dimension — e.g. “nm ms pN kHz”. Any "
                  "unit pint understands works; they are matched to quantities by DIMENSION, not order.",
}

