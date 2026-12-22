"""Manifest schema for the artifact store.

One JSON file per artifact: a common header (who wrote it, from what, with which knobs, from which
parents) and a kind-specific body. Small tensors are float64 lists -- Python's repr is
shortest-round-trip, so float64 survives exactly; anything large stays binary beside the manifest
with its sha256 in ``payloads``. The manifest is written LAST and atomically by the writer, so a
directory without one is incomplete by definition.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass

from core.refusals import Refusal

SCHEMA = 1
KINDS = ("prior", "posterior", "observation", "calibration", "inference", "diagnostic", "fit")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
# A UTC second, with -2/-3 on a same-second collision.
ID_RE = re.compile(r"^\d{8}T\d{6}(-\d+)?$")
UNNAMED_DIR = "_unnamed"

HEADER_KEYS = ("schema", "kind", "id", "name", "created", "note", "prism", "env", "inputs", "config",
               "parents", "fingerprints", "payloads", "figures", "body")
BODY_KEYS = {
    "prior": ("gmm", "sweep", "stability"),
    "posterior": ("mode", "conditioning", "transform", "amortized", "truncation", "training"),
    "observation": ("mode", "conditioning", "x_obs_digest", "T_obs_cell", "n_obs", "forcing_vals",
                    "chi_obs_freqs", "source"),
    "calibration": ("results",),
    "inference": ("results",),
    # A measurement ABOUT other artifacts (SBC repeats, identifiability, channel ablation), or about a
    # cell (``identifiability jacobian``, and the probe checks' ``band`` and ``drive``, which name no
    # parent) or a prior (the probe checks' ``mask``, whose parent is that prior).
    # ``diagnostic`` names the function that wrote it, ``variant`` its mode (None when it has only
    # one), ``settings`` the knobs it ran under and ``results`` a SHORT summary -- the arrays stay in
    # payloads beside the manifest. There is deliberately NO closed registry of diagnostic names
    # here: a new diagnostic is a new value, not a schema change.
    # The mode key is ``variant`` and NOT ``mode`` because ArtifactStore.list fills Summary.mode from
    # body.get("mode"), where ``mode`` means the OBSERVATION mode -- a listing that showed "laplace"
    # in that column would be reporting a conditioning geometry that does not exist.
    "diagnostic": ("diagnostic", "variant", "settings", "results"),
    # A training kept partway (its files are ``core.SBI.fit_state``'s), written with no writer
    # (``store.write_fit_manifest``), and refreshed at every saved pass.
    # ``posterior_name`` is the name the posterior is to take (a kept training is itself unnamed);
    # ``identity`` holds every part of ``fit_state.IDENTITY_PARTS``, or, for a set training's kept fit
    # (``core.SBI.set_fit_state``), every part of ``set_fit_state.IDENTITY_PARTS``, its ``design``
    # among them, which tells it from a kept fit of the earlier design; ``region`` is a narrowing round's
    # region, None for an amortized training; ``progress`` is the passes, the best
    # and the last validation loss, the passes since the best, when it was saved, the wall time and the
    # number of processes that trained it, a loss that is not finite recorded as None; ``stopped`` is
    # None or how and when it stopped and why; ``unresumable`` and ``save_error`` are None or a
    # sentence; ``complete`` is True only from the end of the fit until the record is removed.
    "fit": ("posterior_name", "identity", "region", "progress", "stopped", "unresumable", "save_error",
            "complete"),
}


class ManifestError(Refusal):
    """A manifest that does not describe a current PRISM artifact."""


@dataclass
class Manifest:
    schema: int
    kind: str
    id: str
    name: str
    created: str
    note: str
    prism: dict
    env: dict
    inputs: dict
    config: dict
    parents: dict
    fingerprints: dict
    payloads: dict
    figures: list
    body: dict

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def dir_name(self) -> str:
        """``<name>__<id>`` (``_unnamed__<id>`` when unnamed)."""
        return f"{self.name or UNNAMED_DIR}__{self.id}"


def tensor_digest(t) -> str | None:
    """16-hex sha256 over a tensor's float64 bytes, or None. THE one hashing rule -- it is what
    prior_parts.gmm_fingerprint and the digests of the design before sets of recordings all
    spelled out separately."""
    if t is None:
        return None
    import hashlib
    import torch
    b = t.detach().cpu().to(torch.float64).contiguous().numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:16]


def _check_finite(obj, where: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ManifestError(f"{where}: a non-finite number cannot be recorded (got {obj!r})")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_finite(v, f"{where}[{i}]")


def validate(d: dict) -> Manifest:
    """A dict -> Manifest, refusing anything that is not a current, complete, finite manifest."""
    if not isinstance(d, dict):
        raise ManifestError(f"manifest must be a JSON object, got {type(d).__name__}")
    # Schema FIRST: an older or foreign manifest is "not a current artifact", whatever else it lacks.
    if d.get("schema") != SCHEMA:
        raise ManifestError(f"manifest schema {d.get('schema')!r} is not the current schema {SCHEMA}; "
                            f"not a current PRISM artifact")
    unknown = set(d) - set(HEADER_KEYS)
    if unknown:
        raise ManifestError(f"unknown manifest keys {sorted(unknown)}")
    missing = [k for k in HEADER_KEYS if k not in d]
    if missing:
        raise ManifestError(f"manifest is missing {missing}")
    if d["kind"] not in KINDS:
        raise ManifestError(f"unknown artifact kind {d['kind']!r}")
    if not isinstance(d["id"], str) or not ID_RE.match(d["id"]):
        raise ManifestError(f"bad artifact id {d['id']!r}")
    if d["name"] != "" and not NAME_RE.match(str(d["name"])):
        raise ManifestError(f"bad artifact name {d['name']!r} (letters, digits, _ . - ; max 64)")
    for key in ("prism", "env", "inputs", "config", "parents", "fingerprints", "payloads", "body"):
        if not isinstance(d[key], dict):
            raise ManifestError(f"manifest field {key!r} must be an object")
    if not isinstance(d["figures"], list):
        raise ManifestError("manifest field 'figures' must be a list")
    want = set(BODY_KEYS[d["kind"]])
    if set(d["body"]) != want:
        raise ManifestError(f"{d['kind']} body keys are {sorted(d['body'])}, expected {sorted(want)}")
    if d["kind"] == "posterior" and bool(d["body"]["amortized"]) != (d["body"]["truncation"] is None):
        # The amortization flag and the region disagreeing, refused at the schema: they are two
        # views of one fact, and the load path gates on the flag while calibration and inference gate
        # on the region. A manifest where they disagree is a posterior that is truncated in one
        # reader's eyes and amortized in another's -- which is how a "0.000%" round passed every check.
        raise ManifestError(
            f"posterior body says amortized={d['body']['amortized']!r} beside "
            f"{'a truncation region' if d['body']['truncation'] is not None else 'no truncation region'}; "
            f"a truncated posterior carries its region and an amortized one carries none")
    _check_finite(d["body"], "body")
    _check_finite(d["config"], "config")
    return Manifest(**d)


def to_json_text(m: Manifest) -> str:
    return json.dumps(m.to_dict(), sort_keys=True, indent=2, allow_nan=False)


def from_json_text(text: str) -> Manifest:
    try:
        return validate(json.loads(text))
    except json.JSONDecodeError as e:
        raise ManifestError(f"manifest is not valid JSON: {e}") from None


def config_from_cfg(cfg) -> dict:
    """The SimConfig-derived identity vocabulary every manifest's ``config`` starts from. Stages
    ``.update()`` their own resolved knobs on top. It names no key of the design before sets of
    recordings (its observation mode, its rotation switch, its frequency-response settings): a record's
    mode, where its kind has one, is its body's.

    On a box that declares a temperature in place of a scale the model works out from it, the hair
    bundle's force scale, the block also carries ``tier1`` -- the relation the scale is derived by,
    Boltzmann's constant in the cell's units (absent on units that name no force, which such a scale
    need not be) and the temperature's range, the first's where there are several -- and
    ``assumed_params``, the parameters reported as assumed inputs. A reader of the record then knows
    what every simulation behind it was driven at without the bounds file. Both keys are absent on
    every other box.
    """
    from core.SBI import derived
    from core.SBI.reparam import resolved_log_params
    from core.SBI.prior_parts import log_params_for
    block = {
        "model": cfg.model,
        "param_keys": list(cfg.params_dict) + list(cfg.rescale_params),
        "nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
        "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
        "rescale_lows": [float(b[0]) for _, b in cfg.rescale_params.values()],
        "rescale_highs": [float(b[1]) for _, b in cfg.rescale_params.values()],
        "log_params": list(resolved_log_params(cfg, log_params=log_params_for(cfg))),
        "state_dep_drift": bool(cfg.state_dep_drift),
        "steady_idx": int(cfg.steady_idx), "dt_nd_min": float(cfg.dt_nd_min),
        "dt_exp": float(cfg.dt_exp), "t_min_exp": float(cfg.t_min_exp), "t_max_exp": float(cfg.t_max_exp),
        "t_scale_bounds": [float(v) for v in cfg.t_scale_bounds], "n_grid": cfg.n_grid,
        "spontaneous_only": not cfg.has_forcing,
        "units": list(cfg.units_dict) if isinstance(cfg.units_dict, (list, tuple)) else None,
        "device": cfg.hw.device.type, "dtype": str(cfg.hw.dtype),
    }
    assumed = cfg.assumed_params
    if assumed:
        _, (t_lo, t_hi) = cfg.rescale_params[assumed[0]]
        try:
            constant = {"k_b_cell": float(cfg.k_b_cell)}
        except ValueError:                  # units that name no force
            constant = {}
        block["tier1"] = {"relation": derived.relation(cfg.rescale_idx, cfg.entry_points), **constant,
                          "T_range": [float(t_lo), float(t_hi)]}
        block["assumed_params"] = list(assumed)
    return block
