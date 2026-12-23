import io
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import torch

from core.Helpers import input_files
from core.refusals import Refusal


def _discard(tmp: Path) -> None:
    """Remove a temp file a failed write left; a failure to remove it is not worth the caller's error."""
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _replace_retrying(src: Path, dst: Path, retries: int, backoff_s: float) -> None:
    """``os.replace(src, dst)``, tried again on PermissionError (see ``retries`` in :func:`_atomic_write`)."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(backoff_s * (attempt + 1))


def _atomic_write(path, writer: Callable[..., None], *, retries: int = 3,
                  backoff_s: float = 0.1, previous: Path | None = None) -> Path:
    """Run ``writer(fh)`` against a sibling temp file, then ``os.replace`` it over ``path``.

    The one mechanism every ``atomic_*`` helper below shares. Writes a sibling ``<name>.tmp``, fsyncs
    it, then ``os.replace``s it over the destination -- which is atomic on POSIX and on Windows
    (MoveFileEx with REPLACE_EXISTING). A reader therefore sees either the whole old file or the whole
    new one, never a truncated mixture. The temp file is a SIBLING, not a file in the system temp dir,
    because os.replace is only atomic within one volume.

    fsync before the rename, not after, is the load-bearing order: the rename can be durable while the
    bytes it points at are still in the page cache, which is exactly how a power cut produces a file
    that exists, has the right size, and is full of zeros.

    :param writer: called with the open binary temp handle. Anything it raises propagates untouched,
                   after the partial temp file has been removed.
    :param retries: os.replace attempts on PermissionError. Windows-specific: a virus scanner or an
                    Explorer preview holding the destination open makes the rename fail transiently,
                    and a multi-day run must not die on that. At least 1: with none the copy would be
                    written and never renamed, nothing replaced and nothing said, so fewer is refused
                    with a ValueError before the writer runs or any file or folder is made.
    :param previous: where the file being replaced is kept, one generation back. Once the temp file is
                    fsynced, an existing ``path`` is renamed to ``previous`` (replacing what was there),
                    then the temp file to ``path``. At every instant one whole generation is on disk:
                    before the first rename both files are as they were, between the two ``path`` is
                    absent and ``previous`` holds the last good one, after them ``path`` is the new one
                    and ``previous`` the one before it. A rename rather than a copy, because a copy
                    rewrites the whole file on every save. Both renames are tried again on
                    PermissionError like the single one.

    A failed rename removes the temp file and re-raises; a failure at the first of the two leaves
    ``path`` and ``previous`` as they were.
    """
    if retries < 1:
        raise ValueError(f"retries is the number of tries at the rename and must be at least 1; got {retries!r}")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(tmp, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        # Clean up the partial temp file. It is harmless (nothing ever reads a .tmp) but a checkpoint
        # writes every N batches, so a recurring failure would otherwise leave one per attempt beside
        # the file it failed to replace -- noise exactly where someone is trying to diagnose a
        # failing run. The original exception is re-raised untouched.
        _discard(tmp)
        raise
    try:
        if previous is not None and path.exists():
            _replace_retrying(path, Path(previous), retries, backoff_s)
        _replace_retrying(tmp, path, retries, backoff_s)
    except BaseException:
        _discard(tmp)                                    # the same reason as a failed write's
        raise
    return path


def atomic_torch_save(obj, path, *, previous: Path | None = None, retries: int = 3,
                      backoff_s: float = 0.1) -> Path:
    """``torch.save`` that a crash cannot leave half-written. Mechanism: :func:`_atomic_write`.

    Added for the simulation cache of the design before sets of recordings, which rewrote its state file
    every N batches and so turned "non-atomic torch.save against a cancel" from a catalogued low-priority
    risk into a real one. It now also carries the END-OF-RUN artifacts -- ``save_mix_dist`` (the ND prior)
    and every artifact writer's payload (a posterior's ``posterior.pt``, through
    ``ArtifactWriter.payload``). The window there is one write rather than one every 50 batches, but
    what it protects is the product of a multi-day run, and a torn ``.pt`` is not detectably torn: it
    is an unpickling error hours later.

    ``previous`` keeps the file it replaces one generation back (see :func:`_atomic_write`): the saved
    state of a training's fit, rewritten after every pass.
    """
    return _atomic_write(path, lambda fh: torch.save(obj, fh), retries=retries, backoff_s=backoff_s,
                         previous=previous)


def atomic_write_text(path, text: str, *, retries: int = 3, backoff_s: float = 0.1) -> Path:
    """``text`` written to ``path`` as UTF-8, its line ends as given, so that a crash cannot leave it half-written.
    Mechanism: :func:`_atomic_write`. For a record's copy to read, ``results.json`` among them: the store hashes every
    payload into the manifest, and a truncated copy would be hashed as it is."""
    data = text.encode("utf-8")
    return _atomic_write(path, lambda fh: fh.write(data), retries=retries, backoff_s=backoff_s)

# --- Regex Definitions ---
# Float Value (Scientific Notation)
FLOAT_REGEX = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
# Flexible Assignment: name [opt_units] = val
ASSIGNMENT_PATTERN = re.compile(fr'^\s*(?P<name>\w+)\s*(?:\(\s*(?P<units>[^)]+)\s*\))?\s*=\s*(?P<val>{FLOAT_REGEX})\s*$')
# Flexible Bounds: name [opt_units] = val [opt_in] (bounds)
BOUNDS_PATTERN = re.compile(fr'^\s*(?P<name>\w+)\s*(?:\(\s*(?P<units>[^)]+)\s*\))?\s*=\s*(?P<val>{FLOAT_REGEX})\s+(?:in\s+)?[\[\(](?P<tup>.*?)[\]\)]\s*$')
# Bounds-only (no value): name [opt_units] [opt_in] (bounds) -- for the decoupled BOUNDS file.
BOUNDS_ONLY_PATTERN = re.compile(fr'^\s*(?P<name>\w+)\s*(?:\(\s*(?P<units>[^)]+)\s*\))?\s*(?:in\s+)?[\[\(](?P<tup>.*?)[\]\)]\s*$')


# A name with its two limits, however a person writes them: with brackets or bare, beside a value or alone; a name with
# "in" and brackets, whatever a slip of the hand left in them; and a name with a bracket that holds two words with a digit
# in each, one at least of which starts as a number does: a letter typed for a digit, "31O" for "310", say, or the last
# bracket left out. It is what a line that nothing would read is looked at for, wider than what the reader takes; a comment
# in plain words with a bracket in it is no such line.
_TWO = fr'{FLOAT_REGEX}\s*[,;\s]\s*{FLOAT_REGEX}'
_NUMBER_LIKE, _WITH_A_DIGIT = r'[+-]?\.?\d[\w.+-]*', r'[\w.+-]*\d[\w.+-]*'
_NEARLY_TWO = (fr'(?:{_NUMBER_LIKE}\s*[,;\s]\s*{_WITH_A_DIGIT}|{_WITH_A_DIGIT}\s*[,;\s]\s*{_NUMBER_LIKE})')
LIMITS_PATTERN = re.compile(fr'^\s*(?P<name>\w+)\s*(?:\([^)]*\)\s*)?(?:=\s*{FLOAT_REGEX}\s+)?'
                            fr'(?:(?:in\s+)?(?:[\[\(]\s*{_NEARLY_TWO}\s*[\]\)]?|{_TWO})|\bin\s*[\[\(].*[\]\)])\s*$')


# --- The bounds, units and values parsers ---
# Each takes a file in either format, told by its ending: JSON is read by input_files, any other file as text, here. A
# file whose name stands in both formats is refused by each of them, naming both. Each takes, as ``data``, the bytes the
# file held when it was read, for a caller that keeps them: they are then what is parsed, and the file is not read again.
def read_bytes(file_name) -> bytes:
    """The whole of a file, read once; a FileNotFoundError that names one that is not there."""
    try:
        return Path(file_name).read_bytes()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_name}") from None


def as_text(data: bytes) -> str:
    """The text of a file's bytes, its line ends read as one kind, as a file opened as text gives it. The byte-order mark
    Notepad can write at a file's start is dropped (``utf-8-sig``), as a plan's reader drops it: kept, it was read as part
    of the first line, whose heading was then not seen as one, and the lines under it were read under no section and
    dropped."""
    return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig").read()


def _read_lines(file_name: str, data: "bytes | None" = None) -> list[str]:
    """The file's lines, the blank ones at its two ends left out."""
    return as_text(read_bytes(file_name) if data is None else data).strip().split('\n')


def _section_of(header_line: str) -> str | None:
    """Map a '# ...' header line to a section key, or None."""
    if "Initial Conditions" in header_line:
        return "INIT"
    if "Units" in header_line:
        return "UNITS"
    if "Parameters" in header_line and "Forcing" not in header_line:
        return "RESCALE" if header_line.startswith("# Dimensional") else "PARAM"
    if "Forcing Parameters" in header_line:
        return "FORCING"
    return None


def _numbered_lines(file_name: str, data: "bytes | None" = None) -> list[tuple[int, str]]:
    """Every line of the file with its number, counted from 1 as an editor counts them: the lines
    ``_read_lines`` gives, and the blank ones before the first that it leaves out."""
    return list(enumerate(as_text(read_bytes(file_name) if data is None else data).split('\n'), start=1))


def _bounds_lines(file_name: str, data: "bytes | None" = None):
    """Each line of a text bounds file under one of its three parameter sections, a ``#`` line and a blank one read
    past: its section, its number, its words, and how it reads as a parameter with brackets, None for a line of another
    shape. A ``#`` line that names no section, a person's own comment say, ends the one above it: a name with its two limits
    under one is refused, however they are written (``LIMITS_PATTERN``), since a scale or a drive would be left out of the
    box without a word. The starts' section, which a bounds file of the older kind may have, is read past, but for a name
    that is no start's, which a comment that speaks of them hides."""
    section, header, above = None, "", 0
    for number, line in _numbered_lines(file_name, data):
        line = line.strip()
        if line.startswith("#"):
            section, header, above = _section_of(line), line, number
        elif line and section in ("PARAM", "RESCALE", "FORCING"):
            yield section, number, line, BOUNDS_ONLY_PATTERN.search(line)
        elif (hidden := LIMITS_PATTERN.search(line)) and not (section == "INIT" and hidden["name"].endswith("_init")):
            where = f"The bounds file {Path(file_name).name!r} cannot be read at line {number}: {line!r} stands under"
            raise Refusal(f"{where} line {above}, {header!r}, which names no part of a bounds file, so nothing would read "
                          f"it. A line that starts with # ends the part above it: take line {above} out, or put it above "
                          f"the name of a part." if header else
                          f"{where} the name of no part, so nothing would read it: put '# Parameters' or "
                          f"'# Dimensional Parameters' above it.", field="bounds")


def has_line_of_another_shape(file_name: str) -> bool:
    """Whether a line under a text bounds file's parameter sections is not a name with brackets, ``T 280 310`` say: what
    is wrong is then the line itself, which the reader's refusal names, and not the limits it gives."""
    return any(match is None for _section, _number, _line, match in _bounds_lines(file_name))


def parse_bounds_file(file_name: str, *, strict: bool = True, data: "bytes | None" = None) -> tuple:
    """
    Parse a BOUNDS-only file: parameter bounds for the ND / Dimensional / Forcing sections, no values,
    no initial conditions. Lines look like ``name (units) in (lo, hi)`` (units and ``in`` optional).

    ``strict`` (the default) refuses, naming it by its number and its words, a line of one of the three
    parameter sections that is not a parameter with its two limits: a line of another shape, or one whose
    brackets hold other than two numbers. Such a line was skipped, or taken as a parameter with no limits,
    without a word, so a typo could drop a parameter or leave one with no box. ``strict=False`` reads the
    file as it stands, for a page that shows a broken file so that it can be mended: such a line keeps its
    name, its first word, with what its brackets hold, or with no limits, ``(None, ())``, where it has none,
    so that nothing is built without that name. It is refused all the same where its first word is no name,
    and where another line of the file gives that name its limits, since one of the two would be lost
    without a word. A blank line is read past, and so is a line outside the three sections, but for a name with
    its two limits, which is refused whatever ``strict`` is: a ``#`` line that names no section has hidden it.
    In a JSON file, whose own rules are in ``input_files``, a name at fault is refused, or kept with no limits.

    :return: (parameters, rescale_params, forcing_params, collected_units) where each param dict maps
             {name: (None, (lo, hi))} -- the value slot is None until a cell file fills it.

    NOTE on ``collected_units``: inline ``(units)`` annotations are parsed but BOTH callers
    (``cli.make_sim_config`` and the Prior step's reading of a bounds file) discard the
    result, and no bounds file PRISM writes carries them -- units are declared centrally (the per-model units
    file, or the units row of step 1, Model and options) precisely so one declaration governs every file. It is
    returned for backward compatibility; do not start relying on per-line units here, or a bounds file
    could silently disagree with the config's declared units. A JSON file has no place for them: ().
    """
    input_files.refuse_two_formats(file_name, "bounds")
    if input_files.is_json(file_name):
        return input_files.read_json_bounds(file_name, strict=strict, data=data)
    parameters, rescale_params, forcing_params = OrderedDict(), OrderedDict(), OrderedDict()
    collected_units = set()
    targets = {"PARAM": parameters, "RESCALE": rescale_params, "FORCING": forcing_params}
    limited, at_fault = set(), {}                # the names given two limits, and the refusal of each name that was not
    for section, number, line, match in _bounds_lines(file_name, data):
        name = match.group('name') if match else line.split()[0]
        bounds = tuple(float(x) for x in re.findall(FLOAT_REGEX, match.group('tup'))) if match else ()
        if len(bounds) != 2:
            refusal = Refusal(f"The bounds file {Path(file_name).name!r} cannot be read at line {number}: {line!r} "
                              f"is not a parameter with its two limits, written as 'name in (lower, upper)'.",
                              field="bounds")
            if strict or name in limited or not re.fullmatch(r'\w+', name):
                raise refusal
            at_fault.setdefault(name, refusal)
        elif name in at_fault:
            raise at_fault[name]
        else:
            limited.add(name)
        targets[section][name] = (None, bounds)
        if match and match.group('units'):
            for u in match.group('units').split():
                collected_units.add(u.split('^')[0])
    return parameters, rescale_params, forcing_params, tuple(collected_units)


def parse_units_file(file_name: str, *, data: "bytes | None" = None) -> tuple:
    """
    Parse a UNITS-only file: a ``# Units`` section of whitespace-separated unit tokens (one per physical
    dimension, e.g. ``nm ms pN Hz rad``). Returns the units as a tuple in the file's order, each unit once,
    at its first place, so that a configuration and the records made from it list them as they are
    written, the same in every process. A JSON file gives the same tuple.
    """
    input_files.refuse_two_formats(file_name, "units")
    if input_files.is_json(file_name):
        return input_files.read_json_units(file_name, data=data)
    collected_units = {}
    current_section = None
    for line in _read_lines(file_name, data):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            current_section = "UNITS" if "Units" in line else None
            continue
        if current_section == "UNITS":
            for u in line.split():
                collected_units.setdefault(u.split('^')[0], None)
    return tuple(collected_units)


def parse_values_file(file_name: str, *, data: "bytes | None" = None) -> tuple:
    """
    Parse a CELL / VALUES file: initial conditions + VALUES for the ND / Dimensional / Forcing params
    (the ground-truth point). A trailing ``in (lo, hi)`` on a line is ignored -- only the value is taken,
    so existing full cell files (value + bounds) work unchanged as a ground-truth source. A JSON file gives
    the same tuple.

    :return: (init_conditions, parameters, rescale_params, forcing_params) where each param dict maps
             {name: val} (plain floats).
    """
    input_files.refuse_two_formats(file_name, "cell")
    if input_files.is_json(file_name):
        return input_files.read_json_values(file_name, data=data)
    init_conditions, parameters, rescale_params, forcing_params = (
        OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict())
    targets = {"PARAM": parameters, "RESCALE": rescale_params, "FORCING": forcing_params}
    current_section = None
    for line in _read_lines(file_name, data):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            current_section = _section_of(line)
            continue
        if current_section == "INIT":
            match = ASSIGNMENT_PATTERN.search(line)
            if match:
                init_conditions[match.group('name')] = float(match.group('val'))
        elif current_section in targets:
            # accept both `name = val` and `name = val in (lo,hi)` -- take the value either way
            match = BOUNDS_PATTERN.search(line) or ASSIGNMENT_PATTERN.search(line)
            if match:
                targets[current_section][match.group('name')] = float(match.group('val'))
    return init_conditions, parameters, rescale_params, forcing_params


def list_dir(files_dir: str, keep: Callable[[str], bool] | None = None) -> list[str]:
    """Every file under ``files_dir`` and its subdirectories, as paths RELATIVE to ``files_dir``, in
    ``os.walk`` order. Returns the listing and prints nothing.

    It used to print a numbered tree as well, and the GUI's ArtifactPicker silenced that tree with
    ``contextlib.redirect_stdout`` -- which reassigns the PROCESS-WIDE ``sys.stdout``, the very stream
    ``gui.streams.redirect_streams`` installs for a running worker. The
    ``return_list`` flag went with the print it was paired with: the listing is the only output.

    Relative paths, so subfoldered layouts (``bounds/<sub>/<cell>.txt``) resolve and same-named files
    across subfolders do not collide; for a flat directory that is the basename, so callers doing
    ``PATH / result[i]`` are unaffected.

    :param files_dir: the directory to walk.
    :param keep: optional predicate on each relative path; only paths for which ``keep(rel)`` is True
        are returned (e.g. a picker that hides auxiliary files).
        None keeps every file.
    """
    found = []
    for root, dirs, files in os.walk(files_dir):
        for file in files:
            rel = os.path.relpath(os.path.join(root, file), files_dir)
            if keep is not None and not keep(rel):
                continue
            found.append(rel)
    return found

def save_mix_dist(dist, filename: str, *, model: str = None, param_keys: list = None):
    """
    Serializes a (possibly transformed) ND prior.

    If dist is TransformedDistribution wrapping a MixtureSameFamily (post-reparam fix),
    saves the base GMM's means/covariances/weights plus the (lows, highs) that define
    the bijection. If dist is a bare MixtureSameFamily (legacy), saves GMM only.
    load_mix_dist discriminates on the presence of 'lows'/'highs' keys.

    ``model`` and ``param_keys`` make the file SELF-DESCRIBING. The GMM is fit in the box's own
    coordinate, so a prior is only meaningful against the exact (model, parameter set + ORDER, box)
    it was built for -- but nothing on the load path used to check any of that, and the file gives no
    hint either: means are latent, and lows/highs alone cannot say which parameter each column is.
    A prior built for one cell's box therefore loaded silently against another's, and the resulting
    posterior was describable only by comparing GMM component counts after the fact. Both are
    optional so legacy files still load; ``build_prior`` treats absence as "unverifiable, warn".
    """
    from torch.distributions.transforms import AffineTransform, ComposeTransform
    from core.SBI.reparam import UnitToBoxTransform
    if isinstance(dist, torch.distributions.TransformedDistribution):
        base = dist.base_dist

        # dist.transforms is a list; entries may be atomic Transforms or ComposeTransforms.
        # Walk one level deep to find the box bijection (UnitToBoxTransform; AffineTransform legacy).
        box = None
        for t in dist.transforms:
            for inner in (t.parts if isinstance(t, ComposeTransform) else [t]):
                if isinstance(inner, (UnitToBoxTransform, AffineTransform)):
                    box = inner
                    break
            if box is not None:
                break

        if box is None:
            raise ValueError("TransformedDistribution has no box transform; can't extract bounds.")

        if isinstance(box, UnitToBoxTransform):
            lows, highs, log_mask = box.lows, box.highs, box.log_mask
        else:  # legacy AffineTransform box (all-linear)
            lows, highs = box.loc, box.loc + box.scale
            log_mask = torch.zeros_like(box.loc, dtype=torch.bool)

        data_to_save = {
            'means':       base.component_distribution.loc,
            'covariances': base.component_distribution.covariance_matrix,
            'weights':     base.mixture_distribution.probs,
            'lows':        lows,
            'highs':       highs,
            'log_mask':    log_mask,   # per-param linear/log flags; absent in pre-log saved priors
        }
    else:
        # Legacy path: raw MixtureSameFamily
        data_to_save = {
            'means':       dist.component_distribution.loc,
            'covariances': dist.component_distribution.covariance_matrix,
            'weights':     dist.mixture_distribution.probs,
        }
    if model is not None:
        data_to_save['model'] = str(model)
    if param_keys is not None:
        data_to_save['param_keys'] = [str(k) for k in param_keys]
    # Atomic, because this is the file build_posterior's checkpoint identity fingerprints and that
    # SBC later draws theta* from: a prior half-replaced by a crashed re-save is not a broken run, it
    # is a run that resumes against a distribution nobody can name.
    atomic_torch_save(data_to_save, filename)

def read_prior_metadata(filename: str) -> dict:
    """The identity of a saved ND prior: ``model``, ``param_keys``, ``lows``, ``highs``, ``log_mask``.

    Separate from :func:`load_mix_dist` on purpose -- the caller that VALIDATES a prior against a
    config wants the metadata before paying to reconstruct the distribution, and load_mix_dist's
    return type (a Distribution) has several callers that must not change. Keys are absent for
    files written before they were recorded; the caller decides whether that is fatal.
    """
    data = torch.load(filename, map_location='cpu')
    return {k: data[k] for k in ('model', 'param_keys', 'lows', 'highs', 'log_mask') if k in data}


def load_mix_dist(filename: str, device: torch.device = torch.device('cpu')):
    """
    Loads a serialized ND prior. Returns a TransformedDistribution if bounds were saved
    (post-reparam), otherwise a raw MixtureSameFamily (legacy).
    """
    data = torch.load(filename, map_location=device)
    means   = data['means']
    covs    = data['covariances']
    weights = data['weights']
    comp_dist = torch.distributions.MultivariateNormal(means, covariance_matrix=covs)
    mix_dist  = torch.distributions.Categorical(probs=weights)
    # EXACT inverse of save_mix_dist, bit for bit. Categorical.__init__ stores probs / probs.sum(),
    # and the float32 sum of an already-normalised vector is 1 +/- 1 ulp -- so whether that division
    # returns the stored bits depends on the values AND on the device's reduction order (2026-09-11,
    # the GPU gate: one prior reloaded bit-exactly on CUDA and not on the CPU, another on neither, and
    # build_prior's own read-back refused it as "inconsistent"). Every fingerprint that identifies a
    # prior (the manifest, the simulation identity, the region's parent) hashes these bytes, so a
    # reload must return exactly what was written. ``_param`` is what Categorical.expand copies and
    # sample() reads through .probs (torch 2.9, categorical.py:76-92); ``logits`` is lazy and derives
    # from .probs, so it follows. tests/test_artifact_store.py pins the round trip.
    mix_dist.probs = weights
    mix_dist._param = weights
    latent_prior = torch.distributions.MixtureSameFamily(mix_dist, comp_dist)

    if 'lows' in data and 'highs' in data:
        from core.SBI.reparam import build_box_bijection
        log_mask = data.get('log_mask', None)          # absent in pre-log saved priors => linear box
        if log_mask is not None:
            log_mask = log_mask.to(device)
        T_nd = build_box_bijection(data['lows'].to(device), data['highs'].to(device), log_mask)
        return torch.distributions.TransformedDistribution(latent_prior, T_nd)
    else:
        return latent_prior  # legacy
