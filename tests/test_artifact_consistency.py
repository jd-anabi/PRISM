"""Artifact-identity tests: the master bounds/cells triple, and the guards that stop a prior or a
posterior being used against a configuration it does not belong to.

WHAT THESE LOCK DOWN
    A posterior is only meaningful against the exact (model, parameter set + ORDER, box) it was
    trained in -- the flow learns a density over the LATENT coordinate, so the box is what turns its
    output back into physical values. None of that used to be checked. `build_prior` validated
    NOTHING on its load path, `build_posterior` checked only the log-mask, the old width-computing
    mode guard checked only the observation mode and the conditioning WIDTH, and the old sidecar
    loader rebuilt the box from whatever config happened to be loaded rather than from the posterior.
    (The load-side checks now live in ``core.artifacts.store.ArtifactStore.load_prior/load_posterior``,
    pinned in ``tests/test_artifact_store.py``.)

    The cost of that was paid once already: a chi posterior trained on one cell's bounds could be
    loaded, validated and inferred against another's, with every reported parameter silently decoded
    through the wrong box edges, and the only way to establish what had actually happened was to
    compare GMM component counts against the prior files on disk after the fact.

    Also pinned here: the master bounds/cells triple that replaced the five per-cell boxes. Its whole
    point is that ONE box serves every cell, so "the two bounds files agree" and "every cell sits
    strictly inside" are invariants, not incidental facts.

Run:  pytest tests/test_artifact_consistency.py
"""
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import pytest

from core import cli, config, orchestrator, registry
from core.config import bounds_folder, cells_folder, VALID_LABELS, VALID_MODELS
from core.Helpers import file_manager
from core.SBI import reparam, run_guards
from core.refusals import Refusal

from tests._fixtures import _WriteFailed, _failing

_NAD = "nadrowski"
_LABELS = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
_MASTER_CELLS = ("master_spont", "master_weak", "master_entrained")


def _cfg(bounds="master.txt", **kw):
    cfg = cli.make_sim_config("NADROWSKI", _LABELS, registry.state_dep_drift("NADROWSKI"),
                              str(bounds_folder(_NAD) / bounds), **kw)
    cfg.hw = config.cpu_device()
    return cfg


# ── the master bounds/cells triple ────────────────────────────────────────────────────────────────
def test_master_bounds_pair_share_one_nd_section():
    """master_spont.txt exists ONLY to drop f_scale and the Forcing section (mode 1 drops f_scale
    because it only ever divides a force). Its ND block must be byte-for-byte the same box, or the
    two modes are quietly inferring over different parameter spaces."""
    forced = file_manager.parse_bounds_file(str(bounds_folder(_NAD) / "master.txt"))
    spont = file_manager.parse_bounds_file(str(bounds_folder(_NAD) / "master_spont.txt"))
    assert list(forced[0].items()) == list(spont[0].items()), "ND sections differ"
    assert list(forced[1]) == ["x_scale", "t_scale", "f_scale"], list(forced[1])
    assert list(spont[1]) == ["x_scale", "t_scale"], list(spont[1])
    assert spont[2] == {} and forced[2], "only the forced file may declare a Forcing section"


def test_every_master_cell_is_strictly_interior_to_the_master_box():
    """A ground truth ON a bound is the hazard the archived cell_2 shipped with (tau_c = 0, temp = 0
    sat exactly on their lower edges), which is why those marginals could only ever be one-sided.
    Strictly interior, with no exceptions, is the property the master cells were built to have."""
    for cell in _MASTER_CELLS:
        cfg = _cfg()
        cli.load_and_validate_gt(cfg, str(cells_folder(_NAD) / f"{cell}.txt"))
        for name, (val, (lo, hi)) in list(cfg.params_dict.items()) + list(cfg.rescale_params.items()):
            assert lo < val < hi, f"{cell}: {name}={val} is not strictly inside ({lo}, {hi})"


def test_every_master_cell_injects_under_every_mode():
    """One cell set, three observation modes. The spontaneous cell deliberately keeps f_scale and a
    zeroed Forcing section so chi mode -- which needs f_scale inferred -- can use it too; extras are
    ignored, never fatal."""
    seen = set()
    for bounds, chi in (("master.txt", False), ("master.txt", True), ("master_spont.txt", False)):
        for cell in _MASTER_CELLS:
            cfg = _cfg(bounds, chi_mode=chi, chi_n_freqs=4)
            problems = cli.validate_gt_file(cfg, str(cells_folder(_NAD) / f"{cell}.txt"))
            assert not problems, f"{bounds} + {cell}: {problems}"
            cli.load_and_validate_gt(cfg, str(cells_folder(_NAD) / f"{cell}.txt"))
            seen.add(cfg.observation_mode)
    assert seen == {"spontaneous", "forced", "chi"}, seen


# Every cell file shipped for the models PRISM ships, with the bounds file it is meant for: (model, cell, bounds), the
# cell in the model's folder of cells and the bounds file in its folder of bounds files. A model's cell with a bounds
# file of its own name goes with it; the Nadrowski cells of one box go with the folder's master box, the spontaneous
# one with its own, and the tier-1 cell with the tier-1 box.
_SHIPPED_CELLS = (
    ("BP", "cell_1.txt", "cell_1.txt"),
    ("BP", "cell_2.txt", "cell_2.txt"),
    ("BP", "cell_3.txt", "cell_3.txt"),
    ("HOPF", "cell.txt", "cell.txt"),
    ("NADROWSKI", "master_entrained.txt", "master.txt"),
    ("NADROWSKI", "master_spont.txt", "master_spont.txt"),
    ("NADROWSKI", "master_spont_tier1.txt", "master_tier1.txt"),
    ("NADROWSKI", "master_weak.txt", "master.txt"),
)


def test_every_shipped_cell_goes_with_the_bounds_file_it_is_meant_for():
    """Every cell file of the models PRISM ships is read against the bounds file it is meant for, as the Inference
    step reads a cell it is handed (``cli.validate_gt_file``), with no complaint; the table holds every such file, so
    a cell added to one of those folders fails here until it is paired. The tier-1 cell handed the forced master box
    is refused under ``cell``: that box infers f_scale, which a tier-1 cell does not carry."""
    shipped = sorted((model, path.relative_to(cells_folder(model)).as_posix()) for model in VALID_MODELS[:3]
                     for path in cells_folder(model).glob("*.txt"))
    assert shipped == [(model, cell) for model, cell, _bounds in _SHIPPED_CELLS], shipped

    def configuration(model, bounds):
        cfg = cli.make_sim_config(model, VALID_LABELS[VALID_MODELS.index(model)], registry.state_dep_drift(model),
                                  str(bounds_folder(model) / bounds))
        cfg.hw = config.cpu_device()
        return cfg

    for model, cell, bounds in _SHIPPED_CELLS:
        assert cli.validate_gt_file(configuration(model, bounds), str(cells_folder(model) / cell)) == [], (cell, bounds)
    with pytest.raises(Refusal) as refused:
        cli.load_and_validate_gt(configuration("NADROWSKI", "master.txt"),
                                 str(cells_folder("nadrowski") / "master_spont_tier1.txt"))
    assert refused.value.field == "cell" and "f_scale" in str(refused.value), (refused.value.field, refused.value)


def test_chi_probe_band_is_sub_resonance():
    """CHI_FREQ_BOUNDS was retargeted to the band where |chi| is actually reproducible: measured on
    the master cell, everything above ~0.25x Omega_0 has CV 0.2-0.7 at EVERY drive amplitude, and
    does not improve from T_obs 5 s to 25 s (so it is systematic, not statistical). The old
    (0.1, 10.0) put 8 of 10 probes at K=10 in that regime. This pins the band against a well-meaning
    revert to 'cover more frequency'."""
    lo, hi = config.CHI_FREQ_BOUNDS
    assert 0 < lo < hi <= 0.3, f"chi probes must stay sub-resonance, got {config.CHI_FREQ_BOUNDS}"
    assert 0 < config.CHI_F0 < 0.2, (
        f"CHI_F0={config.CHI_F0}: 0.2 is the measured entrainment onset -- at or above it the drive "
        f"captures the bundle and chi reports the drive back to itself")


def test_the_units_files_reader_keeps_the_files_order_and_each_unit_once(tmp_path):
    """A units file is read in its own order, each unit once, at its first place, so that what a configuration and a
    record list of the units is the declaration as it is written, the same in every process; read through a set, the
    order changed with the string hash's seed at every launch. The order says nothing of which unit is which: units are
    matched to quantities by their dimension."""
    written = tmp_path / "units.txt"
    written.write_text("# Units\nnm ms pN kHz\n", encoding="utf-8")
    reversed_ = tmp_path / "reversed.txt"
    reversed_.write_text("# Units\nkHz pN\nms nm ms^-1\n", encoding="utf-8")
    assert file_manager.parse_units_file(str(written)) == ("nm", "ms", "pN", "kHz")
    assert file_manager.parse_units_file(str(reversed_)) == ("kHz", "pN", "ms", "nm")


# ── prior identity ────────────────────────────────────────────────────────────────────────────────
def _write_prior(path, lows, highs, keys, model="NADROWSKI"):
    """A minimal on-disk prior file, still used by the atomic-write test below (build_prior's load
    path validation moved to store.load_prior; this helper is just a convenient writer)."""
    d = len(lows)
    base = torch.distributions.MixtureSameFamily(
        torch.distributions.Categorical(probs=torch.ones(2)),
        torch.distributions.MultivariateNormal(torch.zeros(2, d),
                                               covariance_matrix=torch.eye(d).expand(2, d, d)))
    T = reparam.build_box_bijection(torch.tensor(lows), torch.tensor(highs),
                                    torch.zeros(d, dtype=torch.bool))
    file_manager.save_mix_dist(torch.distributions.TransformedDistribution(base, T), str(path),
                               model=model, param_keys=keys)


def test_the_bounds_files_reader_refuses_a_line_it_cannot_read_naming_it(tmp_path):
    """A line of a parameter section that is not a parameter with its two limits is refused by the bounds file's
    reader, under the bounds file, naming the line by its number and its words, and so before any configuration is
    built on the file: it was skipped, or taken as a parameter with no limits, without a word, so a typo could drop a
    parameter or leave one with no box. Read as it stands (``strict=False``, how a page shows a broken file to be
    mended) the file reads as before. Headers, blank lines, square brackets, a unit after a name, spaces, CRLF and
    lines under a header that names no section are read as before, strictly too."""
    from core.refusals import Refusal
    master = (bounds_folder("nadrowski") / "master.txt").read_bytes().decode("utf-8").replace("\r\n", "\n")
    labels = VALID_LABELS[VALID_MODELS.index("NADROWSKI")]
    shipped = file_manager.parse_bounds_file(str(bounds_folder("nadrowski") / "master.txt"))
    for line, lenient_k in (("k in (a, b)", (None, ())), ("k in (0.01, )", (None, (0.01,))),
                            ("k in (1, 2, 3)", (None, (1.0, 2.0, 3.0))), ("k 0.01 5", None), ("k = 0.5", None),
                            ("k in (0.01, 5) # a remark", None), ("k: (0.01, 5)", None)):
        path = tmp_path / "broken.txt"
        path.write_bytes(("\n\n" + master.replace("k in (0.01, 5)", line)).encode("utf-8"))
        for read in (lambda: file_manager.parse_bounds_file(str(path)),
                     lambda: cli.make_sim_config("NADROWSKI", labels, registry.state_dep_drift("NADROWSKI"),
                                                 str(path))):
            with pytest.raises(Refusal) as e:
                read()
            assert e.value.field == "bounds", (line, e.value.field)
            said = (f"The bounds file 'broken.txt' cannot be read at line 4: {line!r} is not a parameter with its "
                    f"two limits, written as 'name in (lower, upper)'.")
            assert str(e.value) == said, str(e.value)
        params, rescale, forcing, _ = file_manager.parse_bounds_file(str(path), strict=False)
        assert params.get("k") == lenient_k and (rescale, forcing) == shipped[1:3], (line, params.get("k"))
        assert [name for name in params if name != "k"] == [name for name in shipped[0] if name != "k"]
    for text in (master.replace("\n", "\r\n"), master.replace("k in (0.01, 5)", "k in [0.01, 5]"),
                 master.replace("k in (0.01, 5)", "k (nm) in (0.01, 5)"),
                 master.replace("k in (0.01, 5)", "\t k in (0.01,5)  "),
                 "\n\n" + master + "\n# Notes\nwritten freely, under a header that names no section\n\n"):
        path = tmp_path / "fine.txt"
        path.write_bytes(text.encode("utf-8"))
        assert file_manager.parse_bounds_file(str(path))[:3] == shipped[:3], text
        assert file_manager.parse_bounds_file(str(path), strict=False)[:3] == shipped[:3], text


def test_a_bounds_cell_or_units_file_saved_with_a_byte_order_mark_reads_as_any_other(tmp_path):
    """A bounds, cell or units file saved with the byte-order mark Notepad can write reads as the same file without it,
    every section included. Read with the mark kept, the first line's heading was not seen as one and the lines under
    it were read under no section, so they were dropped without a word: a bounds file lost the parameters of its first
    section, which decides what is inferred, a cell file its initial conditions, and a units file its units. Each file
    here is a shipped one's own bytes with the mark before them."""
    for shipped, read in ((bounds_folder(_NAD) / "master.txt", file_manager.parse_bounds_file),
                          (cells_folder(_NAD) / "master_weak.txt", file_manager.parse_values_file),
                          (config.units_file(_NAD), file_manager.parse_units_file)):
        marked = tmp_path / shipped.name
        marked.write_bytes(b"\xef\xbb\xbf" + shipped.read_bytes())
        plain = read(str(shipped))
        assert plain[0], f"{shipped.name}: its first section is empty, so the check would be empty"
        assert read(str(marked)) == plain, f"{shipped.name}, saved with a byte-order mark, reads as another file"


def test_a_prior_the_posterior_was_not_trained_with_is_refused():
    """SBC draws theta* from the TRAINING prior. Run against a different one it is not a calibration
    measurement of that posterior at all. The posterior carries its own training prior, so this needs
    no sidecar and works for a posterior trained moments ago and never saved."""
    d = 4
    def gmm(seed):
        torch.manual_seed(seed)
        return torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(probs=torch.rand(3)),
            torch.distributions.MultivariateNormal(torch.randn(3, d),
                                                   covariance_matrix=torch.eye(d).expand(3, d, d)))
    g1, g2 = gmm(1), gmm(2)
    T = reparam.build_box_bijection(torch.zeros(d), torch.ones(d), torch.zeros(d, dtype=torch.bool))
    phys1 = torch.distributions.TransformedDistribution(g1, T)
    phys2 = torch.distributions.TransformedDistribution(g2, T)

    class _Product:                      # stands in for ProductPrior
        def __init__(self, ds): self.distributions = ds

    class _Wrapper:                      # stands in for SBIPriorWrapper
        def __init__(self, g): self.gen_dist = g

    class _Post:
        def __init__(self, p): self.prior = p

    post = _Post(_Wrapper(_Product([g1])))
    # the fingerprint must see the SAME gmm through every wrapper shape it can arrive in
    assert len({orchestrator._gmm_fingerprint(x)
                for x in (g1, phys1, _Product([phys1]), _Wrapper(_Product([g1])))}) == 1
    orchestrator.assert_prior_used_matches_posterior(post, _Product([phys1]), "t")   # must not raise
    try:
        orchestrator.assert_prior_used_matches_posterior(post, _Product([phys2]), "t")
        raise AssertionError("a foreign prior was accepted")
    except Refusal as e:
        assert e.field == "prior", e.field
    # unverifiable on either side => silence, not a false alarm (legacy artifacts land here)
    orchestrator.assert_prior_used_matches_posterior(_Post(None), _Product([phys1]), "t")


# ── the end-of-run artifact writes are atomic ─────────────────────────────────────────────────────
def test_a_torn_prior_write_leaves_the_previous_prior_intact(tmp_path):
    """A prior is not just a file: it is what the training checkpoint's identity fingerprints and what
    SBC draws theta* from. Half-replacing one does not produce a broken run, it produces a run that
    resumes against a distribution nobody can name (2026-08-12: prior_fingerprint is in the checkpoint
    identity for exactly this reason)."""
    path = tmp_path / "_ptest_atomic.pt"
    real_save = torch.save
    try:
        _write_prior(path, [0.0, 0.0], [1.0, 1.0], ["a", "b"])
        first = file_manager.read_prior_metadata(str(path))["param_keys"]
        assert first == ["a", "b"], first

        torch.save = _failing(real_save)
        try:
            _write_prior(path, [0.0, 0.0], [1.0, 1.0], ["c", "d"])
            raise AssertionError("the injected failure did not propagate")
        except _WriteFailed:
            pass
        finally:
            torch.save = real_save

        assert file_manager.read_prior_metadata(str(path))["param_keys"] == ["a", "b"], \
            "a torn write clobbered the prior it was replacing"
        assert not (tmp_path / "_ptest_atomic.pt.tmp").exists(), "a failed write left its temp behind"
    finally:
        torch.save = real_save


def test_atomic_savez_round_trips_and_cannot_be_torn(tmp_path):
    """The .loss.npz is a zip, so a truncated one raises BadZipFile rather than reading short -- and it
    is the file scripts/retrain_convergence.py at 7433ced^ read back for its convergence verdict.

    The round-trip half is load-bearing on its own: np.savez appends '.npz' when handed a NAME but not
    when handed a HANDLE, which is the difference between landing on <name>.loss.npz and on
    <name>.loss.npz.tmp.npz."""
    import numpy as np
    path = tmp_path / "_ptest_atomic.npz"
    real_savez = np.savez
    try:
        file_manager.atomic_savez(path, dict(validation_loss=np.arange(3.0), epochs_trained=7))
        assert path.exists(), f"nothing landed at {path} -- np.savez rewrote the name"
        with np.load(str(path)) as z:
            assert list(z["validation_loss"]) == [0.0, 1.0, 2.0] and int(z["epochs_trained"]) == 7

        np.savez = _failing(real_savez)
        try:
            file_manager.atomic_savez(path, dict(validation_loss=np.arange(99.0), epochs_trained=99))
            raise AssertionError("the injected failure did not propagate")
        except _WriteFailed:
            pass
        finally:
            np.savez = real_savez

        with np.load(str(path)) as z:
            assert int(z["epochs_trained"]) == 7, "a torn write clobbered the previous curve"
        assert not (tmp_path / "_ptest_atomic.npz.tmp").exists(), "a failed write left its temp behind"
    finally:
        np.savez = real_savez


def test_atomic_write_text_keeps_its_line_ends_and_cannot_be_torn(tmp_path, monkeypatch):
    """A record's copy to read (an inference's results.json) is written as UTF-8 with its line ends as given, and a
    write that fails once its bytes have landed leaves the file it was replacing whole and no copy beside it."""
    path = tmp_path / "results.json"
    first = '{\n  "median": 0.5,\n  "name": "ké"\n}'
    file_manager.atomic_write_text(path, first)
    assert path.read_bytes() == first.encode("utf-8")
    monkeypatch.setattr(file_manager.os, "fsync", _failing(os.fsync))
    with pytest.raises(_WriteFailed):
        file_manager.atomic_write_text(path, '{"torn": true}')
    assert path.read_bytes() == first.encode("utf-8"), "a torn write clobbered the copy it was replacing"
    assert not (tmp_path / "results.json.tmp").exists(), "a failed write left its temp behind"


def test_the_atomic_writer_refuses_fewer_than_one_try_before_it_touches_a_file(tmp_path):
    """The writer replaces a file by renaming a finished copy over it, and tries the rename ``retries`` times. Asked for
    no try at all it would write the copy and never rename it: nothing replaced, a stray copy left beside the file, and
    no word said. So fewer than one try is refused at the call, before the writer runs and before any folder or file is
    made; one try is enough."""
    import numpy as np
    kept = tmp_path / "kept.pt"
    kept.write_bytes(b"the file as it was")
    elsewhere = tmp_path / "a folder not made yet" / "state.pt"
    ran = []
    for retries in (0, -1):
        with pytest.raises(ValueError, match="retries"):
            file_manager._atomic_write(elsewhere, ran.append, retries=retries)
        with pytest.raises(ValueError, match="retries"):
            file_manager.atomic_torch_save({"passes": 1}, kept, retries=retries)
        with pytest.raises(ValueError, match="retries"):
            file_manager.atomic_savez(kept, {"passes": np.zeros(1)}, retries=retries)
    assert ran == [], "the writer ran"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.pt"], "a folder or a stray copy was made"
    assert kept.read_bytes() == b"the file as it was"
    file_manager.atomic_torch_save({"passes": 1}, kept, retries=1)
    assert torch.load(kept, weights_only=False) == {"passes": 1}


# ── the chi band/drive preflight (2026-08-19 regression) ─────────────────────────────────────────
def test_a_chi_run_at_a_non_default_band_is_refused_before_the_simulation_spend(monkeypatch):
    """A ~5-day retrain was spent at the RETIRED band (0.1, 10.0) because QSettings restored a value
    saved before the probe band was retargeted below resonance. ``store.load_posterior`` catches that
    disagreement only when a posterior is LOADED, i.e. after the days are gone.

    The subtle half is the LOAD path: it compares the posterior against cfg, so a stale cfg loading
    the posterior trained under that same stale cfg agrees with itself and stays silent. This guard
    compares against config.py, the one party that cannot go stale.

    Scope matters as much as existence: chi_n_freqs must NOT be an error. It is the count an
    OBSERVATION supplies, training draws its own K per batch, and failing on it would refuse a
    perfectly good 7-recording experiment.
    """
    cfg = _cfg(chi_mode=True, chi_n_freqs=4)

    orchestrator._assert_chi_config_is_deliberate(cfg)          # at the defaults: must not raise

    for field, bad in (("chi_freq_bounds", (0.1, 10.0)), ("chi_f0", cfg.chi_f0 * 2)):
        stale = _cfg(chi_mode=True, chi_n_freqs=4)
        setattr(stale, field, bad)
        try:
            orchestrator._assert_chi_config_is_deliberate(stale)
            raise AssertionError(f"a chi run with a non-default {field} was accepted")
        except Refusal as e:
            assert field in str(e), f"the message must name {field}, got: {e}"
            assert e.field is None, "two knobs and a science file; no single control answers it"
            # No front end can produce the mismatch any more: step 1, Model and options, shows config.py's
            # band and drive read-only, and the keys are neither written nor read. Sending an operator to
            # PRISM.ini or to that step would send them to a cause that no longer exists.
            for banned in ("PRISM.ini", "QSettings", "Config tab"):
                assert banned not in str(e), f"the refusal still points at '{banned}': {e}"
            assert "config.py" in str(e), f"the refusal must say what to do instead, got: {e}"

    # K alone is legitimate -- one posterior serves any probe count (build_posterior omits it from
    # training_params on purpose). Refusing it would break the K-agnosticism the set encoder buys.
    k_only = _cfg(chi_mode=True, chi_n_freqs=4)
    k_only.chi_n_freqs = int(config.CHI_N_FREQS) + 3
    orchestrator._assert_chi_config_is_deliberate(k_only)       # must not raise

    # A non-chi run is never gated by a chi knob.
    spont = _cfg("master_spont.txt")
    spont.chi_freq_bounds = (0.1, 10.0)
    orchestrator._assert_chi_config_is_deliberate(spont)        # must not raise

    # THERE IS NO ESCAPE HATCH ANY MORE. PRISM_CHI_OVERRIDE=1 used to let a deliberate band
    # sweep through; its one sanctioned caller is archived, every knob now travels as an argument,
    # and a non-default band means editing config.py deliberately. The refusal must not advertise a
    # variable that does nothing -- an operator who sets it and sees the run proceed learns the wrong
    # lesson, and an operator who sets it and sees it ignored deserves to be told why.
    monkeypatch.setenv("PRISM_CHI_OVERRIDE", "1")
    override = _cfg(chi_mode=True, chi_n_freqs=4)
    override.chi_freq_bounds = (0.1, 10.0)
    try:
        orchestrator._assert_chi_config_is_deliberate(override)
        raise AssertionError("PRISM_CHI_OVERRIDE=1 still let a non-default band through")
    except ValueError as e:
        assert "PRISM_CHI_OVERRIDE" not in str(e), \
            f"the refusal still advertises a hatch that no longer exists: {e}"
        assert "config.py" in str(e), f"the refusal must say what to do instead, got: {e}"
    assert not hasattr(run_guards, "CHI_OVERRIDE_ENV"), "run_guards still defines the override name"
    assert not hasattr(orchestrator, "CHI_OVERRIDE_ENV"), "orchestrator still re-exports the override name"


def test_config_build_refusals_name_their_field():
    """The field keys at the config build, the first thing every subcommand and the Prior step do.
    Each refusal a bad input can provoke there is a Refusal carrying the key of the ONE control that
    answers it -- the chi knob, the cell, the units -- or None for the exactly-one-of check, which is
    a caller's mistake with no control behind it. The texts are unchanged (the pins on them
    elsewhere hold); what changes is the class and the key, so the window's worker can route each to
    the yellow box and the tool can append the flag from its own table instead of the message naming
    one."""
    import dataclasses
    cfg = _cfg(chi_mode=True, chi_n_freqs=4)
    for kw, key in ((dict(chi_k_pad=1), "chi_k_pad"),
                    (dict(chi_n_freqs=cfg.chi_k_pad + 1), "chi_n_freqs"),
                    (dict(chi_max_cycles=config.CHI_MIN_CYCLES), "chi_max_cycles")):
        with pytest.raises(Refusal) as e:
            dataclasses.replace(cfg, **kw)                       # re-runs __post_init__
        assert e.value.field == key, (kw, str(e.value))
    # the cell's CONTENT: a bounds-built config handed a cell with nothing in it
    with pytest.raises(Refusal, match="missing") as e:
        _cfg().inject_ground_truth({}, {}, {}, {})
    assert e.value.field == "cell"
    with pytest.raises(Refusal, match="exactly one of") as e:
        cli.make_sim_config("NADROWSKI", _LABELS, registry.state_dep_drift("NADROWSKI"))
    assert e.value.field is None
    # the bounds FILE itself: a path that names no file is refused by the input kind at the
    # build, never the parser's bare "File not found" from inside file_manager
    with pytest.raises(Refusal, match="The bounds file was not found") as e:
        _cfg("no_such_bounds.txt")
    assert e.value.field == "bounds"
    with pytest.raises(Refusal, match="time unit") as e:
        cli.units_to_factors(("nm", "pN"))                       # no time unit among them
    assert e.value.field == "units"
    with pytest.raises(Refusal, match="units file") as e:
        cli.resolve_units_file("no_such_model_for_this_test")
    assert e.value.field == "units"
