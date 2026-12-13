# PRISM

Research tool for inferring, by simulation-based inference, the parameters of a simulated biophysical model of the inner-ear hair-cell bundle. The application (**PRISM**) has two front ends over one core: a PySide6 desktop GUI and the command-line tool `python -m core`.

Start with the guide in [docs/guide/](docs/guide/): it explains how to use, run and maintain PRISM, with a reading path for each kind of reader.

## Installation

### Requirements

- **uv**, which builds PRISM's environment: it downloads Python 3.12.12 itself, one of uv's own builds, and installs the libraries at the versions `uv.lock` holds, so no other Python, and no conda, is needed. Each platform's section below installs it.
- **git** to clone the repository.
- **No compiler for PRISM's kernel:** Zig's C compiler, with which PRISM compiles its simulation kernel for the processor, comes with `uv sync` as one of the libraries, the `ziglang` package `uv.lock` pins (`requirements.txt` pins it too). A process's first build of that kernel takes about 15 s, while Zig builds its C library into a temporary folder of the process's own, removed when the process ends. (The C compiler the Linux section asks for builds hdbscan, not the kernel.)
- **GPU note:** on Windows/Linux the environment gets the CUDA (`+cu130`) PyTorch build for NVIDIA GPUs; on macOS it gets the CPU/MPS build (there is no CUDA on Mac). See the per-platform notes below.

Clone the repository first (all platforms):

```bash
git clone https://github.com/jd-anabi/PRISM.git
cd PRISM
```

Then follow the section for your platform. On each one PRISM supports you install uv, then build the environment, in the repository's folder, with:

```bash
uv sync --locked
```

This downloads Python 3.12.12 into uv's own folder and builds `.venv` in the repository's folder, with the libraries `uv.lock` holds, pytest included. `--locked` makes it install exactly what `uv.lock` holds and never rewrite the lock: a changed `uv.lock` would mark every record PRISM writes as made from a changed checkout. Run the same command to rebuild the environment, for example after a pull that changed `uv.lock`, with PRISM closed and nothing else running from `.venv`: on Windows a file in use cannot be replaced, and the sync would stop partway. After a change to `pyproject.toml`, run `uv lock` first.

---

### Apple Silicon Mac (M1 / M2 / M3 / M4 — "M-series")

> **You must use a _native arm64_ terminal.** PyTorch 2.9 ships **arm64-only** macOS wheels — there is no Intel (x86_64) macOS build — so the environment's Python must be arm64. A terminal running under Rosetta can leave you with an Intel one (see the troubleshooting note below).

1. **Install uv**, with its installer from astral.sh:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   Or with Homebrew (which is arm64 on Apple Silicon):
   ```bash
   brew install uv
   ```
   Then open a new terminal, so that it finds `uv`.

2. **Build the environment**, in the repository's folder:
   ```bash
   uv sync --locked
   ```

3. **Confirm the environment's Python is arm64** — this must print `arm64`:
   ```bash
   .venv/bin/python -c "import platform; print(platform.machine())"
   ```

4. **Run:** `bash run.sh`

<details>
<summary><b>Troubleshooting: step 3 printed <code>x86_64</code> instead of <code>arm64</code>, or step 2 failed at torch</b></summary>

The environment's Python is an Intel (x86_64) build, for which PyTorch has none: uv was run, or installed, from a terminal running under Rosetta, Apple's Intel emulation (`uname -m` prints `x86_64` in such a terminal). Quit the terminal, select its app in Finder, choose **File > Get Info**, untick **Open using Rosetta**, and open it again: `uname -m` must now print `arm64`. If you installed uv from the Rosetta terminal, install it again from the native one (an Intel Homebrew lives under `/usr/local`, the arm64 one under `/opt/homebrew`). Then build the environment again:

```bash
rm -rf .venv
uv sync --locked
.venv/bin/python -c "import platform; print(platform.machine())"   # -> arm64
```
</details>

---

### Intel Mac (x86_64)

> **Not supported by the pinned dependencies.** PyTorch discontinued Intel-macOS (x86_64) builds after **2.2.2**, so no `torch==2.9.0` wheel exists for Intel Macs and `pip install -r requirements.txt` will fail with `No matching distribution found for torch==2.9.0`. (On an M-series Mac, the pip route gives the same error under an Intel Python.)

Options:

- **Recommended:** run the project on a supported platform — an Apple Silicon Mac, Linux, or Windows.
- **Advanced / untested:** relax the `torch` pin and source an Intel build from conda-forge. The pinned stack (`torch==2.9.0`, `sbi==0.26.1`) has not been tested against older Intel-compatible PyTorch and is not supported here.

---

### Linux

1. **Install uv**, with its installer from astral.sh:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   or with Homebrew, `brew install uv`. Then open a new terminal, so that it finds `uv`.
2. **Build the environment**, in the repository's folder. hdbscan, one of PRISM's libraries, has no prebuilt package for Linux, so `uv sync --locked` builds it from source, and a C compiler must be installed first (on Debian or Ubuntu, `sudo apt install build-essential`). Then:
   ```bash
   uv sync --locked
   ```
   This installs the CUDA build `torch==2.9.0+cu130` (from the PyTorch index `pyproject.toml` names). It uses an **NVIDIA GPU** if present and still runs on CPU otherwise (a large download, since the CUDA libraries come with it).
3. **Run:** `bash run.sh`

**CPU-only / smaller install (no NVIDIA GPU):** `uv.lock` holds the CUDA build only, so a CPU build of PyTorch goes through `requirements.txt` and pip instead: see [A CPU-only torch, or pip](#a-cpu-only-torch-or-pip).

---

### Windows

1. **Install uv**, with winget:
   ```bat
   winget install astral-sh.uv
   ```
   or with its PowerShell installer from astral.sh:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   Then open a new terminal, so that it finds `uv`.
2. **Build the environment**, in the repository's folder:
   ```bat
   uv sync --locked
   ```
   This installs `torch==2.9.0+cu130` (CUDA build) for **NVIDIA GPUs**; it also runs CPU-only if you have no NVIDIA GPU (large download).
3. **Run:** double-click **`run.bat`**, or type `.\run.bat` in a terminal. PRISM opens in its own window, with no console window beside it. Starting it again while it is open brings that window to the front. The launcher finds the environment's Python itself, `.venv\Scripts\pythonw.exe` in the repository's folder; when that is not there, a Windows message says what to do. The first time, it also puts a PRISM shortcut on the desktop. `run.bat --where` says which Python it would use, and starts nothing.

**CPU-only / smaller install:** as on Linux, through `requirements.txt` and pip ([A CPU-only torch, or pip](#a-cpu-only-torch-or-pip)).

---

### A CPU-only torch, or pip

`uv.lock` gives Windows and Linux PyTorch's CUDA build, so a CPU-only torch, or any install by pip, goes through `requirements.txt`. It pins PRISM's own libraries at the versions `uv.lock` holds (a test keeps the two equal) for Windows, Linux x86_64 and Apple-silicon macOS; on Linux arm64 its `+cu130` torchvision pin has no build, and uv's route works there. The libraries those pull in are pip's own choice: only uv holds them at the lock's versions.

Make the environment in the repository's folder, so that `run.bat` finds it, and activate it; the `python` that makes it must be a Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

Then, in it:

```bash
pip install -r requirements.txt
```

For a CPU-only torch, install the CPU build from PyTorch's CPU index first, then the rest from a copy of `requirements.txt` kept outside the repository, with its two `+cu130` lines deleted. Leave `requirements.txt` itself as it is: like a changed `uv.lock`, an edit to a tracked file marks every record PRISM writes as made from a changed checkout.

```bash
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r ../requirements-cpu.txt   # the copy, without the two +cu130 lines
```

`run.bat` looks for no Python but the one in `.venv`, and `bash run.sh` takes that one first, else `python3`: an environment made anywhere else is launched directly ([Running the app](#running-the-app)).

---

## Running the app

Use the launchers below (they `cd` to the repository root for you). The working directory does not matter to the code: `core/config.py` resolves the `Resources/` inputs and the `Artifacts/` root from its own location, and `PRISM_RESOURCES` / `PRISM_ARTIFACTS` override them.

| Platform        | Launch the GUI                                 |
| --------------- | ---------------------------------------------- |
| macOS / Linux   | `bash run.sh`                                  |
| Windows         | `run.bat`                                      |
| Any OS (direct) | `python -m core.gui`                           |

The launchers set `KMP_DUPLICATE_LIB_OK=TRUE` for you, and so does the window's entry module itself before anything imports torch, so a direct launch needs it no longer; torch brings an OpenMP runtime of its own, and where a second copy is loaded beside it (MKL's, in a conda environment) the first simulation can abort with OMP Error #15 and no traceback unless it is set.

On Windows the launcher starts PRISM without a console, so nothing the program prints is on screen: a run's full text is behind "Show the full text" on the run's page and in the dated file that page opens, and what PRISM prints outside a run goes to `window-log.txt` beside its settings file. The direct launch in the table keeps a console.

For the direct launch, and for the command-line tool below, `python` is the environment's: activate `.venv` first (`source .venv/bin/activate` on macOS/Linux, `.venv\Scripts\activate` on Windows), or call its Python by its path (`.venv/bin/python -m core.gui`, `.venv\Scripts\python.exe -m core.gui`). On macOS/Linux, `bash run.sh` uses `.venv/bin/python` itself, else `python3`; it starts PRISM in the background and gives the prompt back at once, after one line that says where to look if no window opens: what PRISM prints goes to `window-log.txt` beside its settings file, as on Windows.

## The command-line tool

PRISM has two front ends over one core: the desktop window and the command-line tool, `python -m core <subcommand> [<mode>] <flags>`. The tool takes flags only and never prompts, so a run can be written down and repeated. Both call the same stages and the same diagnostics, but for the tool's `sets` family, which the window does not run yet; the window lists the diagnostics in its Checks step, and the tool's `artifacts` family is the twin of the window's Records screen. Run it from the repository root, in the environment the window uses. No flag edits a configuration constant: each becomes an argument to a stage, to the configuration or to the store the tool builds (or, for `smoke --stages`, the choice of stages), so a flag you leave off gives the stage's own default, except `validate --seed` and `sets train --seed` (the tool draws and records one) and `smoke` (which always passes its own small sizes; [the rule](docs/guide/command-line.md#conventions)). `--bounds` is required by every command that builds a configuration (all but `artifacts`): the bounds file declares which parameters are inferred and in what order, and what a stored prior or posterior is checked against. `--chi` is off by default, so every chi command passes it, and a chain keeps it the same from prior to inference.

One row per subcommand, and per mode where a subcommand has modes; each name links to its section of the command-line page. The store's kinds are `prior`, `simulation`, `posterior`, `observation`, `calibration`, `inference`, `diagnostic` and `fit`.

| command | what it does | what it writes |
|---|---|---|
| [`prior`](docs/guide/command-line.md#prior) | Builds a stability-screened prior over the bounds file's parameters | `prior` |
| [`train`](docs/guide/command-line.md#train) | Trains an amortized posterior on a stored prior | `posterior`; as it runs, the `simulation` cache and a kept training (`fit`, removed once the posterior is written) |
| [`validate`](docs/guide/command-line.md#validate) | Calibrates a posterior without an observation: SBC, TARP, one verdict | `calibration` |
| [`infer`](docs/guide/command-line.md#infer) | Runs a posterior on one observation, simulated from a cell or built from recordings | `observation`, `inference` |
| [`tsnpe`](docs/guide/command-line.md#tsnpe) | One narrowing round: a region around an observation, then training on the prior restricted to it | `posterior` (not amortized); as it runs, its `simulation` cache and a kept training (`fit`, removed once the posterior is written) |
| [`sets train`](docs/guide/command-line.md#sets-train) | Trains a set posterior on a stored prior, over sets of recordings drawn fresh every pass from an experiment's family | `posterior` (its mode `sets`); as it runs, a kept training (`fit`, removed once the posterior is written) |
| [`sets infer`](docs/guide/command-line.md#sets-infer) | Runs a set posterior on bench recordings, each made under one of an experiment's conditions or under none | `observation` (its mode `sets`), `inference` |
| [`sbc`](docs/guide/command-line.md#sbc) | SBC repeated on one posterior, to show its run-to-run spread | `diagnostic` |
| [`identifiability rotation`](docs/guide/command-line.md#identifiability-rotation) | Decomposes a trained posterior's Fisher eigenbasis; simulates nothing | `diagnostic` |
| [`identifiability laplace`](docs/guide/command-line.md#identifiability-laplace) | Laplace marginal SD of every parameter at a cell's ground truth and at draws from the training prior | `diagnostic` |
| [`identifiability jacobian`](docs/guide/command-line.md#identifiability-jacobian) | The degeneracy map at a cell's ground truth; needs no posterior | `diagnostic` |
| [`ablation`](docs/guide/command-line.md#ablation) | Which conditioning channels the trained flow can see; simulates nothing | `diagnostic` |
| [`probes band`](docs/guide/command-line.md#probes-band) | Do the configured chi band and drive hold for this cell? | `diagnostic` |
| [`probes mask`](docs/guide/command-line.md#probes-mask) | Why training throws probes out, over a prior | `diagnostic` |
| [`probes drive`](docs/guide/command-line.md#probes-drive) | How hard a lab can drive this cell | `diagnostic` |
| [`smoke`](docs/guide/command-line.md#smoke) | Every stage end to end at tiny sizes; run it on the card after changing code that moves tensors | `prior`, `posterior`, `calibration`, `observation`, `inference` (one per stage that builds it) and, with `--checkpoint`, the `simulation` cache, in a store of its own: a fresh temporary folder, or the one `--store-root` names |
| [`artifacts list`](docs/guide/command-line.md#artifacts-list) | One line per record of a kind, or of all eight | nothing |
| [`artifacts show`](docs/guide/command-line.md#artifacts-show) | One record's manifest and the log of the run that wrote it | nothing |
| [`artifacts note`](docs/guide/command-line.md#artifacts-note) | Sets or clears one record's note | nothing new (the note in the manifest) |
| [`artifacts rm`](docs/guide/command-line.md#artifacts-rm) | Deletes one record; refused while another record depends on it | nothing (removes a record) |
| [`artifacts sweep`](docs/guide/command-line.md#artifacts-sweep) | Removes leftover directories with no manifest; a dry run until `--yes` | nothing (removes leftovers) |
| [`artifacts summary`](docs/guide/command-line.md#artifacts-summary) | The lineage report: a record, then its parents back | nothing (`--out` writes the report to a file) |

Four groups of flags mean the same wherever they appear:

- [Configuration](docs/guide/command-line.md#configuration-flags): `--bounds`, `--model`, `--chi` / `--no-chi`, `--chi-k`, `--device`. Every command that builds a configuration takes them; the `probes` and `sets` modes take `--bounds`, `--model` and `--device` only.
- [Naming](docs/guide/command-line.md#naming-flags): `--name`, `--note`. Every command that writes a record but `smoke`; a taken name is refused before anything is spent.
- [Training cache](docs/guide/command-line.md#training-cache-flags): `--resume auto|require|never`, `--new-run`. On `train`, `tsnpe` and `smoke`; a run resumes its own simulation cache, and `--new-run` consents to a new one beside a cache exactly one setting away.
- [Acceptance](docs/guide/command-line.md#acceptance-flags): `--accept-truncated` (on `validate`, `infer`, `tsnpe`, `sbc`, `identifiability rotation`, `identifiability laplace` and `ablation`, the commands that load one of today's posteriors) and `--accept-other-observation` (on `infer` only). The only ways past the two refusals on a narrowed (`tsnpe`) posterior; each use is recorded in what the run writes.

Four environment variables, the ones `python -m core --help` names; the last two are never flags: they change how a batch is planned in memory, or how often memory is reported, and never the rows it produces ([details](docs/guide/command-line.md#environment-variables)):

- `PRISM_RESOURCES`: the inputs root (default `<repo>/Resources`).
- `PRISM_ARTIFACTS`: the records root (default `<repo>/Artifacts`). Every subcommand writes there except `smoke`.
- `PRISM_VRAM_CEILING_GIB`: the GiB one simulation batch may plan to occupy; 0 or unset is automatic; read afresh for every batch plan.
- `PRISM_MEM_LOG_EVERY`: the batches between memory log lines; read once, when the memory planner is first imported.

Exit codes ([details](docs/guide/command-line.md#exit-codes)): `0` success, and a result the command judged, such as a calibration whose verdict is FAIL; `1` a refusal, printed as `prism <subcommand>: refused: <message>`, usually ending with the flag that answers it (an error raised as a plain `ValueError`, or a missing file that no check names, adds its class before the message and `[raised at <file>:<line>]` after it), or a bug; `2` a usage error; `130` Ctrl-C.

Three examples, run from the repository root in one shell. The first line points `PRISM_ARTIFACTS` at a scratch folder, so the real `Artifacts/` gains nothing; delete that folder when you are done.

**A chain of sets of recordings.** The prior builds at its full default size, about a minute and a half on the card and longer on the CPU; the training, its calibration and the inference run at sizes that show the chain working and mean nothing more. The last line prints the inference's lineage back to the prior.

```bash
export PRISM_ARTIFACTS="$HOME/prism-scratch"    # PowerShell: $env:PRISM_ARTIFACTS = "$HOME\prism-scratch"
python -m core prior     --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --name demo_prior
python -m core sets train --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --prior demo_prior --experiment development --pass-rows 256 --validation-rows 128 --max-passes 3 --name demo_posterior
python -m core sets sbc   --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior demo_posterior --design spontaneous-pair --observations 8 --seed 7
python -m core sets infer --bounds Resources/Models/hairbundlegatingspring3d/bounds/master_tier1.txt --posterior demo_posterior --cell Resources/Models/hairbundlegatingspring3d/cells/master_spont_tier1.txt --design bench --name demo_inference
python -m core artifacts summary inference demo_inference
```

**A probe check on one cell.** Do the configured chi band and drive hold for it, and how hard can it be driven? Each writes one `diagnostic` record, and `python -m core artifacts show diagnostic spont_band` prints its manifest.

```bash
python -m core probes band  --bounds Resources/Models/nadrowski/bounds/master.txt --cell Resources/Models/nadrowski/cells/master_spont.txt --name spont_band
python -m core probes drive --bounds Resources/Models/nadrowski/bounds/master.txt --cell Resources/Models/nadrowski/cells/master_spont.txt --name spont_drive
```

[The command-line page](docs/guide/command-line.md) lists every subcommand, mode and flag with what each writes, refuses and prints. `python -m core <subcommand> --help` (`python -m core <family> <mode> --help` for a mode) lists a command's flags with their defaults, imports no torch and needs no graphics card.
