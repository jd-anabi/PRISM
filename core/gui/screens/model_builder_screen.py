"""The user-defined model builder (reached from the list under Your own models).

Declare state variables, then per variable type the deterministic RHS of dx/dt and the white-noise
strength D (each step of the simulation scales its noise by g = sqrt(2*D); parameters and numbers give additive
noise, a state variable multiplicative noise). Equations are NONDIMENSIONAL (nothing auto-nondimensionalizes). x_scale /
t_scale redimensionalize the model's displacement and time, and for a model eligible for inference (at least
one parameter) both are also inferred, within half to twice the values given. Variable 1 is the observable,
the one a recording measures. The builder writes the model file's version 5.

A saved model that uses a part the builder cannot show yet -- a start drawn at random, named intermediates, entry
points or constants, and a version-3 model's drive per variable is an entry point now; a scale in another unit than
nm or s, with a range other than half to twice its value, or beyond the two -- opens read-only
(``model_store.builder_view``): a save writes only what the form holds, and would drop the part.

Everything here is light (sympy parse + a 100-step batch-1 smoke integration, milliseconds), so it all
runs on the GUI thread -- no run host, no dispatch. Saving is refused while a task runs anywhere in the
app (refreshing the model combos mid-run would fight the app-wide control lock), and persistence goes
through core/Helpers/model_store.py (the JSON + the bounds/cells/units triple, in the model's own folder).
"""
import math

import torch
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QStackedWidget,
                               QVBoxLayout, QWidget)

from core import config, registry
from core.config import DT_EXP_S
from core.Helpers import model_store
from core.Models import stepping
from core.Models.user_model import ModelParseError, parse_user_model
from core.refusals import Refusal, refuse, require_positive

from .. import fields as gui_fields
from ..design import SPACE
from ..run.controller import controller
from ..widgets.refusal_box import show_refusal
from ..widgets.help_badge import add_help_row
from ..widgets.labeled_inputs import FloatField
from ..widgets.field_row import LabeledFieldRow
from ..widgets.forms import make_form

HELP = {
    "name": "The model's name as it appears in every model dropdown. Letters/digits/_ (max 24).",
    "variables": "Comma-separated state variable names, e.g. `x, y`. One first-order equation per "
                 "variable; the FIRST variable is the observable, the one a recording measures. A "
                 "2nd-order system "
                 "must be written as two first-order equations.",
    "drift": "The deterministic right-hand side of dx/dt (nondimensional; may be nonlinear). Use the "
             "declared variables, parameters (any new name), numbers, + - * / ^ ( ) and "
             "sin cos tan asin acos atan sinh cosh tanh exp log sqrt abs sign, pi.",
    "D": "White-noise strength D (<xi(t)xi(t')> = 2 D delta): each step of the simulation scales its "
         "noise by sqrt(2*D). Use parameters/numbers for additive noise, or reference state variables for "
         "multiplicative (state-dependent) noise; 0 = noiseless.",
    "init": "Initial condition for this variable (nondimensional).",
    "x_scale": "Length scale (nm per ND unit). It redimensionalizes the model's displacement, and "
               "for a model eligible for inference (at least one parameter) it is also inferred, "
               "within half to twice this value.",
    "t_scale": "Time scale (seconds per ND time unit). It maps ND time to seconds, and "
               "for a model eligible for inference (at least one parameter) it is also inferred, "
               "within half to twice this value.",
}

_SMOKE_STEPS = 100          # validation integration length (batch 1 -- milliseconds)
_SMOKE_SEED = 0             # the validation integration's unit normals: the same draws at every check


class _VarRow(QGroupBox):
    """One state variable's definition: drift | D | init."""

    def __init__(self, var_name: str, parent=None):
        super().__init__(f"d{var_name}/dt", parent)
        self.var_name = var_name
        form = make_form(self)

        self.drift = QLineEdit()
        self.drift.setPlaceholderText(f"e.g. mu*{var_name} - {var_name}^3")
        self.noise = QLineEdit("0")
        self.init = FloatField(0.0)

        add_help_row(form, "drift", self.drift, HELP["drift"])
        add_help_row(form, "D", self.noise, HELP["D"])
        add_help_row(form, "init", self.init, HELP["init"])

    def values(self) -> dict:
        """The variable as a model file holds it: exactly its name, drift, noise strength and initial condition."""
        return {"name": self.var_name, "drift": self.drift.text(), "D": self.noise.text() or "0",
                "init": self.init.value()}

    def populate(self, v: dict) -> None:
        self.drift.setText(str(v.get("drift", "")))
        self.noise.setText(str(v.get("D", "0")))
        init = v.get("init", 0.0)
        if model_store.is_random_start(init):
            # The box holds one number, so a model with a start drawn at random opens read-only
            # (model_store.builder_view); its box says the range in words.
            self.init.setText(f"{init['draw']} from {init['lo']:g} to {init['hi']:g}")
        else:
            self.init.setText(repr(float(init)))


class _ParamRow(QWidget):
    """One parameter's ground-truth value, its SBI inference box, and that box's coordinate.

    TWO lines, deliberately: ``value | auto | min | max`` then ``box``. The first line already packs
    3 fields + 4 labels + a checkbox -- the most crowded composite row in the app, the worst
    offender for splitting an already-narrow controls column N ways; a fifth control on it
    would leave each field a few characters wide again. Both lines are ``LabeledFieldRow``, so the
    minimum widths and growth policy stay in the one place that owns them.

    'auto' reproduces the placeholder box ``model_store.nd_bounds`` (v - pad, v + pad); unchecking it
    exposes an editable (min, max) for a tighter, physical prior. ``spec()`` returns
    (value, lo, hi, box) and is the single reuse of the placeholder rule when auto is on.
    """

    def __init__(self, value=1.0, lo=None, hi=None, box=None, parent=None):
        super().__init__(parent)
        self.value = FloatField(value)
        self.auto = QCheckBox("auto")
        self.lo = FloatField(0.0)
        self.hi = FloatField(0.0)
        self.box = QComboBox()
        self.box.addItems(list(model_store.BOX_KINDS))
        self.box.setToolTip(
            "The coordinate this parameter's box bijection works in.\n"
            "'log' linearizes a multiplicative parameter before the Fisher rotation and needs min > 0.\n"
            "It changes the coordinate the flow trains in — NOT where the prior puts its mass.")
        # A falsy caption omits the label, so the unlabelled "auto" checkbox sits in the same row
        # machinery as the labelled fields.
        top = LabeledFieldRow((("value", self.value), ("", self.auto),
                               ("min", self.lo), ("max", self.hi)))
        bottom = LabeledFieldRow((("box", self.box),))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACE[0])
        layout.addWidget(top)
        layout.addWidget(bottom)
        self.auto.toggled.connect(self._on_auto)
        self.set_spec(value, lo, hi, box)

    def _on_auto(self, checked: bool) -> None:
        # Disable the fields under auto, and (re)seed them with the placeholder box so unchecking leaves
        # a sensible editable starting point rather than a blank/zero range.
        self.lo.setEnabled(not checked)
        self.hi.setEnabled(not checked)
        lo, hi = model_store.nd_bounds(self.value.value())
        self.lo.setText(repr(lo))
        self.hi.setText(repr(hi))

    def spec(self) -> tuple:
        """(value, lo, hi, box). lo/hi are None when the box is on but a field does not parse -- a
        blank "min" used to come back as a real bound of 0.0 (FloatField.value()'s documented hazard,
        which widgets/param_grid guards against and this row did not). _validate turns the None into
        a message; it must never reach model_store as a number the user did not type."""
        v = self.value.value()
        box = self.box.currentText()
        if self.auto.isChecked():
            lo, hi = model_store.nd_bounds(v)
            return v, lo, hi, box
        return v, self.lo.value_or_none(), self.hi.value_or_none(), box

    def set_spec(self, value, lo=None, hi=None, box=None) -> None:
        value = float(value)
        auto = lo is None or hi is None or (float(lo), float(hi)) == model_store.nd_bounds(value)
        self.value.setText(repr(value))
        self.auto.setChecked(auto)                 # fires _on_auto (seeds the placeholder box) if it flips
        if auto:
            alo, ahi = model_store.nd_bounds(value)
            self.lo.setText(repr(alo))
            self.hi.setText(repr(ahi))
        else:
            self.lo.setText(repr(float(lo)))
            self.hi.setText(repr(float(hi)))
        self.lo.setEnabled(not auto)
        self.hi.setEnabled(not auto)
        idx = self.box.findText(str(box or "linear"))
        self.box.setCurrentIndex(idx if idx >= 0 else 0)


class ModelBuilderScreen(QWidget):
    """The user-model builder: equations, variables, parameters, validate + save.

    Drives sympy compilation, a short on-thread smoke integration, and model_store persistence (the
    bounds/cells/units triple plus the registry JSON -- written triple-first, JSON last, since the
    JSON is the commit point). Persists no QSettings of its own; a saved model IS the artifact.
    """

    def __init__(self, on_saved=None, on_back=None, parent=None):
        """``on_saved(name)`` fires after a successful save (the list of your own models names it and MainWindow
        refreshes the model combos); ``on_back()`` returns to that list."""
        super().__init__(parent)
        self._on_saved = on_saved
        self._on_back = on_back
        self._editing_name = None                 # set by load_existing(); None = creating new
        self._read_only = False                   # set by load_existing() for a model the form cannot hold
        self._var_rows = []                       # [_VarRow] in declared order
        self._param_fields = {}                   # name -> _ParamRow (rebuilt by _detect_params)

        heading = QLabel("Model builder")
        heading.setProperty("type", "heading")

        # The three boxes of inputs are kept, as the variables' rows and the Validate and Save buttons are: a
        # read-only model disables every one of them (_set_read_only).
        definition = self._definition = QGroupBox("Definition")
        dform = make_form(definition)
        self.name_edit = QLineEdit()
        self.vars_edit = QLineEdit()
        self.vars_edit.setPlaceholderText("e.g. x, y")
        btn_vars = QPushButton("Set variables")
        btn_vars.clicked.connect(self._set_variables)
        vrow = QHBoxLayout()
        vrow.addWidget(self.vars_edit, 1)
        vrow.addWidget(btn_vars)
        add_help_row(dform, "name", self.name_edit, HELP["name"])
        vrow_w = QWidget()
        vrow_w.setLayout(vrow)
        add_help_row(dform, "variables", vrow_w, HELP["variables"])

        self._rows_host = QVBoxLayout()           # the per-variable _VarRow stack

        params_box = self._params_box = QGroupBox("Parameter values")
        pv = QVBoxLayout(params_box)
        btn_detect = QPushButton("Detect parameters")
        btn_detect.clicked.connect(self._detect_params)
        self._params_form = make_form()
        pv.addWidget(btn_detect)
        pv.addLayout(self._params_form)

        scales_box = self._scales_box = QGroupBox("Display scales")
        sform = make_form(scales_box)
        self.x_scale = FloatField(10.0)
        self.t_scale = FloatField(0.01)
        add_help_row(sform, gui_fields.label("x_scale"), self.x_scale, HELP["x_scale"])
        add_help_row(sform, gui_fields.label("t_scale"), self.t_scale, HELP["t_scale"])

        self.status = QLabel("")
        self.status.setWordWrap(True)

        self.btn_validate = QPushButton("Validate")
        self.btn_validate.clicked.connect(self._validate_clicked)
        self.btn_save = QPushButton("Save model")
        self.btn_save.setProperty("accent", True)              # primary CTA (Fluent accent)
        self.btn_save.clicked.connect(self._save)
        btn_back = QPushButton("Back to your models")
        btn_back.clicked.connect(lambda: self._on_back and self._on_back())
        btns = QHBoxLayout()
        btns.addWidget(self.btn_validate)
        btns.addWidget(self.btn_save)
        btns.addStretch(1)
        btns.addWidget(btn_back)

        inner = QWidget()
        iv = QVBoxLayout(inner)
        iv.addWidget(heading)
        iv.addWidget(definition)
        iv.addLayout(self._rows_host)
        iv.addWidget(params_box)
        iv.addWidget(scales_box)
        iv.addWidget(self.status)
        iv.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inner)

        # STICKY ACTION BAR, outside the scroll area. Validate/Save used to be the last thing INSIDE
        # the scrolled column, below one _VarRow per state variable and one _ParamRow per parameter --
        # both unbounded. With ~15 parameters they sat a full screen below the fold, which is why the
        # Save button was reported as missing entirely. Actions must not be something you have to
        # hunt for.
        action_bar = QWidget()
        action_bar.setObjectName("actionBar")
        ab = QHBoxLayout(action_bar)
        ab.setContentsMargins(8, 6, 8, 6)
        ab.addLayout(btns)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll, 1)
        layout.addWidget(action_bar)

    # ── dynamic rows ──────────────────────────────────────────────────────────
    def _set_variables(self):
        names = [n.strip() for n in self.vars_edit.text().split(",") if n.strip()]
        if not names:
            self._set_status("Type at least one variable name (e.g. `x` or `x, y`).", error=True)
            return
        old = {row.var_name: row.values() for row in self._var_rows}
        for row in self._var_rows:
            self._rows_host.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._var_rows = []
        for name in names:
            row = _VarRow(name)
            if name in old:
                row.populate(old[name])           # keep typed content across a variable-list edit
            self._rows_host.addWidget(row)
            self._var_rows.append(row)
        self._set_status(f"{len(names)} variable(s): fill in each equation, then Detect parameters.")

    def _detect_params(self):
        variables = [row.values() for row in self._var_rows]
        if not variables:
            self._set_status("Set the variables first.", error=True)
            return
        try:
            compiled = parse_user_model(variables)
        except ModelParseError as e:
            self._set_status(str(e), error=True)
            return
        old = {name: row.spec() for name, row in self._param_fields.items()}
        self._clear_params()
        for name in compiled.param_names:
            # keep typed (value, lo, hi, box) -- spec() and __init__ are positionally matched, so a
            # field added to one has to be added to the other or a re-detect silently drops it.
            row = _ParamRow(*old[name]) if name in old else _ParamRow(1.0)
            self._param_fields[name] = row
            self._params_form.addRow(name, row)
        self._set_status(f"Found {len(compiled.param_names)} parameter(s): "
                         f"{', '.join(compiled.param_names) or '(none)'}. Set values, then Validate.")
        return compiled

    def _clear_params(self) -> None:
        while self._params_form.rowCount():
            self._params_form.removeRow(0)
        self._param_fields = {}

    def _show_params(self, params: dict) -> None:
        """One parameter row per entry of ``params``, in its order, each holding that entry: the rows of a read-only
        model, whose equations name parts the form does not hold, so that detecting the parameters would read those
        names as parameters."""
        self._clear_params()
        for name, e in params.items():
            row = _ParamRow(float(e["value"]), float(e["lo"]), float(e["hi"]), e["box"])
            self._param_fields[name] = row
            self._params_form.addRow(name, row)

    # ── validate / save ───────────────────────────────────────────────────────
    def _assemble_doc(self) -> dict:
        return {
            "schema_version": model_store.SCHEMA_VERSION,
            "name": self.name_edit.text().strip(),
            "variables": [row.values() for row in self._var_rows],
            "params": {name: dict(zip(("value", "lo", "hi", "box"), row.spec()))
                       for name, row in self._param_fields.items()},
            "rescale": {"x_scale": model_store.proposed_scale(self.x_scale.value(), "nm"),
                        "t_scale": model_store.proposed_scale(self.t_scale.value(), "s")},
        }

    def _validate(self):
        """Parse + compile + a short batch-1 smoke integration. Returns the doc, or None (status set).

        A problem with one numeric box RAISES a ``Refusal`` keyed to that box, which the two click
        entries route to ``_refusal``; the problems no one box answers -- a task running, no
        variables, a bad name, a parse or integration failure -- stay status-line sentences and
        return None."""
        if controller().is_live():
            # Refused while a task runs anywhere in the app, as Save is, so that the two buttons
            # answer alike while a worker holds the app.
            self._set_status("A task is running -- wait for it to finish before validating.", error=True)
            return None
        if not self._var_rows:
            self._set_status("Set the variables first.", error=True)
            return None
        try:
            name = model_store.validate_name(self.name_edit.text())
        except ValueError as e:
            self._set_status(str(e), error=True)
            return None
        # Read the numeric boxes through value_or_none BEFORE assembling the document: value()
        # returns 0.0 for a blank, so a check written against the assembled doc would judge a blank
        # box as a typed zero.
        require_positive("x_scale", self.x_scale.value_or_none())
        # The transient budget is model_store's own save-time rule, asked here in its words: the smoke
        # integration below runs at any t_scale, so without it Validate passed a form that Save then
        # refused on the status line alone, naming no box.
        budget = model_store.t_scale_problem(require_positive("t_scale", self.t_scale.value_or_none()))
        if budget:
            refuse("t_scale", budget)
        for row in self._var_rows:
            v = row.init.value_or_none()
            if v is None or not math.isfinite(v):
                refuse("init", f"The initial condition for '{row.var_name}' is blank or not a "
                               f"finite number.")
        doc = self._assemble_doc()
        doc["name"] = name
        try:
            compiled = parse_user_model(doc["variables"])
        except ModelParseError as e:
            self._set_status(str(e), error=True)
            return None
        missing = [p for p in compiled.param_names if p not in self._param_fields]
        if missing:
            self._set_status(f"New parameter(s) {missing} have no value yet -- "
                             "click 'Detect parameters' first.", error=True)
            return None
        doc["params"] = {p: doc["params"][p] for p in compiled.param_names}
        t_scale = doc["rescale"]["t_scale"]["value"]
        for p, e in doc["params"].items():         # UX pre-check; model_store's save re-enforces it
            # None means the field did not parse -- a blank box, or "-" mid-typing. Refused here so
            # it is a message about THAT parameter rather than model_store rejecting a 0.0 the user
            # never typed. The parameter's NAME is in every sentence because these rows repeat: one
            # key names the kind of field, the sentence names which row. The value is read off its
            # box through value_or_none, not off e["value"]: spec() reads it through value(), which
            # turns a cleared box into a 0.0 this check could never refuse.
            for key, which, v in (("param_value", "value", self._param_fields[p].value.value_or_none()),
                                  ("param_min", "minimum", e["lo"]),
                                  ("param_max", "maximum", e["hi"])):
                if v is None or not math.isfinite(v):
                    refuse(key, f"Parameter '{p}': the {which} is blank or not a finite number.")
            if not e["lo"] < e["hi"]:
                refuse("param_min", f"Parameter '{p}': the minimum must be below the maximum "
                                    f"(got {e['lo']:g} and {e['hi']:g}).")
            if not e["lo"] <= e["value"] <= e["hi"]:
                refuse("param_value", f"Parameter '{p}': the value {e['value']:g} is outside its "
                                      f"bounds ({e['lo']:g}, {e['hi']:g}).")
            # A log coordinate needs a positive lower bound. reparam._log_mask would otherwise
            # downgrade it to linear with a warnings.warn that never reaches the GUI, so the model
            # would train in a coordinate the user did not pick, silently. model_store's save
            # re-enforces this.
            if e["box"] == "log" and e["lo"] <= 0:
                if self._param_fields[p].auto.isChecked():
                    # The automatic box starts at or below 0 for EVERY value (nd_bounds pads by at
                    # least |v|), so "raise the minimum" named a box 'auto' has disabled; the fix is to
                    # leave the automatic bounds first.
                    refuse("param_min", f"Parameter '{p}': a log coordinate needs a minimum above 0, "
                                        f"and its automatic bounds always start at or below 0 (here "
                                        f"{e['lo']:g}); turn the automatic bounds off and raise the "
                                        f"minimum, or set this parameter back to 'linear'.")
                refuse("param_min", f"Parameter '{p}': a log coordinate needs a minimum above 0 "
                                    f"(got {e['lo']:g}); raise the minimum, or set this parameter "
                                    f"back to 'linear'.")

        # Smoke integration at the stream's fine ND step (dt_exp over the t_scale upper bound): the
        # plain step of the plain stepping, in double precision, undriven, on seeded unit normals.
        try:
            n_vars = len(compiled.var_names)
            params = torch.tensor([[doc["params"][p]["value"] for p in compiled.param_names]], dtype=torch.float64)
            inits = torch.tensor([[float(v["init"]) for v in doc["variables"]]], dtype=torch.float64)
            normals = torch.randn((_SMOKE_STEPS, 1, n_vars), dtype=torch.float64,
                                  generator=torch.Generator().manual_seed(_SMOKE_SEED))
            dt_nd = DT_EXP_S / (2.0 * t_scale)
            res = stepping.integrate(compiled, inits, params, _SMOKE_STEPS, dt_nd, normals=normals,
                                     corrected=False)
            # Every state must be finite in single precision too, the simulation kernel's precision:
            # a path past float32's largest number is finite in double and infinite in the kernel.
            if not bool(torch.isfinite(res.to(torch.float32)).all()):
                self._set_status("Validation integration diverged (NaN/inf) -- check the drift/noise "
                                 "expressions or the initial conditions.", error=True)
                return None
        except Exception as e:                       # noqa: BLE001 -- any numeric failure is user-facing
            self._set_status(f"Validation integration failed: {e}", error=True)
            return None
        return doc

    def _validate_clicked(self):
        if self._read_only:
            return                                   # its button is disabled: a read-only model is not checked
        try:
            doc = self._validate()
        except Refusal as e:
            self._refusal(e)
            return
        if doc is not None:
            self._set_status(f"'{doc['name']}' is valid: {len(doc['variables'])} variable(s), "
                             f"{len(doc['params'])} parameter(s). Ready to save.")

    def _save(self):
        if self._read_only:
            return                                   # its button is disabled: a save would drop the model's parts
        if controller().is_live():
            self._set_status("A task is running -- wait for it to finish before saving.", error=True)
            return
        try:
            doc = self._validate()
        except Refusal as e:
            self._refusal(e)
            return
        if doc is None:
            return
        json_path = config.model_file(doc["name"])
        if doc["name"] != self._editing_name and json_path.exists():
            self._set_status(f"A model named '{doc['name']}' already exists -- edit it from Your own models "
                             "or pick another name.", error=True)
            return
        try:
            model_store.save_user_model(doc)
        except Exception as e:                       # noqa: BLE001 -- surface, keep the screen alive
            self._set_status(f"Save failed: {e}", error=True)
            return
        registry.load_user_models()                  # (re-)register; combos are refreshed by on_saved
        self._editing_name = doc["name"]
        self._set_status(f"Saved '{doc['name']}'. It is now in every model list.")
        if self._on_saved:
            self._on_saved(doc["name"])

    # ── edit / reset ─────────────────────────────────────────────────────────
    def load_existing(self, name: str) -> None:
        """Populate the form from a saved model (the list's 'Edit'). Renaming saves a copy.

        A model that uses a part the builder cannot show yet opens read-only, with the sentence
        ``model_store.builder_view`` gives: its fields are filled from the file as it stands, its parameters as the
        file lists them rather than detected from its equations (which name parts the form does not hold), and
        every input, Validate and Save are disabled, until ``reset`` or the opening of another model. The file
        is only read either way."""
        doc, reason = model_store.builder_view(config.model_file(name))
        self._set_read_only(False)
        self._editing_name = doc["name"]
        self.name_edit.setText(doc["name"])
        self.vars_edit.setText(", ".join(v["name"] for v in doc["variables"]))
        self._set_variables()
        for row, v in zip(self._var_rows, doc["variables"]):
            row.populate(v)
        for box, name, unit in ((self.x_scale, "x_scale", "nm"), (self.t_scale, "t_scale", "s")):
            # Each box's label names its unit, so a number in another one, in a read-only model, says its own.
            held = doc["rescale"][name]
            value = repr(float(held["value"]))
            box.setText(value if held["unit"] == unit else f"{value} {held['unit']}")
        if reason is not None:
            self._show_params(doc["params"])
            self._set_read_only(True)
            self._set_status(reason)
            return
        self._detect_params()
        for pname, row in self._param_fields.items():
            if pname in doc["params"]:
                # builder_view has already migrated an older file: each entry is {value, lo, hi, box}
                e = doc["params"][pname]
                row.set_spec(float(e["value"]), float(e["lo"]), float(e["hi"]), e["box"])
        self._set_status(f"Editing '{doc['name']}'. Renaming saves a copy under the new name.")

    def _set_read_only(self, on: bool) -> None:
        """Disable every input of the form, Validate and Save (``on``), or enable them again; the way back to the
        list stays."""
        self._read_only = on
        for widget in (self._definition, *self._var_rows, self._params_box, self._scales_box, self.btn_validate,
                       self.btn_save):
            widget.setEnabled(not on)

    def reset(self) -> None:
        """Blank the form (the list's 'Open model builder'), editable again after a read-only model."""
        self._set_read_only(False)
        self._editing_name = None
        self.name_edit.clear()
        self.vars_edit.clear()
        for row in self._var_rows:
            self._rows_host.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._var_rows = []
        self._clear_params()
        self._set_status("")

    def _refusal(self, exc: Refusal) -> None:
        """Show a refusal the way every other surface does: the yellow "Check your inputs" box with
        the core's neutral sentence and this front end's "where to fix it" under it.

        Through ``refusal_box.show_refusal`` rather than ``RunHost._refusal`` because this screen
        is a plain QWidget: a run host enrols in ``RunHost._instances``, and a run in any panel
        would then grey out the builder's own controls. It has no log pane either, so the status
        line is this screen's record of the sentence -- the same role the pane plays for a panel and
        the status line plays for Records.
        """
        self._set_status(f"{exc.message} {gui_fields.fix_sentence(exc.field)}".rstrip(), error=True)
        show_refusal(self, exc)

    def _set_status(self, text: str, error: bool = False) -> None:
        self.status.setText(("⚠ " if error else "") + text)
