"""Configuration keys for external increments. Never inspect arbitrary Python state."""

import enum
import sys
import types
from dataclasses import dataclass

import numpy as np


class Unverifiable(Exception):
    """The provider must supply an explicit configuration key."""


def _key(value, depth=0, *, option=False):
    """Freeze plain data or a provider's declared dependencies by value."""
    kind = type(value)
    if value is None or kind in (bool, int, str, bytes, complex):
        return kind, value
    if kind is float:
        if np.isnan(value):
            raise Unverifiable
        return kind, value
    if depth > 32 or isinstance(value, (type, types.ModuleType)):
        raise Unverifiable

    def child(item):
        return _key(item, depth + 1, option=option)

    if kind in (tuple, list):
        return kind, tuple(map(child, value))
    if kind in (set, frozenset):
        return kind, frozenset(map(child, value))
    if kind is dict:
        return kind, frozenset((child(k), child(v)) for k, v in value.items())
    hook = getattr(value, "configuration_fingerprint", None)
    if callable(hook):
        # Equivalent options may come from distinct instances. Replacing a
        # material callback also changes the code bound to a device kernel.
        return kind, None if option else id(value), child(hook())
    if option:
        raise Unverifiable
    if kind is types.MethodType:
        return kind, id(value.__func__), child(value.__self__)
    if kind is slice:
        return kind, child((value.start, value.stop, value.step))
    if kind is np.ndarray or isinstance(value, np.generic):
        if value.dtype.hasobject:
            raise Unverifiable
        # One immutable copy per installed model. Comparing contiguous bytes
        # preserves dtype, signed zeros and changes through writable aliases.
        return kind, value.shape, value.dtype, value.tobytes()
    if isinstance(value, enum.Enum):
        return kind, value.name, child(value.value)
    modular = sys.modules.get("simcoon.modular")
    if modular is not None and getattr(modular, kind.__name__, None) is kind:
        if kind is modular.ModularMaterial:
            # props is cached. Include the definitions from which it was built.
            return (
                kind,
                child(value.props),
                child(value.elasticity),
                child(value.mechanisms),
            )
        if kind.__module__ == modular.__name__ and hasattr(value, "__dict__"):
            return kind, child(vars(value))
    raise Unverifiable


def options_key(options):
    try:
        return _key(options, option=True)
    except Unverifiable:
        return None


def copy_options(value):
    """Copy plain containers without copying provider-owned handles."""
    kind = type(value)
    if kind is dict:
        return {k: copy_options(v) for k, v in value.items()}
    if kind in (list, tuple, set, frozenset):
        return kind(map(copy_options, value))
    return value


@dataclass
class NamedSolver:
    name: str
    key: tuple
    solver: object
    options: dict
    model: tuple | None = None

    def matches(self, name, key, model):
        return (
            self.name == name
            and self.key == key
            and self.model == model
            and self.key == options_key(self.options)
        )


# Only built-in Fedoo materials have a known boundary between setup and history.
_HISTORY = {
    "is_initialized",
    "_current_stress",
    "_current_plastic_strain",
    "_current_plasticity",
    "_current_tangent",
    "_has_trial",
    "_macro_start_snapshots",
    "_strain_bc",
    "_list_volume",
    "_owner",
    "_n_gp",
    "_material_assembly",
    "list_problem",
    "list_mesh",
    "list_assembly",
}


def material_key(law):
    if law is None or callable(getattr(law, "configuration_fingerprint", None)):
        return _key(law)
    cls = type(law)
    if (
        not cls.__module__.startswith("fedoo.constitutivelaw.")
        or getattr(sys.modules.get(cls.__module__), cls.__name__, None) is not cls
    ):
        raise Unverifiable
    values = {k: v for k, v in vars(law).items() if k not in _HISTORY}
    if values.get("umat") is not None and getattr(law, "uses_standard_umat", False):
        info = law.umat_backend_info
        values["umat"] = (
            id(law.umat),
            None if info is None else (info.name, info.standard_umats, info.devices),
        )
    return cls, id(law), _key(values)


def model_key(source, nlgeom, parameters):
    """Snapshot mesh, weak form and law setup, excluding evolving history."""

    def geometry(value):
        if value is None:
            value = nlgeom
        if isinstance(value, bool):
            return "UL" if value else False
        if isinstance(value, str) and value.upper() in ("UL", "TL"):
            return value.upper()
        return value

    def leaves(obj):
        return obj.iter_leaf() if hasattr(obj, "iter_leaf") else (obj,)

    def form_key(form):
        return (
            id(form),
            _key(geometry(getattr(form, "nlgeom", None))),
            _key(getattr(form, "incompressibility", None)),
            _key(getattr(form, "_corate", getattr(form, "corate", None))),
            _key(getattr(form, "convert_tangent", None)),
            material_key(getattr(form, "constitutivelaw", None)),
        )

    def attributes(obj, *names):
        return tuple(_key(getattr(obj, name, None)) for name in names)

    def assembly_key(leaf):
        mesh = getattr(leaf, "mesh", None)
        return (
            id(leaf),
            id(mesh),
            attributes(mesh, "elm_type", "nodes", "elements"),
            attributes(
                leaf,
                "elm_type",
                "n_elm_gp",
                "mesh_change",
                "mat_lumping",
                "_initial_statev_components",
            ),
            tuple(map(form_key, leaves(getattr(leaf, "weakform", None)))),
        )

    try:
        return (
            id(source),
            tuple(map(assembly_key, leaves(source))),
            _key(geometry(nlgeom)),
            _key(parameters["criterion"]),
            _key(parameters["norm_type"]),
        )
    except Unverifiable:
        return None
