"""Find a model, encoder, data source, or eval suite from its config ``name``: the name is the module's name.

Train, eval, caching, and dataset builders never branch on a component's name.
They hand it to this module, which imports the module of that name and returns
one function from it. There is no table to register in: the folder layout is
the registry::

    model.name:   world_model  ->  keeper/models/world_model/      build(cfg) -> model
    encoder.name: smolvlm      ->  keeper/encoders/smolvlm/        build(cfg) -> VLMEncoder
    data.name:    libero       ->  keeper/data/sources/libero/     build(cfg) -> EpisodeSource
    suite.name:   diagnostics  ->  keeper/suites/diagnostics.py    run(cfg, model, device) -> results dict

To add a model, add a package under keeper/models/ whose ``__init__.py``
exports ``build``; to add an encoder, add a package under keeper/encoders/
whose ``__init__.py`` exports ``build``; to add a dataset source, add a package
under keeper/data/sources/ whose ``__init__.py`` exports ``build``; to add a
suite, add a module under keeper/suites/ that defines ``run``. Library-only
modules/packages like keeper/models/blocks/ or keeper/encoders/base.py omit
``build`` so they cannot be instantiated as runnable components.

Only the module that is asked for gets imported, so naming one component does
not pull in optional or heavy dependencies (such as HuggingFace, HDF5, or
MuJoCo) from others.
"""

from __future__ import annotations

from collections.abc import Mapping
import importlib
from typing import Any, Callable


def _load(package: str, name: str, attr: str) -> Any:
    """``package.name``'s ``attr``, e.g. ("keeper.models", "world_model", "build") -> keeper.models.world_model.build.

    Raises ``KeyError`` when ``name`` is not a plain identifier, when there
    is no module ``package.name``, or when that module has no ``attr``. An
    import error from *inside* the module (a missing dependency, a typo in
    one of its imports) is raised as it is, so it is not mistaken for a
    missing component.
    """
    if not name.isidentifier():                     # "world_model.model" or "../x" must not reach other modules
        raise KeyError(f"{name!r} is not a valid component name (letters, digits and _ only)")
    module_name = f"{package}.{name}"               # e.g. keeper.models.world_model
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as e:
        if e.name not in (module_name, package):    # the module exists but one of its own imports failed
            raise
        raise KeyError(f"no {module_name}: is there a {module_name.replace('.', '/')} module or package?") from None
    if not hasattr(module, attr):                   # the module exists but does not follow the convention
        raise KeyError(f"{module_name} has no {attr}()")
    return getattr(module, attr)


def build_model(cfg: dict) -> Any:
    """Build the model named by ``cfg["name"]`` (the resolved ``model`` config group) with its ``build(cfg)``."""
    return _load("keeper.models", cfg["name"], "build")(cfg)


def build_policy(cfg: Any) -> Any:
    """Build the ``Policy`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.models.policies.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")
    if not isinstance(name, str) or not name:
        raise KeyError("policy config must specify a non-empty string 'name'")
    return _load("keeper.models.policies", name, "build")(cfg)


def build_value(cfg: Any) -> Any:
    """Build the ``ValueHead`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.models.values.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")
    if not isinstance(name, str) or not name:
        raise KeyError("value config must specify a non-empty string 'name'")
    return _load("keeper.models.values", name, "build")(cfg)


def build_encoder(cfg: Any) -> Any:
    """Build the ``VLMEncoder`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.encoders.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")
    if not isinstance(name, str) or not name:
        raise KeyError("encoder config must specify a non-empty string 'name'")
    return _load("keeper.encoders", name, "build")(cfg)


def build_data_source(cfg: Any) -> Any:
    """Build the ``EpisodeSource`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.data.sources.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")
    if not isinstance(name, str) or not name:
        raise KeyError("data config must specify a non-empty string 'name'")
    return _load("keeper.data.sources", name, "build")(cfg)


def get_data_source_hook(name: str, attr: str) -> Any:
    """Return an optional CLI/tooling hook ``attr`` from ``keeper.data.sources.<name>``."""
    return _load("keeper.data.sources", name, attr)


def get_env_hook(name: str, attr: str) -> Any:
    """Return a simulator factory/hook ``attr`` from ``keeper.envs.<name>``."""
    return _load("keeper.envs", name, attr)


def get_suite(name: str) -> Callable[..., dict]:
    """The ``run(cfg, model, device)`` of the eval suite named ``name`` (``cfg.suite.name``)."""
    return _load("keeper.suites", name, "run")
