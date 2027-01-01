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
    # Reject dotted paths or relative segments so config names can only address direct children of package.
    if not name.isidentifier():                                     # block "world_model.model" or "../x" from reaching other modules
        raise KeyError(f"{name!r} is not a valid component name (letters, digits and _ only)")  # fail loudly on invalid names
    module_name = f"{package}.{name}"                               # full import path, e.g. keeper.models.world_model

    # Dynamically import only the requested plugin so unused heavy dependencies (HF, HDF5, MuJoCo) stay unloaded.
    try:
        module = importlib.import_module(module_name)               # lazy-load the requested component package or module
    except ModuleNotFoundError as e:                                # distinguish missing plugin from a broken import inside it
        if e.name not in (module_name, package):                    # plugin module exists, but one of its own imports failed
            raise                                                   # re-raise the real dependency error instead of masking it
        raise KeyError(f"no {module_name}: is there a {module_name.replace('.', '/')} module or package?") from None  # hide importlib trace

    # Verify the module exposes the expected plugin entry point (library helpers like blocks/ omit build()).
    if not hasattr(module, attr):                                   # module exists but does not implement the plugin contract
        raise KeyError(f"{module_name} has no {attr}()")            # reject non-runnable helper modules cleanly
    return getattr(module, attr)                                    # return the factory or runner callable (e.g. build or run)


def build_model(cfg: dict) -> Any:
    """Build the model named by ``cfg["name"]`` (the resolved ``model`` config group) with its ``build(cfg)``."""
    return _load("keeper.models", cfg["name"], "build")(cfg)        # resolve keeper.models.<name>.build and instantiate the model


def build_policy(cfg: Any) -> Any:
    """Build the ``Policy`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.models.policies.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")  # accept either dict/DictConfig or dataclass
    if not isinstance(name, str) or not name:                       # fail loudly before dynamic import if name is missing or blank
        raise KeyError("policy config must specify a non-empty string 'name'")
    return _load("keeper.models.policies", name, "build")(cfg)      # resolve keeper.models.policies.<name>.build and instantiate


def build_value(cfg: Any) -> Any:
    """Build the ``ValueHead`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.models.values.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")  # accept either dict/DictConfig or dataclass
    if not isinstance(name, str) or not name:                       # fail loudly before dynamic import if name is missing or blank
        raise KeyError("value config must specify a non-empty string 'name'")
    return _load("keeper.models.values", name, "build")(cfg)        # resolve keeper.models.values.<name>.build and instantiate


def build_encoder(cfg: Any) -> Any:
    """Build the ``VLMEncoder`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.encoders.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")  # accept either dict/DictConfig or dataclass
    if not isinstance(name, str) or not name:                       # fail loudly before dynamic import if name is missing or blank
        raise KeyError("encoder config must specify a non-empty string 'name'")
    return _load("keeper.encoders", name, "build")(cfg)             # resolve keeper.encoders.<name>.build and instantiate


def build_data_source(cfg: Any) -> Any:
    """Build the ``EpisodeSource`` named by ``cfg["name"]`` (or ``cfg.name``) via ``keeper.data.sources.<name>.build(cfg)``."""
    name = cfg.get("name", "") if isinstance(cfg, Mapping) else getattr(cfg, "name", "")  # accept either dict/DictConfig or dataclass
    if not isinstance(name, str) or not name:                       # fail loudly before dynamic import if name is missing or blank
        raise KeyError("data config must specify a non-empty string 'name'")
    return _load("keeper.data.sources", name, "build")(cfg)         # resolve keeper.data.sources.<name>.build and instantiate


def get_data_source_hook(name: str, attr: str) -> Any:
    """Return an optional CLI/tooling hook ``attr`` from ``keeper.data.sources.<name>``."""
    return _load("keeper.data.sources", name, attr)                 # fetch source-specific helper (e.g. replay) without eager imports


def get_env_hook(name: str, attr: str) -> Any:
    """Return a simulator factory/hook ``attr`` from ``keeper.envs.<name>``."""
    return _load("keeper.envs", name, attr)                         # lazily load simulator code so MuJoCo/OpenGL stay out of CPU tests


def get_suite(name: str) -> Callable[..., dict]:
    """The ``run(cfg, model, device)`` of the eval suite named ``name`` (``cfg.suite.name``)."""
    return _load("keeper.suites", name, "run")                      # look up the suite module's run(cfg, model, device) entry point
