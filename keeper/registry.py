"""Find a model or an eval suite from its config ``name``: the name is the module's name.

Train and eval never branch on a component's name. They hand it to this
module, which imports the module of that name and returns one function from
it. There is no table to register in: the folder layout is the registry::

    model.name: world_model  ->  keeper/models/world_model/  build(cfg) -> model
    suite.name: diagnostics  ->  keeper/suites/diagnostics.py  run(cfg, model, device) -> results dict

To add a model, add a package under keeper/models/ whose ``__init__.py``
exports ``build``; to add a suite, add a module under keeper/suites/ that
defines ``run``. Library-only packages like keeper/models/blocks/ omit
``build`` so they cannot be instantiated as runnable models.

Only the module that is asked for gets imported, so naming one component does
not pull in optional or heavy dependencies (such as HuggingFace or MuJoCo)
from others.
"""

from __future__ import annotations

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


def get_suite(name: str) -> Callable[..., dict]:
    """The ``run(cfg, model, device)`` of the eval suite named ``name`` (``cfg.suite.name``)."""
    return _load("keeper.suites", name, "run")
