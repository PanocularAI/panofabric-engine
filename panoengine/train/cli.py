"""The engine's command line: a torchtitan recipe, plus field flags.

Upstream torchtitan dropped its tyro CLI (#4908). A run is now a Python recipe,
``--module``/``--config``, plus ``--override`` for registered config swaps and a few
launch options. The control plane still chooses individual fields per run, and
it spells them as tyro did:

    --training.steps=100   --parallelism.tensor_parallel_degree 2   --lr=3e-4
    --fault_tolerance.enable   --fault_tolerance.no_enable

This loader keeps that wire format. A flag names a field path on the config the
recipe returns, and the field's type parses the value. An unknown path, a
section the preset leaves ``None``, or a value of the wrong type is an error.

Some recipe inputs cannot be set afterwards. Upstream recipes derive the model
config from ``parallelism`` and ``seq_len`` while they build it: the model copies
``enable_sequence_parallel`` and the context length. So a recipe parameter named
after a flag path receives that path's value, and the recipe is called with it:
``--parallelism.*`` reaches a ``parallelism`` parameter, ``--trainer.parallelism.*``
a ``trainer_parallelism`` one, ``--seq_len`` a ``seq_len`` one.

``--module models.llama3`` imports ``models.llama3.config_registry`` when that
module exists, and ``models.llama3`` itself otherwise.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import inspect
import json
import os
import sys
import types
import typing
from collections.abc import Iterator
from typing import Any, Literal

from torchtitan.config import ConfigLoader, Configurable
from torchtitan.config.override import OverrideConfig, parse_cli_imports
from torchtitan.observability.metrics import MLFlowLogger, WandBLogger

from panoengine.train.metrics import StdoutJsonLogger

__all__ = [
    "EngineConfigLoader",
    "apply_flags",
    "main",
    "parse_flags",
    "preset_flags",
    "presets",
]

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def parse_flags(argv: list[str]) -> list[tuple[str, str | None]]:
    """``(path, value)`` pairs; ``value`` is None for a bare ``--path``.

    ``--a.b=v`` and ``--a.b v`` both set ``a.b``; dashes in a path read as
    underscores, as tyro accepted both.
    """
    flags: list[tuple[str, str | None]] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if not token.startswith("--") or len(token) == 2:
            raise ValueError(
                f"unexpected argument {token!r}: flags look like --section.field=value"
            )
        key, eq, value = token[2:].partition("=")
        if not eq:
            value = None
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                value = argv[i + 1]
                i += 1
        flags.append((key.replace("-", "_"), value))
        i += 1
    return flags


def apply_flags(config: Any, flags: list[tuple[str, str | None]]) -> None:
    """Set each flag's field on ``config``, in order."""
    for path, value in flags:
        if path == "activation_checkpoint.mode":
            _set_activation_remat(config, value, path)
        else:
            _set(config, path, value)


def _set_activation_remat(config: Any, raw: str | None, path: str) -> None:
    """``--activation_checkpoint.mode``, torchtitan's spelling before activation
    remat, picks the remat policy: the control plane's planner writes it, and
    stored runs carry it."""
    from torchtitan.distributed.activation_remat import (
        DefaultActivationRematConfig,
        FullActivationRematConfig,
    )

    policies = {
        "none": None,
        "selective": DefaultActivationRematConfig,
        "full": FullActivationRematConfig,
    }
    if raw not in policies:
        raise ValueError(f"--{path}={raw}: one of {list(policies)}")
    _field_type(config, "activation_remat", path)
    policy = policies[raw]
    config.activation_remat = policy() if policy is not None else None


def _set(config: Any, path: str, raw: str | None) -> None:
    *sections, leaf = path.split(".")
    obj = config
    for depth, name in enumerate(sections):
        _field_type(obj, name, path)
        obj = getattr(obj, name)
        if obj is None:
            where = ".".join(sections[: depth + 1])
            raise ValueError(f"--{path}: this preset sets {where} to None")
    # tyro's spelling for a False bool: --section.no_field
    if leaf.startswith("no_") and raw is None and not _has_field(obj, leaf):
        if _field_type(obj, leaf[3:], path) is bool:
            setattr(obj, leaf[3:], False)
            return
    setattr(obj, leaf, _parse(_field_type(obj, leaf, path), raw, path))


def _has_field(obj: Any, name: str) -> bool:
    return dataclasses.is_dataclass(obj) and name in {
        f.name for f in dataclasses.fields(obj)
    }


def _field_type(obj: Any, name: str, path: str) -> Any:
    if not _has_field(obj, name):
        raise ValueError(f"--{path}: {type(obj).__qualname__} has no field {name!r}")
    return typing.get_type_hints(type(obj))[name]


def _parse(kind: Any, raw: str | None, path: str) -> Any:
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):
        if raw is not None and raw.lower() in ("none", "null") and type(None) in args:
            return None
        errors = []
        for option in (a for a in args if a is not type(None)):
            try:
                return _parse(option, raw, path)
            except ValueError as error:
                errors.append(str(error))
        raise ValueError("; ".join(errors))
    if kind is bool:
        if raw is None or raw.lower() in _TRUE:
            return True
        if raw.lower() in _FALSE:
            return False
        raise ValueError(f"--{path}={raw}: not a bool")
    if raw is None:
        raise ValueError(f"--{path} needs a value")
    if origin is Literal:
        for option in args:
            if str(option) == raw:
                return option
        raise ValueError(f"--{path}={raw}: one of {list(args)}")
    if kind in (int, float, str):
        try:
            return kind(raw)
        except ValueError:
            raise ValueError(f"--{path}={raw}: not a {kind.__name__}") from None
    if origin in (list, tuple):
        items = json.loads(raw) if raw.startswith("[") else raw.split(",")
        element = args[0] if args else str
        values = [_parse(element, str(item), path) for item in items if item != ""]
        return values if origin is list else tuple(values)
    raise ValueError(f"--{path}: a {kind} field can't be set from the command line")


def _registry(module: str) -> str:
    """The engine's ``<package>.config_registry``, or ``module`` itself."""
    try:
        spec = importlib.util.find_spec(f"{module}.config_registry")
    except ModuleNotFoundError:
        return module  # ConfigLoader reports the missing module
    return spec.name if spec is not None else module


def _get(config: Any, path: str) -> Any:
    for name in path.split("."):
        config = getattr(config, name)
    return config


def _config_fn(module: str, name: str):
    """``module.name``; a missing module reports as ``ConfigLoader`` does, and an
    ``ImportError`` raised inside the module propagates as itself."""
    try:
        imported = importlib.import_module(module)
    except ImportError as error:
        if error.name is None or not (
            error.name == module or module.startswith(f"{error.name}.")
        ):
            raise
        raise ImportError(f"Cannot import config module {module!r}.") from error
    fn = getattr(imported, name, None)
    if not callable(fn):
        raise ValueError(f"Config function {name!r} not found in {module}.")
    return fn


def _build(module: str, name: str, flags: list[tuple[str, str | None]]):
    """The recipe's config, called with whatever recipe inputs the flags set.

    A scalar input (``--seq_len``, ``--hf_model``) is passed as is. An object
    input (``--parallelism.*``) starts from the recipe's own default object, so
    the recipe is called once without it to get that default.

    Returns the config and the flags left to apply to it.
    """
    fn = _config_fn(module, name)
    params = inspect.signature(fn).parameters
    scalars: dict[str, Any] = {}
    objects: dict[str, list[tuple[str, str | None]]] = {}
    rest = []
    for path, raw in flags:
        prefixes = [".".join(path.split(".")[: n + 1]) for n in range(path.count(".") + 1)]
        target = next((p for p in prefixes if p.replace(".", "_") in params), None)
        if target is None:
            rest.append((path, raw))
        elif target == path:
            param = path.replace(".", "_")
            scalars[param] = _parse(typing.get_type_hints(fn).get(param, str), raw, path)
        else:
            objects.setdefault(target, []).append((path[len(target) + 1 :], raw))
            rest.append((path, raw))  # also set on the result, in case the recipe copies
    kwargs = dict(scalars)
    if objects:
        defaults = fn(**scalars)
        for target, sub_flags in objects.items():
            obj = copy.deepcopy(_get(defaults, target))
            apply_flags(obj, sub_flags)
            kwargs[target.replace(".", "_")] = obj
    config = fn(**kwargs)
    if not isinstance(config, Configurable.Config):
        raise TypeError(
            f"{module}.{name} must return Configurable.Config, "
            f"got {type(config).__qualname__}."
        )
    return config, rest


class EngineConfigLoader(ConfigLoader):
    """``ConfigLoader`` that also takes field flags (see the module docstring)."""

    def load(self, args: list[str] | None = None) -> Configurable.Config:
        parser = self._parser()
        parser.allow_abbrev = False
        namespace, unknown = parser.parse_known_args(
            sys.argv[1:] if args is None else args
        )
        module = _registry(namespace.module)
        config, flags = _build(module, namespace.config, parse_flags(unknown))
        apply_flags(config, flags)

        if namespace.override:
            override = getattr(config, "override", None)
            if not isinstance(override, OverrideConfig):
                raise ValueError(
                    "--override requires a recipe whose top-level config has an "
                    f"`override` field; {type(config).__qualname__} has none."
                )
            override.imports.extend(parse_cli_imports(namespace.override))

        _add_metric_loggers(config)
        self._apply_launch_options(config, namespace)
        self._validate_assets_path(config)
        config.__post_init__()
        if namespace.print_config:
            from torchtitan.config.utils import format_config

            print(format_config(config))
            raise SystemExit(0)
        return config


# The experiment trackers a run sends its metrics to, named in PF_METRICS_TRACKERS
# (comma-separated) by the control plane for a run that asks. Only that variable
# turns a logger on: WANDB_* and MLFLOW_* variables, which a user's env or a node's
# profile may already export, carry each logger's settings (team, experiment, run
# name, group, tags, credentials) and nothing more.
_TRACKERS_ENV = "PF_METRICS_TRACKERS"
_TRACKERS = {"wandb": WandBLogger.Config, "mlflow": MLFlowLogger.Config}


def _trackers_asked() -> list[type]:
    names = [n.strip() for n in os.environ.get(_TRACKERS_ENV, "").split(",") if n.strip()]
    unknown = sorted(set(names) - _TRACKERS.keys())
    if unknown:
        raise ValueError(
            f"{_TRACKERS_ENV} names unknown trackers {unknown}; "
            f"known: {', '.join(_TRACKERS)}"
        )
    return [_TRACKERS[name] for name in names]


def _add_metric_loggers(config: Any) -> None:
    """Every run prints its metrics as ``PFMETRICS`` lines, which the control
    plane reads from stdout, and sends them to each tracker PF_METRICS_TRACKERS
    names. Pretraining and RL configs both carry ``metrics.loggers``."""
    loggers = getattr(getattr(config, "metrics", None), "loggers", None)
    if loggers is None:
        return
    for kind in (StdoutJsonLogger.Config, *_trackers_asked()):
        if not any(isinstance(c, kind) for c in loggers):
            loggers.append(kind())


def presets(module: str) -> list[str]:
    """The presets in ``module``'s config registry: its own public functions
    that need no arguments."""
    registry = _registry(module)
    imported = importlib.import_module(registry)
    return sorted(
        name
        for name, fn in inspect.getmembers(imported, inspect.isfunction)
        if not name.startswith("_")
        and fn.__module__ == registry
        and not any(
            p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            for p in inspect.signature(fn).parameters.values()
        )
    )


def preset_flags(
    module: str, name: str, inputs: list[tuple[str, str | None]] | None = None
) -> list[str]:
    """Every flag this loader takes for preset ``name`` of ``module``: the
    launch options, the recipe's parameters, and each field path of the
    config the recipe builds (a section's own path too, which takes ``none``).
    ``activation_remat.*`` stands for the fields of whichever policy
    ``--activation_checkpoint.mode`` picks.

    A caller that cannot import the engine checks flags against this list.
    ``inputs`` are flags the build itself needs, such as ``--hf_model`` for a
    preset that reads its model from an HF repo.
    """
    registry = _registry(module)
    params = inspect.signature(_config_fn(registry, name)).parameters.values()
    config, _ = _build(registry, name, inputs or [])
    flags = {
        *(
            option[2:]
            for action in EngineConfigLoader._parser()._actions
            for option in action.option_strings
            if option.startswith("--")
        ),
        *(p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)),
        *_field_paths(config),
    }
    if _has_field(config, "activation_remat"):
        flags |= {"activation_checkpoint.mode", "activation_remat.*"}
    return sorted(flags)


def _field_paths(obj: Any, prefix: str = "") -> Iterator[str]:
    for field in dataclasses.fields(obj):
        value = getattr(obj, field.name)
        yield prefix + field.name
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            yield from _field_paths(value, f"{prefix}{field.name}.")


def main() -> None:
    """``torchtitan.train``'s entry point, with this loader."""
    import torchtitan.train

    torchtitan.train.ConfigLoader = EngineConfigLoader
    torchtitan.train.main()


if __name__ == "__main__":
    main()
