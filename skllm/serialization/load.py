from __future__ import annotations

import json
import os
import tarfile
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO, Any

import joblib
from fnnx.handlers._base import BaseHandler
from fnnx.runtime import Runtime

from skllm.config import resolve_base_url, resolve_credential, resolve_overrides
from skllm.serialization.schemas import decode_output, encode_input
from skllm.serialization.wrapper import (
    CONFIG_KEY,
    INPUT_CHANNEL,
    OUTPUT_CHANNEL,
    OVERRIDES_ATTRIBUTE,
)

__all__ = ["InferenceModel", "load"]

#: The methods a bundle may answer through, one of which it declares as its own.
TASK_METHODS = ("predict", "transform")

_VARIANT_CONFIG = "variant_config.json"
_EXTRA_FILES = "variant_artifacts/extra_files"


def load(
    path: str,
    *,
    handler: type[BaseHandler] | None = None,
    handler_config: Any = None,
) -> InferenceModel:
    """Loading executes the bundle's packaged code and unpickles its state — load
    only bundles you trust.
    """
    return InferenceModel(path, handler=handler, handler_config=handler_config)


class InferenceModel:
    def __init__(
        self,
        path: str,
        *,
        handler: type[BaseHandler] | None = None,
        handler_config: Any = None,
    ) -> None:
        self.path = path
        self._config = _bundle_config(path)
        self._runtime = Runtime(path, handler=handler, handler_config=handler_config)
        self.method: str = self._config["method"]
        setattr(self, self.method, self._infer)

    def unwrap(self) -> Any:
        """Unpickles the payload, so unwrap only
        bundles you trust.
        """
        return _read_payload(self.path, self._config["state_file"])

    def _infer(self, X: Any) -> Any:
        answer = self._runtime.compute(
            {INPUT_CHANNEL: encode_input(self._config["entry_kind"], X)},
            self._attributes(),
        )
        return decode_output(self._config["exit_kind"], answer[OUTPUT_CHANNEL])

    def _attributes(self) -> dict[str, Any]:
        """Only what the bundle declared is forwarded: a scope may carry
        credentials and overrides for estimators outside this bundle, which the
        estimator-agnostic in-memory layer would likewise pass over — and which
        the bundle would reject as undeclared.
        """
        attributes: dict[str, Any] = {}
        for entry in self._config["credentials"]:
            key = resolve_credential(
                entry["provider"],
                alias=entry.get("alias"),
                env_vars=entry.get("env_vars"),
                required=False,
            )
            if key:
                attributes[entry["attribute"]] = key
        for entry in self._config["base_urls"]:
            base_url = resolve_base_url(entry["provider"])
            if base_url:
                attributes[entry["attribute"]] = base_url
        if overrides := self._overrides():
            attributes[OVERRIDES_ATTRIBUTE] = overrides
        return attributes

    def _overrides(self) -> dict[str, Any]:
        if self._config["kind"] == "single":
            return resolve_overrides(self._config.get("alias"))
        return {
            alias: params
            for alias in self._config["aliases"]
            if (params := resolve_overrides(alias))
        }

    def __getattr__(self, name: str) -> Any:
        if name in TASK_METHODS:
            raise AttributeError(
                f"This bundle answers through {self._config['method']!r}, not {name!r}."
            )
        raise AttributeError(name)


def _bundle_config(path: str) -> dict[str, Any]:
    with _bundle_file(path, _VARIANT_CONFIG) as handle:
        variant_config = json.load(handle)
    config = (variant_config.get("extra_values") or {}).get(CONFIG_KEY)
    if not isinstance(config, dict):
        raise ValueError(
            f"{path} is an FNNX bundle, but not one scikit-llm wrote: it carries no "
            f"{CONFIG_KEY!r} configuration. Only bundles saved with skllm.save can be "
            "loaded here."
        )
    return config


def _read_payload(path: str, state_file: str) -> Any:
    with _bundle_file(path, f"{_EXTRA_FILES}/{state_file}") as handle:
        return joblib.load(handle)


@contextmanager
def _bundle_file(path: str, member: str) -> Iterator[IO[bytes]]:
    if os.path.isdir(path):
        with open(os.path.join(path, *member.split("/")), "rb") as handle:
            yield handle
        return

    with tarfile.open(path) as archive:
        try:
            extracted = archive.extractfile(member)
        except KeyError:
            extracted = None
        if extracted is None:
            raise FileNotFoundError(f"The bundle {path} holds no {member!r}.")
        with extracted:
            yield extracted
