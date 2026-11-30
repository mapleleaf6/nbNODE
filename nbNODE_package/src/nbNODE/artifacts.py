"""Persistence and metadata helpers shared by nbNODE workflows."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping
import uuid

import numpy as np
import torch


class Logger:
    """Mirror stdout to a process log while preserving terminal output."""

    def __init__(self, file_name: Path) -> None:
        self.terminal = sys.__stdout__
        self.log = open(file_name, "w", encoding="utf-8")

    def write(self, message: str) -> None:
        self.log.write(message)
        self.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.log.flush()

    def close(self) -> None:
        if not self.log.closed:
            self.log.close()
        sys.stdout = self.terminal


def setup_logging(path: Path, filename: str = "process.txt") -> Logger:
    path.mkdir(parents=True, exist_ok=True)
    logger = Logger(path / filename)
    sys.stdout = logger
    return logger


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_temporary_path(path: Path) -> Path:
    return path.with_name(
        f".{path.stem}.ranktmp.{os.getpid()}.{uuid.uuid4().hex}{path.suffix}"
    )


def atomic_torch_save(
    payload: Dict[str, Any],
    path: Path,
    *,
    temporary_policy: str = "suffix_tmp",
) -> None:
    """Atomically save a checkpoint using the caller's established temp policy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if temporary_policy == "suffix_tmp":
        temporary_path = path.with_suffix(path.suffix + ".tmp")
    elif temporary_policy == "unique_rank_tmp":
        temporary_path = unique_temporary_path(path)
    else:
        raise ValueError(f"Unknown temporary save policy: {temporary_policy!r}")
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_savez_compressed(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = unique_temporary_path(path)
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def values_match(actual: Any, expected: Any) -> bool:
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return set(actual) == set(expected) and all(
            values_match(actual[key], expected[key]) for key in expected
        )
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            values_match(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(actual, (float, np.floating)) or isinstance(
        expected, (float, np.floating)
    ):
        try:
            return bool(
                np.isclose(float(actual), float(expected), rtol=1e-10, atol=1e-12)
            )
        except (TypeError, ValueError):
            return False
    return bool(actual == expected)


def require_mapping(values: Mapping[str, Any], key: str, owner: Path) -> Mapping[str, Any]:
    result = values.get(key)
    if not isinstance(result, Mapping):
        raise TypeError(f"{owner} must contain mapping {key!r}")
    return result


def require_metadata_value(
    values: Mapping[str, Any],
    key: str,
    expected: Any,
    owner: Path,
    section: str,
) -> None:
    if key not in values:
        raise KeyError(f"{owner} is missing {section}[{key!r}]")
    if not values_match(values[key], expected):
        raise ValueError(
            f"{owner} has {section}[{key!r}]={values[key]!r}; expected {expected!r}"
        )
