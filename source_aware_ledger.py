#!/usr/bin/env python3
"""Freeze and verify the source-aware molecular-glue training schedule.

This file is intentionally independent of AnewOmni and PyTorch.  It turns
three content-bound source pools (real ``R``, calibrated pseudo ``P``, and an
honestly named ``old`` proxy/rehearsal pool) into one immutable batch ledger.

The schedule is a *continuous* p0.25 -> p20 trajectory, not 23 independent
samplings.  Core-real examples occur exactly once inside every complete real
pass.  Pseudo and old examples are never reused anywhere in a run.  ``RR`` is
the only repeating filler and every RR occurrence says so explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import types
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml


INPUT_SCHEMA = "anewomni.mg.source_aware_training_input.v1"
LEDGER_SCHEMA = "anewomni.mg.source_aware_frozen_batches.v1"
OLD_ALIGNMENT_SCHEMA = "anewomni.mg.old_projection_source_alignment.v1"
FORMAL_LAUNCH_RECEIPT_SCHEMA = "anewomni.mg.formal_launch_receipt.v3"
FORMAL_LAUNCH_BINDING_SCHEMA = "anewomni.mg.formal_launch_binding.v3"
RUNTIME_SEAL_SCHEMA = "anewomni.mg.runtime_tree_seal.v1"
V4_RECONSTRUCTION_SCHEMA = "anewomni.mg.v4_runtime_reconstruction.v1"
V4_SOURCE_DERIVATION_SCHEMA = "anewomni.mg.v4_source_derivation.v1"
V4_UPSTREAM_LOCK_SCHEMA = "anewomni.mg.authoritative_upstream_lock.v1"
V4_UPSTREAM_LOCK_SHA256 = (
    "05e443715b86ad65c36b0cca0c4ecaaa94cf059f1f3656bd17a9dbfaaa265fca"
)
V4_UPSTREAM_MANIFEST_SHA256 = (
    "11f27c87944d11cac5e31341849a62ca2d331c5a3b95259feb812c643b41d86e"
)
V4_OFFICIAL_REPOSITORY = "https://github.com/bytedance/AnewOmni.git"
V4_OFFICIAL_TAG = "v1.0.1"
V4_OFFICIAL_COMMIT = "926e99818ea18cf9d9b2064ce0319fe691b7a1f1"
V4_OFFICIAL_TREE = "0632020be3cba43285fb210f94c80123b9fffef6"
EXECUTION_PREFLIGHT_RECEIPT_SCHEMA = (
    "anewomni.molecular_glue.static_preflight_receipt.v1"
)
OLD_FINAL_GATE_SCHEMA = "anewomni.molecular_glue.old_proxy_final_gate.v1"
OLD_PRODUCTION_GROUP_PROFILE_SCHEMA = (
    "anewomni.molecular_glue.old_proxy_production_group_profile.v1"
)
OLD_PRODUCTION_GROUP_PROFILE_SHA256 = (
    "a103f4aebabf346d528552753220eef32863731520b654814383e863f6407166"
)
STAGE_RUNTIME_CLASSES = {
    "vae": {
        "model_class": "CondIterAutoEncoderEdge",
        "trainer_class": "IterAETrainer",
    },
    "ldm": {
        "model_class": "LDMMolDesignClean",
        "trainer_class": "LDMTrainer",
    },
}
RUNTIME_CODE_ROLES = (
    "train_entrypoint",
    "trainer_base",
    "stage_trainer",
    "model_class_module",
    "models_package_init",
    "utils_register",
    "data_package_init",
    "molecule_dataset",
    "mmap_dataset",
    "peptide_dataset",
    "file_loader",
    "collate_module",
    "source_aware_frozen",
    "dataset_wrapper",
    "source_aware_ledger",
)
BASE_SOURCE_RUNTIME_PATHS = {
    "train_entrypoint": "train.py",
    "trainer_base": "trainer/abs_trainer.py",
    "models_package_init": "models/__init__.py",
    "utils_register": "utils/register.py",
    "data_package_init": "data/__init__.py",
    "molecule_dataset": "data/molecule.py",
    "mmap_dataset": "data/mmap_dataset.py",
    "peptide_dataset": "data/peptide.py",
    "file_loader": "data/file_loader.py",
    "collate_module": "data/base.py",
    "dataset_wrapper": "data/dataset_wrapper.py",
}
STAGE_BASE_SOURCE_PATHS = {
    "vae": {
        "stage_trainer": "trainer/iterae_trainer.py",
        "model_class_module": "models/IterVAE/model_edge.py",
    },
    "ldm": {
        "stage_trainer": "trainer/ldm_trainer.py",
        "model_class_module": "models/LDM/ldm_clean.py",
    },
}
ATTEMPT_CLAIM_FILENAME = "formal_attempt_claim.json"
ALGORITHM = "mg_continuous_pass_ledger"
ALGORITHM_VERSION = 1
SEED = 0
SOURCE_DATASETS = ("R", "P", "old")
EXPOSURE_SOURCES = ("R_core", "RR", "P", "old")
POINTS: tuple[tuple[str, Fraction], ...] = (
    ("p0.25", Fraction(1, 4)),
    ("p0.5", Fraction(1, 2)),
    ("p0.75", Fraction(3, 4)),
    *((f"p{i}", Fraction(i, 1)) for i in range(1, 21)),
)
SHA256_CHARS = frozenset("0123456789abcdef")
FORMAL_SENSITIVE_FLAGS = (
    "--config",
    "--seed",
    "--formal-launch-binding",
    "--expected-formal-launch-binding-sha256",
    "--expected-formal-argv-sha256",
)
PROPERTY_SIDECAR_POLICY = "forbid_mmap_property_sidecars_v1"


class LedgerError(ValueError):
    """A frozen schedule cannot be created or trusted."""


def canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LedgerError(f"not canonical-JSON compatible: {exc}") from exc


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_regular_file_once(path_value: str | os.PathLike[str], field: str) -> tuple[Path, bytes]:
    """Read a trust-bearing file through one no-follow descriptor.

    The returned bytes are the bytes callers must both hash and parse/compile.
    Comparing the descriptor inode with the path before and after the read also
    rejects path replacement during the operation.  This is deliberately used
    for small control-plane files; large mmap payloads retain streaming hashes.
    """

    path = Path(path_value)
    if not path.is_absolute():
        raise LedgerError(f"{field} must be absolute")
    try:
        before = os.lstat(path)
    except OSError as exc:
        raise LedgerError(f"cannot lstat {field}: {path}: {exc}") from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise LedgerError(f"{field} must be a regular non-symlink file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise LedgerError(f"cannot securely open {field}: {path}: {exc}") from exc
    try:
        opened_before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened_before.st_mode)
            or (opened_before.st_dev, opened_before.st_ino)
            != (before.st_dev, before.st_ino)
        ):
            raise LedgerError(f"{field} changed while it was opened: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        opened_after = os.fstat(descriptor)
        if (
            (opened_before.st_dev, opened_before.st_ino, opened_before.st_size,
             opened_before.st_mtime_ns)
            != (opened_after.st_dev, opened_after.st_ino, opened_after.st_size,
                opened_after.st_mtime_ns)
        ):
            raise LedgerError(f"{field} changed while it was read: {path}")
        try:
            after = os.lstat(path)
        except OSError as exc:
            raise LedgerError(f"{field} path disappeared after read: {path}") from exc
        if (after.st_dev, after.st_ino) != (opened_after.st_dev, opened_after.st_ino):
            raise LedgerError(f"{field} path was replaced during read: {path}")
        payload = b"".join(chunks)
        if len(payload) != opened_after.st_size:
            raise LedgerError(f"{field} byte count changed during read: {path}")
    finally:
        os.close(descriptor)
    return path.resolve(strict=True), payload


def sha256_lines(lines: Iterable[str]) -> str:
    return hashlib.sha256(
        "".join(f"{line}\n" for line in lines).encode("utf-8")
    ).hexdigest()


def _strict_int(value: Any, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LedgerError(f"{field} must be an integer >= {minimum}")
    return value


def _exact_keys(value: Mapping[str, Any], expected: Iterable[str], field: str) -> None:
    expected_set = set(expected)
    actual = set(value)
    if actual != expected_set:
        raise LedgerError(
            f"{field} keys mismatch: missing={sorted(expected_set - actual)}, "
            f"extra={sorted(actual - expected_set)}"
        )


def _is_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and set(value).issubset(SHA256_CHARS)
    )


def _fraction(value: Any, field: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise LedgerError(f"{field} must be an integer or exact ratio string")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise LedgerError(f"invalid ratio for {field}: {value!r}") from exc
    if result < 0:
        raise LedgerError(f"{field} must be non-negative")
    return result


def _ceil(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def _regular_absolute_file(path_value: Any, field: str) -> Path:
    if not isinstance(path_value, str):
        raise LedgerError(f"{field} must be a string path")
    path = Path(path_value)
    if not path.is_absolute():
        raise LedgerError(f"{field} must be absolute")
    if path.is_symlink():
        raise LedgerError(f"{field} must not be a symlink")
    try:
        mode = path.stat().st_mode
    except OSError as exc:
        raise LedgerError(f"cannot stat {field}: {path}: {exc}") from exc
    if not stat.S_ISREG(mode):
        raise LedgerError(f"{field} is not a regular file: {path}")
    return path.resolve()


def index_key(sample_id: str, start: int, end: int) -> str:
    return f"{sample_id}@{start}:{end}"


def forbidden_property_sidecar_identity(
    index_path: str | Path,
    *,
    verify_absence: bool = True,
) -> dict[str, Any]:
    """Bind the absence of the sidecars that ``MMAPDataset`` auto-loads.

    AnewOmni derives these names with string replacement and silently prefers
    them over the inline JSON in ``index.txt`` when both exist.  Formal runs do
    not use that alternate representation, so either candidate existing is a
    hard error rather than an unbound input.
    """

    index = Path(index_path)
    if not index.is_absolute() or index.suffix != ".txt":
        raise LedgerError("formal MoleculeDataset index must be an absolute .txt path")
    index_text = str(index)
    candidates = {
        "npy_path": index_text.replace(".txt", ".npy"),
        "prop_path": index_text.replace(".txt", ".prop"),
    }
    if len(set(candidates.values())) != 2:
        raise LedgerError("formal property sidecar paths are not distinct")
    if verify_absence:
        present = [path for path in candidates.values() if os.path.lexists(path)]
        if present:
            raise LedgerError(
                "formal MoleculeDataset forbids auto-loaded property sidecars: "
                f"{present}"
            )
    return {
        "policy": PROPERTY_SIDECAR_POLICY,
        **candidates,
        "required_state": "both_absent_before_dataset_construction",
    }


def verify_forbidden_property_sidecars(
    index_path: str | Path,
    identity: Mapping[str, Any],
    *,
    verify_absence: bool = True,
) -> dict[str, Any]:
    expected = forbidden_property_sidecar_identity(
        index_path, verify_absence=verify_absence
    )
    if not isinstance(identity, Mapping) or dict(identity) != expected:
        raise LedgerError("formal property-sidecar absence identity differs")
    return expected


def freeze_mmap_source(
    data_path: Path, index_path: Path, *, allow_unused_empty: bool = False
) -> dict[str, Any]:
    """Build an exact source binding directly from an AnewOmni index.txt.

    Only fields actually used by ``MoleculeDataset.get_len`` are accepted as
    weights.  The index order is retained because it is part of the binding.
    Subset indexes may contain gaps in data offsets, but ranges must be valid.
    """

    data_path = _regular_absolute_file(str(data_path), "data_path")
    index_path = _regular_absolute_file(str(index_path), "index_path")
    data_size = data_path.stat().st_size
    samples: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_keys: set[str] = set()
    previous_end = -1
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise LedgerError(f"cannot read AnewOmni index {index_path}: {exc}") from exc
    if not lines:
        if not allow_unused_empty:
            raise LedgerError(f"AnewOmni index is empty: {index_path}")
        if data_size != 0 or index_path.stat().st_size != 0:
            raise LedgerError(
                "an explicit unused source requires zero-byte data.bin and index.txt"
            )
    for line_number, line in enumerate(lines, 1):
        fields = line.split("\t", 3)
        if len(fields) != 4:
            raise LedgerError(f"index row {line_number} must have four TSV fields")
        sample_id = fields[0]
        if not sample_id or sample_id != sample_id.strip() or any(
            char in sample_id for char in "\t\r\n"
        ):
            raise LedgerError(f"invalid sample ID at index row {line_number}")
        if sample_id in seen_ids:
            raise LedgerError(f"duplicate sample ID {sample_id!r} at index row {line_number}")
        seen_ids.add(sample_id)
        try:
            start, end = int(fields[1]), int(fields[2])
        except ValueError as exc:
            raise LedgerError(f"non-integer offsets at index row {line_number}") from exc
        if start < 0 or end <= start or end > data_size:
            raise LedgerError(
                f"invalid data range [{start}, {end}) at index row {line_number}; "
                f"data bytes={data_size}"
            )
        if start < previous_end:
            raise LedgerError("index ranges must be ordered and non-overlapping")
        previous_end = end
        try:
            properties = json.loads(fields[3])
        except json.JSONDecodeError as exc:
            raise LedgerError(f"invalid properties JSON at index row {line_number}") from exc
        if not isinstance(properties, dict):
            raise LedgerError(f"properties at index row {line_number} are not an object")
        required = (
            "pocket_num_atoms",
            "ligand_num_atoms",
            "pocket_num_blocks",
            "ligand_num_blocks",
        )
        values = {
            name: _strict_int(properties.get(name), f"row {line_number}.{name}")
            for name in required
        }
        modeled_atoms = values["pocket_num_atoms"] + values["ligand_num_atoms"]
        modeled_blocks = values["pocket_num_blocks"] + values["ligand_num_blocks"]
        if modeled_atoms <= 0 or modeled_blocks <= 0:
            raise LedgerError(f"index row {line_number} has zero modeled size")
        key = index_key(sample_id, start, end)
        if key in seen_keys:
            raise LedgerError(f"duplicate index key at row {line_number}: {key}")
        seen_keys.add(key)
        samples.append(
            {
                "sample_id": sample_id,
                "index_key": key,
                "modeled_atoms": modeled_atoms,
                "modeled_blocks": modeled_blocks,
            }
        )
    binding = {
        "data_path": str(data_path),
        "index_path": str(index_path),
        "data_sha256": sha256_file(data_path),
        "index_sha256": sha256_file(index_path),
        "sample_count": len(samples),
        "ordered_index_keys_sha256": sha256_lines(
            sample["index_key"] for sample in samples
        ),
        "ordered_sample_metadata_sha256": canonical_sha256(samples),
        "property_sidecars": forbidden_property_sidecar_identity(index_path),
        "samples": samples,
    }
    return binding


def _sha256_range(path: Path, start: int, end: int) -> str:
    digest = hashlib.sha256()
    remaining = end - start
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining:
            chunk = handle.read(min(1024 * 1024, remaining))
            if not chunk:
                raise LedgerError(f"short payload read: {path}:{start}:{end}")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def _normalize_old_alignment(
    value: Any,
    samples: Sequence[Mapping[str, Any]],
    *,
    data_path: Path,
    index_path: Path,
    verify_files: bool,
) -> dict[str, Any]:
    field = "sources.old.old_manifest_alignment"
    if not isinstance(value, dict):
        raise LedgerError(f"{field} must be an object")
    _exact_keys(
        value,
        {
            "schema",
            "manifest_schema",
            "manifest_payload_sha256",
            "selection_policy_amendment_payload_sha256",
            "composite_receipt_payload_sha256",
            "sample_count",
            "ordered_sample_ref_ids",
            "rows",
            "payload_sha256",
        },
        field,
    )
    if value["schema"] != OLD_ALIGNMENT_SCHEMA:
        raise LedgerError(f"{field}.schema must be {OLD_ALIGNMENT_SCHEMA}")
    for sha_field in (
        "manifest_payload_sha256",
        "selection_policy_amendment_payload_sha256",
        "composite_receipt_payload_sha256",
        "payload_sha256",
    ):
        if not _is_sha(value[sha_field]):
            raise LedgerError(f"{field}.{sha_field} is malformed")
    manifest_schema = value["manifest_schema"]
    if not isinstance(manifest_schema, str) or not manifest_schema:
        raise LedgerError(f"{field}.manifest_schema is invalid")
    refs = value["ordered_sample_ref_ids"]
    rows = value["rows"]
    if not isinstance(refs, list) or not isinstance(rows, list):
        raise LedgerError(f"{field} refs/rows must be lists")
    if (
        _strict_int(value["sample_count"], f"{field}.sample_count") != len(samples)
        or len(refs) != len(samples)
        or len(rows) != len(samples)
    ):
        raise LedgerError(f"{field} must bind every old source row, no more/no less")
    if len(refs) != len(set(refs)) or any(
        not isinstance(ref, str) or not ref.startswith("oldref:") for ref in refs
    ):
        raise LedgerError(f"{field}.ordered_sample_ref_ids are invalid/non-unique")

    materialized_lines: list[bytes] = []
    if verify_files:
        materialized_lines = index_path.read_bytes().splitlines()
        if len(materialized_lines) != len(samples):
            raise LedgerError(f"{field} materialized index row count changed")
    normalized_rows: list[dict[str, Any]] = []
    origin_index_cache: dict[Path, tuple[str, list[bytes]]] = {}
    seen_origin_slices: set[tuple[str, int, int]] = set()
    row_keys = {
        "ledger_sample_id",
        "ledger_index_key",
        "sample_ref_id",
        "dataset_class",
        "modality",
        "materialized_index_line_number",
        "materialized_offset_start",
        "materialized_offset_end",
        "payload_sha256",
        "properties_sha256",
        "origin_data_path",
        "origin_data_bytes",
        "origin_index_path",
        "origin_index_sha256",
        "origin_index_line_number",
        "origin_offset_start",
        "origin_offset_end",
    }
    for position, (sample, ref, row) in enumerate(zip(samples, refs, rows), start=1):
        row_field = f"{field}.rows[{position - 1}]"
        if not isinstance(row, dict):
            raise LedgerError(f"{row_field} must be an object")
        _exact_keys(row, row_keys, row_field)
        if (
            row["ledger_sample_id"] != sample["sample_id"]
            or row["ledger_index_key"] != sample["index_key"]
            or row["sample_ref_id"] != ref
            or row["ledger_sample_id"] != ref
        ):
            raise LedgerError(f"{row_field} does not bind ledger row to oldref")
        if (
            row["dataset_class"] != "MoleculeDataset"
            or row["modality"] != "small_molecule"
        ):
            raise LedgerError(
                f"{row_field} is outside the supported small-molecule rehearsal scope"
            )
        for sha_field in ("payload_sha256", "properties_sha256", "origin_index_sha256"):
            if not _is_sha(row[sha_field]):
                raise LedgerError(f"{row_field}.{sha_field} is malformed")
        materialized_line = _strict_int(
            row["materialized_index_line_number"],
            f"{row_field}.materialized_index_line_number",
            1,
        )
        materialized_start = _strict_int(
            row["materialized_offset_start"],
            f"{row_field}.materialized_offset_start",
        )
        materialized_end = _strict_int(
            row["materialized_offset_end"],
            f"{row_field}.materialized_offset_end",
            1,
        )
        if materialized_line != position or materialized_end <= materialized_start:
            raise LedgerError(f"{row_field} materialized line/range is invalid")
        if sample["index_key"] != index_key(
            sample["sample_id"], materialized_start, materialized_end
        ):
            raise LedgerError(f"{row_field} materialized range differs from index_key")

        origin_data_path = Path(row["origin_data_path"])
        origin_index_path = Path(row["origin_index_path"])
        if not origin_data_path.is_absolute() or not origin_index_path.is_absolute():
            raise LedgerError(f"{row_field} origin paths must be absolute")
        origin_data_bytes = _strict_int(
            row["origin_data_bytes"], f"{row_field}.origin_data_bytes", 1
        )
        origin_line = _strict_int(
            row["origin_index_line_number"],
            f"{row_field}.origin_index_line_number",
            1,
        )
        origin_start = _strict_int(
            row["origin_offset_start"], f"{row_field}.origin_offset_start"
        )
        origin_end = _strict_int(
            row["origin_offset_end"], f"{row_field}.origin_offset_end", 1
        )
        if origin_end <= origin_start or origin_end > origin_data_bytes:
            raise LedgerError(f"{row_field} origin range is invalid")
        origin_identity = (str(origin_data_path), origin_start, origin_end)
        if origin_identity in seen_origin_slices:
            raise LedgerError(f"{field} repeats an origin physical slice")
        seen_origin_slices.add(origin_identity)

        if verify_files:
            origin_data_path = _regular_absolute_file(
                str(origin_data_path), f"{row_field}.origin_data_path"
            )
            origin_index_path = _regular_absolute_file(
                str(origin_index_path), f"{row_field}.origin_index_path"
            )
            if origin_data_path.stat().st_size != origin_data_bytes:
                raise LedgerError(f"{row_field} origin data byte count changed")
            if origin_index_path not in origin_index_cache:
                origin_index_cache[origin_index_path] = (
                    sha256_file(origin_index_path),
                    origin_index_path.read_bytes().splitlines(),
                )
            origin_index_sha, origin_lines = origin_index_cache[origin_index_path]
            if origin_index_sha != row["origin_index_sha256"]:
                raise LedgerError(f"{row_field} origin index SHA changed")
            if origin_line > len(origin_lines):
                raise LedgerError(f"{row_field} origin index line is absent")
            origin_fields = origin_lines[origin_line - 1].split(b"\t", 3)
            if len(origin_fields) != 4:
                raise LedgerError(f"{row_field} origin index row is malformed")
            try:
                source_start = int(origin_fields[1])
                source_end = int(origin_fields[2])
            except ValueError as exc:
                raise LedgerError(f"{row_field} origin offsets are malformed") from exc
            if (
                source_start != origin_start
                or source_end != origin_end
                or hashlib.sha256(origin_fields[3]).hexdigest()
                != row["properties_sha256"]
                or _sha256_range(origin_data_path, origin_start, origin_end)
                != row["payload_sha256"]
            ):
                raise LedgerError(f"{row_field} origin physical slice changed")

            materialized_fields = materialized_lines[position - 1].split(b"\t", 3)
            if len(materialized_fields) != 4:
                raise LedgerError(f"{row_field} materialized index row is malformed")
            try:
                materialized_id = materialized_fields[0].decode("utf-8")
                materialized_row_start = int(materialized_fields[1])
                materialized_row_end = int(materialized_fields[2])
            except (UnicodeDecodeError, ValueError) as exc:
                raise LedgerError(f"{row_field} materialized row cannot be parsed") from exc
            if (
                materialized_id != ref
                or materialized_row_start != materialized_start
                or materialized_row_end != materialized_end
                or hashlib.sha256(materialized_fields[3]).hexdigest()
                != row["properties_sha256"]
                or _sha256_range(data_path, materialized_start, materialized_end)
                != row["payload_sha256"]
            ):
                raise LedgerError(
                    f"{row_field} composite payload/properties differ from manifest origin"
                )
        normalized_rows.append(dict(row))

    if [row["sample_ref_id"] for row in normalized_rows] != refs:
        raise LedgerError(f"{field} row order differs from ordered oldrefs")
    normalized = {
        "schema": OLD_ALIGNMENT_SCHEMA,
        "manifest_schema": manifest_schema,
        "manifest_payload_sha256": value["manifest_payload_sha256"],
        "selection_policy_amendment_payload_sha256": value[
            "selection_policy_amendment_payload_sha256"
        ],
        "composite_receipt_payload_sha256": value[
            "composite_receipt_payload_sha256"
        ],
        "sample_count": len(normalized_rows),
        "ordered_sample_ref_ids": list(refs),
        "rows": normalized_rows,
    }
    if canonical_sha256(normalized) != value["payload_sha256"]:
        raise LedgerError(f"{field}.payload_sha256 mismatch")
    normalized["payload_sha256"] = value["payload_sha256"]
    return normalized


def _normalize_source(
    source: Any,
    name: str,
    *,
    verify_files: bool,
) -> dict[str, Any]:
    if not isinstance(source, dict):
        raise LedgerError(f"sources.{name} must be an object")
    expected = {
        "data_path",
        "index_path",
        "data_sha256",
        "index_sha256",
        "sample_count",
        "ordered_index_keys_sha256",
        "ordered_sample_metadata_sha256",
        "property_sidecars",
        "samples",
    }
    if name == "old" and "old_manifest_alignment" in source:
        expected.add("old_manifest_alignment")
    _exact_keys(source, expected, f"sources.{name}")
    if verify_files:
        data_path = _regular_absolute_file(source["data_path"], f"sources.{name}.data_path")
        idx_path = _regular_absolute_file(source["index_path"], f"sources.{name}.index_path")
    else:
        for key in ("data_path", "index_path"):
            if not isinstance(source[key], str) or not Path(source[key]).is_absolute():
                raise LedgerError(f"sources.{name}.{key} must be absolute")
        data_path = Path(source["data_path"])
        idx_path = Path(source["index_path"])
    for field, path in (("data_sha256", data_path), ("index_sha256", idx_path)):
        declared = source[field]
        if not _is_sha(declared):
            raise LedgerError(f"sources.{name}.{field} is not lowercase SHA-256")
        if verify_files:
            actual = sha256_file(path)
            if actual != declared:
                raise LedgerError(
                    f"sources.{name}.{field} mismatch: actual={actual}, declared={declared}"
                )
    samples = source["samples"]
    if not isinstance(samples, list):
        raise LedgerError(f"sources.{name}.samples must be a list")
    if _strict_int(source["sample_count"], f"sources.{name}.sample_count") != len(samples):
        raise LedgerError(f"sources.{name}.sample_count mismatch")
    normalized_samples: list[dict[str, Any]] = []
    ids: set[str] = set()
    keys: set[str] = set()
    for position, sample in enumerate(samples):
        field = f"sources.{name}.samples[{position}]"
        if not isinstance(sample, dict):
            raise LedgerError(f"{field} must be an object")
        _exact_keys(
            sample,
            {"sample_id", "index_key", "modeled_atoms", "modeled_blocks"},
            field,
        )
        sample_id = sample["sample_id"]
        key = sample["index_key"]
        if not isinstance(sample_id, str) or not sample_id or sample_id != sample_id.strip():
            raise LedgerError(f"{field}.sample_id is invalid")
        if not isinstance(key, str) or not key.startswith(f"{sample_id}@"):
            raise LedgerError(f"{field}.index_key does not align with sample_id")
        if sample_id in ids or key in keys:
            raise LedgerError(f"duplicate sample ID or index key in sources.{name}")
        ids.add(sample_id)
        keys.add(key)
        normalized_samples.append(
            {
                "sample_id": sample_id,
                "index_key": key,
                "modeled_atoms": _strict_int(
                    sample["modeled_atoms"], f"{field}.modeled_atoms", 1
                ),
                "modeled_blocks": _strict_int(
                    sample["modeled_blocks"], f"{field}.modeled_blocks", 1
                ),
            }
        )
    keys_sha = sha256_lines(sample["index_key"] for sample in normalized_samples)
    if keys_sha != source["ordered_index_keys_sha256"]:
        raise LedgerError(f"sources.{name}.ordered_index_keys_sha256 mismatch")
    metadata_sha = canonical_sha256(normalized_samples)
    if metadata_sha != source["ordered_sample_metadata_sha256"]:
        raise LedgerError(f"sources.{name}.ordered_sample_metadata_sha256 mismatch")
    normalized = {
        "data_path": str(data_path),
        "index_path": str(idx_path),
        "data_sha256": source["data_sha256"],
        "index_sha256": source["index_sha256"],
        "sample_count": len(normalized_samples),
        "ordered_index_keys_sha256": keys_sha,
        "ordered_sample_metadata_sha256": metadata_sha,
        "property_sidecars": verify_forbidden_property_sidecars(
            idx_path,
            source["property_sidecars"],
            verify_absence=verify_files,
        ),
        "samples": normalized_samples,
    }
    if name == "old" and "old_manifest_alignment" in source:
        normalized["old_manifest_alignment"] = _normalize_old_alignment(
            source["old_manifest_alignment"],
            normalized_samples,
            data_path=data_path,
            index_path=idx_path,
            verify_files=verify_files,
        )
    return normalized


def normalize_input(raw: Any, *, verify_files: bool = True) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise LedgerError("input root must be an object")
    expected = {
        "schema",
        "run_id",
        "stage",
        "seed",
        "fresh_only",
        "recipe",
        "batching",
        "sources",
        "metadata",
    }
    _exact_keys(raw, expected, "input")
    if raw["schema"] != INPUT_SCHEMA:
        raise LedgerError(f"input schema must be {INPUT_SCHEMA}")
    run_id = raw["run_id"]
    if (
        not isinstance(run_id, str)
        or not run_id
        or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in run_id)
    ):
        raise LedgerError("run_id is not a safe identifier")
    stage = raw["stage"]
    if stage not in {"vae", "ldm"}:
        raise LedgerError("stage must be vae or ldm")
    if raw["seed"] != SEED or isinstance(raw["seed"], bool):
        raise LedgerError(f"seed must be the frozen integer {SEED}")
    if raw["fresh_only"] is not True:
        raise LedgerError("fresh_only must be true")

    recipe = raw["recipe"]
    if not isinstance(recipe, dict):
        raise LedgerError("recipe must be an object")
    _exact_keys(
        recipe,
        {"filler_kind", "filler_ratio_to_R", "old_ratio_to_R"},
        "recipe",
    )
    filler_kind = recipe["filler_kind"]
    if filler_kind not in {"none", "real_repeat", "pseudo"}:
        raise LedgerError("filler_kind must be none, real_repeat, or pseudo")
    filler_ratio = _fraction(recipe["filler_ratio_to_R"], "filler_ratio_to_R")
    old_ratio = _fraction(recipe["old_ratio_to_R"], "old_ratio_to_R")
    if filler_kind == "none" and filler_ratio != 0:
        raise LedgerError("none filler requires zero filler ratio")
    if filler_kind != "none" and filler_ratio <= 0:
        raise LedgerError("an active filler requires a positive filler ratio")

    batching = raw["batching"]
    if not isinstance(batching, dict):
        raise LedgerError("batching must be an object")
    _exact_keys(
        batching,
        {"complexity", "ubound_per_batch", "n_use_max_in_batch", "max_batch_size"},
        "batching",
    )
    if batching["complexity"] not in {"n*n", "n**2"}:
        raise LedgerError("only the audited quadratic complexity n*n/n**2 is supported")
    ubound = _strict_int(batching["ubound_per_batch"], "ubound_per_batch", 1)
    if not isinstance(batching["n_use_max_in_batch"], bool):
        raise LedgerError("n_use_max_in_batch must be boolean")
    max_batch_size = batching["max_batch_size"]
    if max_batch_size is not None:
        max_batch_size = _strict_int(max_batch_size, "max_batch_size", 1)

    raw_sources = raw["sources"]
    if not isinstance(raw_sources, dict):
        raise LedgerError("sources must be an object")
    _exact_keys(raw_sources, SOURCE_DATASETS, "sources")
    sources = {
        name: _normalize_source(raw_sources[name], name, verify_files=verify_files)
        for name in SOURCE_DATASETS
    }
    if not sources["R"]["samples"]:
        raise LedgerError("R must contain at least one core-real sample")
    if filler_kind == "pseudo" and not sources["P"]["samples"]:
        raise LedgerError("pseudo filler requires a non-empty P source")
    if old_ratio > 0 and not sources["old"]["samples"]:
        raise LedgerError("positive old replay requires a non-empty old source")

    metadata = raw["metadata"]
    if not isinstance(metadata, dict):
        raise LedgerError("metadata must be an object")
    canonical_bytes(metadata)
    return {
        "schema": INPUT_SCHEMA,
        "run_id": run_id,
        "stage": stage,
        "seed": SEED,
        "fresh_only": True,
        "recipe": {
            "filler_kind": filler_kind,
            "filler_ratio_to_R": f"{filler_ratio.numerator}/{filler_ratio.denominator}",
            "old_ratio_to_R": f"{old_ratio.numerator}/{old_ratio.denominator}",
        },
        "batching": {
            "complexity": "n*n",
            "ubound_per_batch": ubound,
            "n_use_max_in_batch": batching["n_use_max_in_batch"],
            "max_batch_size": max_batch_size,
        },
        "sources": sources,
        "metadata": metadata,
    }


def _rank(seed: int, role: str, cycle: int, sample: Mapping[str, Any]) -> str:
    material = "\0".join(
        (
            ALGORITHM,
            str(ALGORITHM_VERSION),
            str(seed),
            role,
            str(cycle),
            sample["sample_id"],
            sample["index_key"],
            str(sample["budget_weight"]),
        )
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _weighted_samples(source: Mapping[str, Any], budget_field: str) -> list[dict[str, Any]]:
    alignment = source.get("old_manifest_alignment")
    aligned_rows = alignment["rows"] if isinstance(alignment, dict) else None
    weighted: list[dict[str, Any]] = []
    for position, sample in enumerate(source["samples"]):
        value = {
            "sample_id": sample["sample_id"],
            "index_key": sample["index_key"],
            "budget_weight": sample[budget_field],
        }
        if aligned_rows is not None:
            row = aligned_rows[position]
            value.update(
                {
                    "old_manifest_sample_ref_id": row["sample_ref_id"],
                    "old_manifest_payload_sha256": row["payload_sha256"],
                    "old_manifest_properties_sha256": row["properties_sha256"],
                }
            )
        weighted.append(value)
    return weighted


def _ranked(pool: Sequence[Mapping[str, Any]], seed: int, role: str, cycle: int) -> list[dict[str, Any]]:
    return sorted(
        (dict(sample) for sample in pool),
        key=lambda sample: (_rank(seed, role, cycle, sample), sample["index_key"]),
    )


def _occurrence(
    sample: Mapping[str, Any],
    exposure_source: str,
    dataset_source: str,
    occurrence_index: int,
    *,
    pass_number: int | None = None,
    repeat_cycle: int | None = None,
    repeat_position: int | None = None,
) -> dict[str, Any]:
    value = {
        "occurrence_id": f"{exposure_source}:{occurrence_index:08d}",
        "source": exposure_source,
        "dataset_source": dataset_source,
        "sample_id": sample["sample_id"],
        "index_key": sample["index_key"],
        "budget_weight": sample["budget_weight"],
        "core_real_pass": pass_number,
        "intentional_repeat": exposure_source == "RR",
        "repeat_cycle": repeat_cycle,
        "repeat_position": repeat_position,
    }
    for field in (
        "old_manifest_sample_ref_id",
        "old_manifest_payload_sha256",
        "old_manifest_properties_sha256",
    ):
        if field in sample:
            value[field] = sample[field]
    return value


def _select_prefix(
    ordered: Sequence[Mapping[str, Any]],
    cursor: int,
    actual: int,
    target: int,
    exposure_source: str,
    dataset_source: str,
    occurrence_start: int,
) -> tuple[list[dict[str, Any]], int, int]:
    selected: list[dict[str, Any]] = []
    while actual < target:
        if cursor >= len(ordered):
            raise LedgerError(
                f"source {exposure_source} exhausted without replacement: "
                f"actual={actual}, target={target}, pool_count={len(ordered)}"
            )
        sample = ordered[cursor]
        selected.append(
            _occurrence(
                sample,
                exposure_source,
                dataset_source,
                occurrence_start + len(selected),
            )
        )
        actual += sample["budget_weight"]
        cursor += 1
    return selected, cursor, actual


def _merge_segment(
    additions: Mapping[str, Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    totals = {
        source: sum(entry["budget_weight"] for entry in additions[source])
        for source in EXPOSURE_SOURCES
    }
    cursors = {source: 0 for source in EXPOSURE_SOURCES}
    progress = {source: 0 for source in EXPOSURE_SOURCES}
    merged: list[dict[str, Any]] = []
    while True:
        available = [
            source
            for source in EXPOSURE_SOURCES
            if cursors[source] < len(additions[source])
        ]
        if not available:
            return merged
        source = min(
            available,
            key=lambda name: (
                Fraction(progress[name], totals[name]),
                EXPOSURE_SOURCES.index(name),
            ),
        )
        entry = dict(additions[source][cursors[source]])
        merged.append(entry)
        cursors[source] += 1
        progress[source] += entry["budget_weight"]


def _batch_cost(entries: Sequence[Mapping[str, Any]], n_use_max: bool) -> int:
    weights = [entry["budget_weight"] for entry in entries]
    if n_use_max:
        return max(weights) ** 2 * len(weights)
    return sum(weight**2 for weight in weights)


def _pack_segment(
    entries: Sequence[dict[str, Any]],
    batching: Mapping[str, Any],
    first_batch_index: int,
    point_label: str,
    exposure_before: Mapping[str, int],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, str]]:
    ubound = batching["ubound_per_batch"]
    n_use_max = batching["n_use_max_in_batch"]
    max_batch_size = batching["max_batch_size"]
    batches: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    exposure = dict(exposure_before)
    occurrence_to_batch: dict[str, str] = {}

    def flush() -> None:
        nonlocal current
        if not current:
            return
        batch_index = first_batch_index + len(batches)
        batch_id = f"b{batch_index:08d}"
        for entry in current:
            exposure[entry["source"]] += entry["budget_weight"]
            occurrence_to_batch[entry["occurrence_id"]] = batch_id
        batch = {
            "batch_index": batch_index,
            "batch_id": batch_id,
            "checkpoint_segment_end": point_label,
            "entries": current,
            "sample_count": len(current),
            "cost": _batch_cost(current, n_use_max),
            "source_sample_counts": {
                source: sum(entry["source"] == source for entry in current)
                for source in EXPOSURE_SOURCES
            },
            "source_budget": {
                source: sum(
                    entry["budget_weight"]
                    for entry in current
                    if entry["source"] == source
                )
                for source in EXPOSURE_SOURCES
            },
            "exposure_after": dict(exposure),
        }
        batch["batch_payload_sha256"] = canonical_sha256(batch)
        batches.append(batch)
        current = []

    for entry in entries:
        singleton_cost = _batch_cost([entry], n_use_max)
        if singleton_cost > ubound:
            raise LedgerError(
                f"oversized sample {entry['source']}/{entry['sample_id']} has "
                f"single cost {singleton_cost} > ubound {ubound}; refusing to skip"
            )
        candidate = [*current, entry]
        exceeds_count = max_batch_size is not None and len(candidate) > max_batch_size
        if current and (exceeds_count or _batch_cost(candidate, n_use_max) > ubound):
            flush()
            candidate = [entry]
        current = candidate
    flush()
    return batches, exposure, occurrence_to_batch


def materialize_ledger(raw: Any, *, verify_files: bool = True) -> dict[str, Any]:
    spec = normalize_input(raw, verify_files=verify_files)
    budget_field = "modeled_atoms" if spec["stage"] == "vae" else "modeled_blocks"
    length_type = "atom" if spec["stage"] == "vae" else "block"
    weighted = {
        source: _weighted_samples(spec["sources"][source], budget_field)
        for source in SOURCE_DATASETS
    }
    real_pass_budget = sum(sample["budget_weight"] for sample in weighted["R"])
    if real_pass_budget <= 0:
        raise LedgerError("R pass budget must be positive")

    # A single immutable core sequence contains all 20 pass permutations.
    core_sequence: list[dict[str, Any]] = []
    for pass_number in range(1, 21):
        pass_samples = _ranked(weighted["R"], SEED, "R_core", pass_number)
        for position, sample in enumerate(pass_samples):
            core_sequence.append(
                _occurrence(
                    sample,
                    "R_core",
                    "R",
                    len(core_sequence),
                    pass_number=pass_number,
                    repeat_position=position,
                )
            )

    pseudo_order = _ranked(weighted["P"], SEED, "P", 0)
    old_order = _ranked(weighted["old"], SEED, "old", 0)
    rr_cycles: list[list[dict[str, Any]]] = []
    filler_kind = spec["recipe"]["filler_kind"]
    filler_ratio = Fraction(spec["recipe"]["filler_ratio_to_R"])
    old_ratio = Fraction(spec["recipe"]["old_ratio_to_R"])

    cursors = {"R_core": 0, "P": 0, "old": 0, "RR": 0}
    actual = {source: 0 for source in EXPOSURE_SOURCES}
    occurrence_counts = {source: 0 for source in EXPOSURE_SOURCES}
    all_batches: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    last_occurrence: dict[str, dict[str, Any] | None] = {
        source: None for source in EXPOSURE_SOURCES
    }
    occurrence_batch: dict[str, str] = {}

    def rr_at(cursor: int) -> tuple[dict[str, Any], int, int]:
        cycle = cursor // len(weighted["R"])
        position = cursor % len(weighted["R"])
        while len(rr_cycles) <= cycle:
            rr_cycles.append(_ranked(weighted["R"], SEED, "RR", len(rr_cycles)))
        sample = rr_cycles[cycle][position]
        return sample, cycle, position

    for label, point in POINTS:
        exact_real_target = point * real_pass_budget
        core_target = _ceil(exact_real_target)
        targets = {
            "R_core": core_target,
            "RR": _ceil(exact_real_target * filler_ratio)
            if filler_kind == "real_repeat"
            else 0,
            "P": _ceil(exact_real_target * filler_ratio)
            if filler_kind == "pseudo"
            else 0,
            "old": _ceil(exact_real_target * old_ratio),
        }
        additions: dict[str, list[dict[str, Any]]] = {
            source: [] for source in EXPOSURE_SOURCES
        }

        while actual["R_core"] < targets["R_core"]:
            if cursors["R_core"] >= len(core_sequence):
                raise LedgerError("internal R_core sequence exhausted before p20")
            entry = core_sequence[cursors["R_core"]]
            additions["R_core"].append(entry)
            cursors["R_core"] += 1
            actual["R_core"] += entry["budget_weight"]
            occurrence_counts["R_core"] += 1
            last_occurrence["R_core"] = entry

        if filler_kind == "real_repeat":
            while actual["RR"] < targets["RR"]:
                sample, cycle, position = rr_at(cursors["RR"])
                entry = _occurrence(
                    sample,
                    "RR",
                    "R",
                    occurrence_counts["RR"],
                    repeat_cycle=cycle,
                    repeat_position=position,
                )
                additions["RR"].append(entry)
                cursors["RR"] += 1
                occurrence_counts["RR"] += 1
                actual["RR"] += entry["budget_weight"]
                last_occurrence["RR"] = entry
        elif filler_kind == "pseudo":
            selected, cursor, selected_actual = _select_prefix(
                pseudo_order,
                cursors["P"],
                actual["P"],
                targets["P"],
                "P",
                "P",
                occurrence_counts["P"],
            )
            additions["P"].extend(selected)
            cursors["P"] = cursor
            actual["P"] = selected_actual
            occurrence_counts["P"] += len(selected)
            if selected:
                last_occurrence["P"] = selected[-1]

        selected, cursor, selected_actual = _select_prefix(
            old_order,
            cursors["old"],
            actual["old"],
            targets["old"],
            "old",
            "old",
            occurrence_counts["old"],
        )
        additions["old"].extend(selected)
        cursors["old"] = cursor
        actual["old"] = selected_actual
        occurrence_counts["old"] += len(selected)
        if selected:
            last_occurrence["old"] = selected[-1]

        # _pack_segment recomputes exposure from successful batch order.  The
        # selection counters above are kept separate to make underfill checks
        # independent of batching.
        exposure_before = (
            all_batches[-1]["exposure_after"]
            if all_batches
            else {source: 0 for source in EXPOSURE_SOURCES}
        )
        merged = _merge_segment(additions)
        segment_batches, exposure_after, segment_map = _pack_segment(
            merged,
            spec["batching"],
            len(all_batches),
            label,
            exposure_before,
        )
        all_batches.extend(segment_batches)
        occurrence_batch.update(segment_map)
        if exposure_after != actual:
            raise LedgerError(
                f"internal exposure mismatch at {label}: packed={exposure_after}, selected={actual}"
            )

        source_boundary: dict[str, Any] = {}
        for source in EXPOSURE_SOURCES:
            residual = actual[source] - targets[source]
            if residual < 0:
                raise LedgerError(f"source {source} underfilled at {label}")
            last = last_occurrence[source]
            if residual == 0:
                tolerance_batch_id = None
                tolerance_bound = 0
            else:
                if last is None:
                    raise LedgerError(f"source {source} residual lacks a contributing item")
                tolerance_batch_id = occurrence_batch[last["occurrence_id"]]
                tolerance_batch = next(
                    batch for batch in all_batches if batch["batch_id"] == tolerance_batch_id
                )
                tolerance_bound = sum(tolerance_batch["source_budget"].values())
            within = residual <= tolerance_bound
            if not within:
                raise LedgerError(
                    f"source {source} residual {residual} exceeds one frozen batch "
                    f"bound {tolerance_bound} at {label}"
                )
            source_boundary[source] = {
                "target_budget": targets[source],
                "actual_budget": actual[source],
                "residual_budget": residual,
                "tolerance": {
                    "kind": "at_most_one_frozen_batch",
                    "batch_id": tolerance_batch_id,
                    "bound_budget": tolerance_bound,
                    "asserted": within,
                },
            }
        if boundaries and len(all_batches) <= boundaries[-1]["batch_stop_exclusive"]:
            raise LedgerError(
                f"duplicate boundary batch_stop_exclusive at {label}; each curve "
                "point must end after at least one new successful update"
            )
        boundaries.append(
            {
                "label": label,
                "real_pass_fraction": f"{point.numerator}/{point.denominator}",
                "R_target_exact_fraction": (
                    f"{exact_real_target.numerator}/{exact_real_target.denominator}"
                ),
                "batch_stop_exclusive": len(all_batches),
                "last_batch_id": all_batches[-1]["batch_id"] if all_batches else None,
                "sources": source_boundary,
            }
        )

    source_bindings: dict[str, Any] = {}
    for name in SOURCE_DATASETS:
        source = dict(spec["sources"][name])
        source.pop("samples")
        stage_weight_lines = [
            f"{sample['sample_id']}\t{sample['index_key']}\t{sample[budget_field]}"
            for sample in spec["sources"][name]["samples"]
        ]
        source["budget_unit"] = budget_field
        source["ordered_stage_weights_sha256"] = sha256_lines(stage_weight_lines)
        source_bindings[name] = source

    payload: dict[str, Any] = {
        "schema": LEDGER_SCHEMA,
        "algorithm": {
            "name": ALGORITHM,
            "version": ALGORITHM_VERSION,
            "continuous_across_points": True,
            "R_core": "SHA-ranked permutation per pass; exact once-per-complete-pass",
            "RR": "explicit intentional repeat of R via SHA-ranked cycles",
            "P_and_old": "one SHA-ranked prefix for the whole run; no replacement",
            "underfill": "fail_closed",
            "oversized_sample": "fail_closed_never_skip",
        },
        "run_id": spec["run_id"],
        "stage": spec["stage"],
        "budget_unit": budget_field,
        "required_dataset_length_type": length_type,
        "seed": SEED,
        "fresh_only": True,
        "input_canonical_sha256": canonical_sha256(spec),
        "recipe": spec["recipe"],
        "batching": spec["batching"],
        "curve_point_labels": [label for label, _ in POINTS],
        "real_pass_budget": real_pass_budget,
        "source_bindings": source_bindings,
        "source_samples": {
            name: spec["sources"][name]["samples"] for name in SOURCE_DATASETS
        },
        "boundaries": boundaries,
        "batches": all_batches,
        "totals": {
            "batch_count": len(all_batches),
            "successful_updates": len(all_batches),
            "source_occurrence_count": occurrence_counts,
            "source_budget": actual,
        },
        "metadata": spec["metadata"],
    }
    payload["canonical_sha256"] = canonical_sha256(payload)
    verify_ledger(payload, verify_files=verify_files)
    return payload


def verify_ledger(document: Any, *, verify_files: bool = True) -> str:
    """Recompute every scientifically material invariant, not just the SHA."""

    if not isinstance(document, dict) or document.get("schema") != LEDGER_SCHEMA:
        raise LedgerError(f"ledger schema must be {LEDGER_SCHEMA}")
    declared_sha = document.get("canonical_sha256")
    if not _is_sha(declared_sha):
        raise LedgerError("ledger canonical_sha256 is malformed")
    payload = dict(document)
    payload.pop("canonical_sha256")
    actual_sha = canonical_sha256(payload)
    if actual_sha != declared_sha:
        raise LedgerError(
            f"ledger canonical SHA mismatch: actual={actual_sha}, declared={declared_sha}"
        )
    if document.get("seed") != SEED or document.get("fresh_only") is not True:
        raise LedgerError("ledger seed/fresh-only contract mismatch")
    expected_labels = [label for label, _ in POINTS]
    if document.get("curve_point_labels") != expected_labels:
        raise LedgerError("curve points are not the fixed p0.25..p20 sequence")
    stage = document.get("stage")
    expected_unit = "modeled_atoms" if stage == "vae" else "modeled_blocks" if stage == "ldm" else None
    expected_length_type = "atom" if stage == "vae" else "block" if stage == "ldm" else None
    if document.get("budget_unit") != expected_unit or document.get("required_dataset_length_type") != expected_length_type:
        raise LedgerError("stage does not align with budget unit / dataset length_type")

    bindings = document.get("source_bindings")
    samples_by_source = document.get("source_samples")
    if not isinstance(bindings, dict) or not isinstance(samples_by_source, dict):
        raise LedgerError("source bindings/samples are malformed")
    _exact_keys(bindings, SOURCE_DATASETS, "source_bindings")
    _exact_keys(samples_by_source, SOURCE_DATASETS, "source_samples")
    sample_lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for source in SOURCE_DATASETS:
        binding = bindings[source]
        samples = samples_by_source[source]
        if not isinstance(binding, dict) or not isinstance(samples, list):
            raise LedgerError(f"source {source} binding/samples malformed")
        if binding.get("sample_count") != len(samples):
            raise LedgerError(f"source {source} sample count mismatch")
        if binding.get("budget_unit") != expected_unit:
            raise LedgerError(f"source {source} budget unit mismatch")
        keys_sha = sha256_lines(sample["index_key"] for sample in samples)
        if keys_sha != binding.get("ordered_index_keys_sha256"):
            raise LedgerError(f"source {source} ordered index-key SHA mismatch")
        if canonical_sha256(samples) != binding.get("ordered_sample_metadata_sha256"):
            raise LedgerError(f"source {source} ordered sample-metadata SHA mismatch")
        weights_sha = sha256_lines(
            f"{sample['sample_id']}\t{sample['index_key']}\t{sample[expected_unit]}"
            for sample in samples
        )
        if weights_sha != binding.get("ordered_stage_weights_sha256"):
            raise LedgerError(f"source {source} ordered stage-weight SHA mismatch")
        if verify_files:
            for path_field, sha_field in (
                ("data_path", "data_sha256"),
                ("index_path", "index_sha256"),
            ):
                path = _regular_absolute_file(binding.get(path_field), f"{source}.{path_field}")
                actual = sha256_file(path)
                if actual != binding.get(sha_field):
                    raise LedgerError(f"source {source} {sha_field} mismatch")
        verify_forbidden_property_sidecars(
            binding.get("index_path", ""),
            binding.get("property_sidecars", {}),
            verify_absence=verify_files,
        )
        alignment = binding.get("old_manifest_alignment")
        if source == "old" and alignment is not None:
            _normalize_old_alignment(
                alignment,
                samples,
                data_path=Path(binding["data_path"]),
                index_path=Path(binding["index_path"]),
                verify_files=verify_files,
            )
        elif source != "old" and alignment is not None:
            raise LedgerError(f"source {source} cannot carry old manifest alignment")
        source_map: dict[str, dict[str, Any]] = {}
        for sample in samples:
            key = sample.get("index_key")
            if key in source_map:
                raise LedgerError(f"duplicate {source} index key in ledger")
            source_map[key] = sample
        sample_lookup[source] = source_map

    batches = document.get("batches")
    boundaries = document.get("boundaries")
    if not isinstance(batches, list) or not batches:
        raise LedgerError("ledger must contain at least one batch")
    if not isinstance(boundaries, list) or len(boundaries) != len(POINTS):
        raise LedgerError("ledger boundaries are malformed")
    seen_occurrence_ids: set[str] = set()
    unique_no_replace: dict[str, set[str]] = {"P": set(), "old": set()}
    source_entries: dict[str, list[dict[str, Any]]] = {
        source: [] for source in EXPOSURE_SOURCES
    }
    core_by_pass: dict[int, list[str]] = {number: [] for number in range(1, 21)}
    exposure = {source: 0 for source in EXPOSURE_SOURCES}
    batch_by_id: dict[str, dict[str, Any]] = {}
    occurrence_batch: dict[str, str] = {}
    old_alignment = bindings["old"].get("old_manifest_alignment")
    old_alignment_by_key = (
        {row["ledger_index_key"]: row for row in old_alignment["rows"]}
        if isinstance(old_alignment, dict)
        else {}
    )
    old_entry_provenance_fields = {
        "old_manifest_sample_ref_id",
        "old_manifest_payload_sha256",
        "old_manifest_properties_sha256",
    }
    ubound = document["batching"]["ubound_per_batch"]
    n_use_max = document["batching"]["n_use_max_in_batch"]
    max_batch_size = document["batching"]["max_batch_size"]
    for position, batch in enumerate(batches):
        if batch.get("batch_index") != position or batch.get("batch_id") != f"b{position:08d}":
            raise LedgerError(f"non-canonical batch at position {position}")
        declared_batch_sha = batch.get("batch_payload_sha256")
        batch_payload = dict(batch)
        batch_payload.pop("batch_payload_sha256", None)
        if canonical_sha256(batch_payload) != declared_batch_sha:
            raise LedgerError(f"batch payload SHA mismatch at position {position}")
        entries = batch.get("entries")
        if not isinstance(entries, list) or not entries:
            raise LedgerError(f"batch {position} is empty")
        if max_batch_size is not None and len(entries) > max_batch_size:
            raise LedgerError(f"batch {position} exceeds max_batch_size")
        cost = _batch_cost(entries, n_use_max)
        if cost > ubound or batch.get("cost") != cost:
            raise LedgerError(f"batch {position} exceeds or misstates complexity bound")
        counts = {source: 0 for source in EXPOSURE_SOURCES}
        budgets = {source: 0 for source in EXPOSURE_SOURCES}
        for entry in entries:
            occurrence_id = entry.get("occurrence_id")
            if occurrence_id in seen_occurrence_ids or not isinstance(occurrence_id, str):
                raise LedgerError(f"duplicate/invalid occurrence ID in batch {position}")
            seen_occurrence_ids.add(occurrence_id)
            source = entry.get("source")
            dataset_source = entry.get("dataset_source")
            expected_dataset = "R" if source in {"R_core", "RR"} else source
            if source not in EXPOSURE_SOURCES or dataset_source != expected_dataset:
                raise LedgerError(f"invalid source mapping in batch {position}")
            sample = sample_lookup[dataset_source].get(entry.get("index_key"))
            if sample is None or sample.get("sample_id") != entry.get("sample_id"):
                raise LedgerError(f"unknown/misaligned sample in batch {position}")
            present_provenance = old_entry_provenance_fields & set(entry)
            if source == "old" and old_alignment_by_key:
                aligned = old_alignment_by_key.get(entry["index_key"])
                if aligned is None or {
                    "old_manifest_sample_ref_id": aligned["sample_ref_id"],
                    "old_manifest_payload_sha256": aligned["payload_sha256"],
                    "old_manifest_properties_sha256": aligned["properties_sha256"],
                } != {
                    field: entry.get(field) for field in old_entry_provenance_fields
                }:
                    raise LedgerError(
                        f"old occurrence in batch {position} is not bound to its "
                        "manifest oldref/physical slice"
                    )
            elif present_provenance:
                raise LedgerError(
                    f"unexpected old-manifest provenance fields in batch {position}"
                )
            if entry.get("budget_weight") != sample[expected_unit]:
                raise LedgerError(f"stage weight mismatch in batch {position}")
            if source == "RR":
                if entry.get("intentional_repeat") is not True:
                    raise LedgerError("RR occurrence is not marked intentional_repeat")
                if not isinstance(entry.get("repeat_cycle"), int):
                    raise LedgerError("RR occurrence lacks repeat cycle")
            else:
                if entry.get("intentional_repeat") is not False:
                    raise LedgerError(f"non-RR source {source} marked as repeat")
            if source in unique_no_replace:
                key = entry["index_key"]
                if key in unique_no_replace[source]:
                    raise LedgerError(f"source {source} repeats sample {key}")
                unique_no_replace[source].add(key)
            if source == "R_core":
                pass_number = entry.get("core_real_pass")
                if pass_number not in core_by_pass:
                    raise LedgerError("R_core occurrence has invalid pass")
                core_by_pass[pass_number].append(entry["index_key"])
            source_entries[source].append(entry)
            counts[source] += 1
            budgets[source] += entry["budget_weight"]
            exposure[source] += entry["budget_weight"]
            occurrence_batch[occurrence_id] = batch["batch_id"]
        if batch.get("sample_count") != len(entries):
            raise LedgerError(f"batch {position} sample_count mismatch")
        if batch.get("source_sample_counts") != counts or batch.get("source_budget") != budgets:
            raise LedgerError(f"batch {position} source summary mismatch")
        if batch.get("exposure_after") != exposure:
            raise LedgerError(f"batch {position} cumulative exposure mismatch")
        batch_by_id[batch["batch_id"]] = batch

    expected_real_keys = set(sample_lookup["R"])
    for pass_number, keys in core_by_pass.items():
        if len(keys) != len(expected_real_keys) or set(keys) != expected_real_keys:
            raise LedgerError(
                f"R core pass {pass_number} is not an exact once-only cover"
            )

    # Verify the deterministic source-local sequence, not merely uniqueness.
    weighted = {
        source: [
            {
                "sample_id": sample["sample_id"],
                "index_key": sample["index_key"],
                "budget_weight": sample[expected_unit],
            }
            for sample in samples_by_source[source]
        ]
        for source in SOURCE_DATASETS
    }
    expected_core: list[tuple[str, int]] = []
    for pass_number in range(1, 21):
        expected_core.extend(
            (sample["index_key"], pass_number)
            for sample in _ranked(weighted["R"], SEED, "R_core", pass_number)
        )
    observed_core = [
        (entry["index_key"], entry["core_real_pass"])
        for entry in source_entries["R_core"]
    ]
    if observed_core != expected_core:
        raise LedgerError("R_core order differs from deterministic pass permutations")
    for source in EXPOSURE_SOURCES:
        expected_occurrence_ids = [
            f"{source}:{position:08d}"
            for position in range(len(source_entries[source]))
        ]
        if [entry["occurrence_id"] for entry in source_entries[source]] != expected_occurrence_ids:
            raise LedgerError(f"source {source} occurrence IDs/order are non-canonical")
    for source in ("P", "old"):
        expected_order = [
            sample["index_key"] for sample in _ranked(weighted[source], SEED, source, 0)
        ]
        observed_order = [entry["index_key"] for entry in source_entries[source]]
        if observed_order != expected_order[: len(observed_order)]:
            raise LedgerError(f"source {source} differs from deterministic no-replacement prefix")
    for position, entry in enumerate(source_entries["RR"]):
        cycle, cycle_position = divmod(position, len(weighted["R"]))
        expected_sample = _ranked(weighted["R"], SEED, "RR", cycle)[cycle_position]
        if (
            entry["index_key"] != expected_sample["index_key"]
            or entry["repeat_cycle"] != cycle
            or entry["repeat_position"] != cycle_position
        ):
            raise LedgerError("RR differs from deterministic intentional-repeat cycles")

    real_pass_budget = sum(sample[expected_unit] for sample in samples_by_source["R"])
    if document.get("real_pass_budget") != real_pass_budget:
        raise LedgerError("real_pass_budget does not match the bound R source")
    recipe = document.get("recipe")
    if not isinstance(recipe, dict):
        raise LedgerError("recipe is malformed")
    filler_kind = recipe.get("filler_kind")
    filler_ratio = _fraction(recipe.get("filler_ratio_to_R"), "ledger filler ratio")
    old_ratio = _fraction(recipe.get("old_ratio_to_R"), "ledger old ratio")

    previous_stop = 0
    for (expected_label, expected_point), boundary in zip(POINTS, boundaries):
        if boundary.get("label") != expected_label or boundary.get("real_pass_fraction") != f"{expected_point.numerator}/{expected_point.denominator}":
            raise LedgerError(f"boundary {expected_label} label/fraction mismatch")
        stop = boundary.get("batch_stop_exclusive")
        if (
            isinstance(stop, bool)
            or not isinstance(stop, int)
            or not previous_stop < stop <= len(batches)
        ):
            raise LedgerError(f"boundary {expected_label} has invalid batch stop")
        segment_start = previous_stop
        previous_stop = stop
        expected_last_batch_id = batches[stop - 1]["batch_id"] if stop else None
        if boundary.get("last_batch_id") != expected_last_batch_id:
            raise LedgerError(f"boundary {expected_label} last_batch_id mismatch")
        for batch in batches[segment_start:stop]:
            if batch.get("checkpoint_segment_end") != expected_label:
                raise LedgerError(
                    f"batch {batch['batch_id']} has wrong checkpoint segment label"
                )
        recomputed = {source: 0 for source in EXPOSURE_SOURCES}
        for batch in batches[:stop]:
            for source in EXPOSURE_SOURCES:
                recomputed[source] += batch["source_budget"][source]
        source_info = boundary.get("sources")
        if not isinstance(source_info, dict):
            raise LedgerError(f"boundary {expected_label} lacks source info")
        _exact_keys(source_info, EXPOSURE_SOURCES, f"boundary {expected_label}.sources")
        exact_real = expected_point * real_pass_budget
        expected_targets = {
            "R_core": _ceil(exact_real),
            "RR": _ceil(exact_real * filler_ratio)
            if filler_kind == "real_repeat"
            else 0,
            "P": _ceil(exact_real * filler_ratio)
            if filler_kind == "pseudo"
            else 0,
            "old": _ceil(exact_real * old_ratio),
        }
        if boundary.get("R_target_exact_fraction") != (
            f"{exact_real.numerator}/{exact_real.denominator}"
        ):
            raise LedgerError(f"boundary {expected_label} exact R target mismatch")
        for source in EXPOSURE_SOURCES:
            info = source_info[source]
            target = info.get("target_budget")
            actual = info.get("actual_budget")
            residual = info.get("residual_budget")
            if target != expected_targets[source]:
                raise LedgerError(f"boundary {expected_label}/{source} target formula mismatch")
            if actual != recomputed[source] or residual != actual - target or residual < 0:
                raise LedgerError(f"boundary {expected_label}/{source} budget mismatch")
            tolerance = info.get("tolerance")
            if not isinstance(tolerance, dict) or tolerance.get("kind") != "at_most_one_frozen_batch":
                raise LedgerError(f"boundary {expected_label}/{source} tolerance malformed")
            bound = tolerance.get("bound_budget")
            if tolerance.get("asserted") is not True or residual > bound:
                raise LedgerError(f"boundary {expected_label}/{source} exceeds tolerance")
            tolerance_batch_id = tolerance.get("batch_id")
            if residual == 0:
                if tolerance_batch_id is not None or bound != 0:
                    raise LedgerError(f"exact boundary {expected_label}/{source} has false tolerance")
            else:
                if tolerance_batch_id not in batch_by_id:
                    raise LedgerError(f"boundary {expected_label}/{source} tolerance batch unknown")
                contributing = [
                    batch["batch_id"]
                    for batch in batches[:stop]
                    if batch["source_budget"][source] > 0
                ]
                if not contributing or tolerance_batch_id != contributing[-1]:
                    raise LedgerError(
                        f"boundary {expected_label}/{source} tolerance is not its "
                        "last contributing frozen batch"
                    )
                if bound != sum(batch_by_id[tolerance_batch_id]["source_budget"].values()):
                    raise LedgerError(f"boundary {expected_label}/{source} tolerance bound mismatch")
    if previous_stop != len(batches):
        raise LedgerError("p20 boundary does not terminate at final batch")
    totals = document.get("totals")
    if not isinstance(totals, dict):
        raise LedgerError("totals malformed")
    occurrence_counts = {
        source: sum(batch["source_sample_counts"][source] for batch in batches)
        for source in EXPOSURE_SOURCES
    }
    if totals.get("batch_count") != len(batches) or totals.get("successful_updates") != len(batches):
        raise LedgerError("total batch/update count mismatch")
    if totals.get("source_occurrence_count") != occurrence_counts or totals.get("source_budget") != exposure:
        raise LedgerError("total source exposure mismatch")
    return declared_sha


def write_fresh(path: Path, document: Mapping[str, Any]) -> None:
    verify_ledger(document)
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = canonical_bytes(document) + b"\n"
    try:
        with path.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise LedgerError(f"fresh-only: refusing to overwrite {path}") from exc


def load_json(path: Path) -> Any:
    try:
        _, source = read_regular_file_once(path, "JSON document")
        return json.loads(source)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LedgerError(f"cannot load JSON {path}: {exc}") from exc


def load_canonical_training_yaml(path: str | Path) -> tuple[dict[str, Any], str]:
    """Load the complete bound YAML and return its semantic canonical SHA."""

    config_path, source = read_regular_file_once(path, "training YAML")
    try:
        value = yaml.safe_load(source)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise LedgerError(f"cannot load training YAML {config_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise LedgerError("training YAML root must be an object")
    return value, canonical_sha256(value)


def _plain_file_record(path: Path) -> dict[str, Any]:
    path = _regular_absolute_file(str(path), "identity-bound file")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def frozen_base_source_identity(
    base_tree_root: str | Path,
    source_sha256s_path: str | Path,
    integration_patch_path: str | Path,
    stage: str,
    *,
    verify_all_manifest_entries: bool = False,
) -> dict[str, Any]:
    """Bind the pristine AnewOmni tree manifest and this exact integration patch."""

    root = Path(base_tree_root)
    if not root.is_absolute() or root.is_symlink() or not root.is_dir():
        raise LedgerError("base source tree must be an absolute non-symlink directory")
    root = root.resolve(strict=True)
    manifest_path, manifest_bytes = read_regular_file_once(
        source_sha256s_path, "base SOURCE_SHA256SUMS"
    )
    patch_path, patch_bytes = read_regular_file_once(
        integration_patch_path, "source-aware integration patch"
    )
    required_paths = {
        **BASE_SOURCE_RUNTIME_PATHS,
        **STAGE_BASE_SOURCE_PATHS.get(stage, {}),
    }
    if stage not in STAGE_BASE_SOURCE_PATHS:
        raise LedgerError("base source stage is invalid")
    declared: dict[str, str] = {}
    try:
        lines = manifest_bytes.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise LedgerError("SOURCE_SHA256SUMS is not UTF-8") from exc
    for number, line in enumerate(lines, 1):
        fields = line.split("  ", 1)
        if len(fields) != 2 or not _is_sha(fields[0]):
            raise LedgerError(f"malformed SOURCE_SHA256SUMS line {number}")
        relative_text = fields[1]
        if relative_text.startswith("./"):
            relative_text = relative_text[2:]
        relative = Path(relative_text)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or relative.as_posix() in declared
        ):
            raise LedgerError(f"unsafe/duplicate SOURCE_SHA256SUMS line {number}")
        declared[relative.as_posix()] = fields[0]
    required_entries: dict[str, Any] = {}
    for role, relative_text in required_paths.items():
        declared_sha = declared.get(relative_text)
        if declared_sha is None:
            raise LedgerError(f"SOURCE_SHA256SUMS lacks required base file {relative_text}")
        source_path = root / relative_text
        resolved, source = read_regular_file_once(
            source_path, f"base source role {role}"
        )
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise LedgerError(f"base source role {role} escapes base tree") from exc
        actual_sha = hashlib.sha256(source).hexdigest()
        if actual_sha != declared_sha:
            raise LedgerError(
                f"base source role {role} differs from SOURCE_SHA256SUMS"
            )
        required_entries[role] = {
            "relative_path": relative_text,
            "bytes": len(source),
            "sha256": actual_sha,
        }
    if verify_all_manifest_entries:
        if len(declared) != 228:
            raise LedgerError(
                "authoritative v4 manifest must contain exactly 228 files"
            )
        for relative_text, declared_sha in sorted(declared.items()):
            source_path = root / relative_text
            resolved, source = read_regular_file_once(
                source_path, f"authoritative upstream file {relative_text}"
            )
            try:
                resolved.relative_to(root)
            except ValueError as exc:
                raise LedgerError(
                    f"authoritative upstream file escapes base tree: {relative_text}"
                ) from exc
            if hashlib.sha256(source).hexdigest() != declared_sha:
                raise LedgerError(
                    f"authoritative upstream file differs from manifest: "
                    f"{relative_text}"
                )
    return {
        "base_tree_root": str(root),
        "source_sha256s": {
            "path": str(manifest_path),
            "bytes": len(manifest_bytes),
            "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        },
        "required_entries": required_entries,
        "required_entries_canonical_sha256": canonical_sha256(required_entries),
        "manifest_verification": {
            "scope": (
                "all_228_authoritative_upstream_files"
                if verify_all_manifest_entries
                else "required_runtime_roles_only"
            ),
            "verified_file_count": (
                len(declared)
                if verify_all_manifest_entries
                else len(required_entries)
            ),
        },
        "integration_patch": {
            "path": str(patch_path),
            "bytes": len(patch_bytes),
            "sha256": hashlib.sha256(patch_bytes).hexdigest(),
        },
    }


def _runtime_tree_files(root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts or path.suffix == ".pyc":
            continue
        if path.is_symlink():
            raise LedgerError(f"runtime tree contains symlink: {relative}")
        if path.is_dir():
            continue
        if not path.is_file():
            raise LedgerError(f"runtime tree contains non-file: {relative}")
        _, source = read_regular_file_once(path, f"runtime tree {relative}")
        records.append(
            {
                "relative_path": relative.as_posix(),
                "bytes": len(source),
                "sha256": hashlib.sha256(source).hexdigest(),
            }
        )
    if not records:
        raise LedgerError("runtime tree contains no sealable files")
    return records


def verify_v4_runtime_reconstruction_receipt(
    path: str | Path,
    *,
    integration_patch_path: str | Path,
) -> dict[str, Any]:
    """Verify the live runtime tree came from the locked official v4 source."""

    receipt_path, payload = read_regular_file_once(
        path, "v4 runtime reconstruction receipt"
    )
    try:
        receipt = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LedgerError("v4 reconstruction receipt is not valid JSON") from exc
    if not isinstance(receipt, dict):
        raise LedgerError("v4 reconstruction receipt root must be an object")
    _exact_keys(
        receipt,
        {
            "schema",
            "status",
            "gpu_started",
            "source",
            "consolidated_patch",
            "output_root",
            "output_file_count",
            "output_files",
            "output_tree_canonical_sha256",
            "python_source_files_compiled",
            "required_patched_paths",
            "old_v1_v2_v3_eligible_as_base",
            "payload_sha256",
        },
        "v4 reconstruction receipt",
    )
    unsigned = dict(receipt)
    declared_payload_sha = unsigned.pop("payload_sha256")
    if (
        receipt["schema"] != V4_RECONSTRUCTION_SCHEMA
        or receipt["status"]
        != "reconstructed_candidate_pending_linux_cpu_and_root_review"
        or receipt["gpu_started"] is not False
        or receipt["old_v1_v2_v3_eligible_as_base"] is not False
        or not _is_sha(declared_payload_sha)
        or canonical_sha256(unsigned) != declared_payload_sha
    ):
        raise LedgerError("v4 reconstruction receipt identity/status is invalid")

    source = receipt["source"]
    if not isinstance(source, dict):
        raise LedgerError("v4 reconstruction source identity is malformed")
    _exact_keys(
        source,
        {
            "repository",
            "tag",
            "commit",
            "git_tree",
            "source_root",
            "lock",
            "manifest",
            "secondary_hgx_image_evidence",
            "superseded_local_chain_failure",
        },
        "v4 reconstruction source",
    )
    if (
        source["repository"] != V4_OFFICIAL_REPOSITORY
        or source["tag"] != V4_OFFICIAL_TAG
        or source["commit"] != V4_OFFICIAL_COMMIT
        or source["git_tree"] != V4_OFFICIAL_TREE
    ):
        raise LedgerError("v4 reconstruction is not the locked official commit")
    lock_path = _regular_absolute_file(
        str(source.get("lock", {}).get("path", "")), "v4 upstream lock"
    )
    manifest_path = _regular_absolute_file(
        str(source.get("manifest", {}).get("path", "")),
        "v4 upstream manifest",
    )
    if (
        source["lock"] != _plain_file_record(lock_path)
        or source["lock"]["sha256"] != V4_UPSTREAM_LOCK_SHA256
        or source["manifest"]
        != {
            **_plain_file_record(manifest_path),
            "file_count": 228,
        }
        or source["manifest"]["sha256"] != V4_UPSTREAM_MANIFEST_SHA256
    ):
        raise LedgerError("v4 reconstruction lock/manifest file binding changed")
    lock = load_json(lock_path)
    if (
        not isinstance(lock, dict)
        or lock.get("schema") != V4_UPSTREAM_LOCK_SCHEMA
        or lock.get("status")
        != "authoritative_official_git_v4_old_local_chain_invalid"
        or lock.get("repository") != V4_OFFICIAL_REPOSITORY
        or lock.get("tag") != V4_OFFICIAL_TAG
        or lock.get("commit") != V4_OFFICIAL_COMMIT
        or lock.get("git_tree") != V4_OFFICIAL_TREE
        or lock.get("upstream_manifest", {}).get("sha256")
        != V4_UPSTREAM_MANIFEST_SHA256
        or lock.get("upstream_manifest", {}).get("file_count") != 228
        or lock.get("superseded_local_chain_failure", {}).get(
            "b8c_source_found"
        )
        is not False
        or lock.get("superseded_local_chain_failure", {}).get(
            "additional_unresolved_mismatch"
        )
        != {
            "path": "utils/parallel_func.py",
            "old_local_sha256": (
                "7dc48188238e098a1107ede5cdc7bbd33cf9849d26a7cf6b110d02c83f8a497f"
            ),
            "official_v1_0_1_sha256": (
                "63cb45db765b0f80ae22cd6413737ea9474692ca12b341f7bbab9ce9eb80fc91"
            ),
            "old_change": (
                "ANEWOMNI_MIN_CPUS environment floor for data preprocessing "
                "workers"
            ),
            "training_runtime_imported": False,
            "resolution": (
                "unresolved_old_provenance_not_adopted_formal_v4_uses_"
                "official_file"
            ),
        }
    ):
        raise LedgerError("v4 authoritative upstream lock content is invalid")

    patch_record = _plain_file_record(
        _regular_absolute_file(
            str(integration_patch_path), "v4 consolidated integration patch"
        )
    )
    if receipt["consolidated_patch"] != patch_record:
        raise LedgerError("v4 reconstruction used another consolidated patch")
    output = Path(str(receipt["output_root"]))
    if not output.is_absolute() or output.is_symlink() or not output.is_dir():
        raise LedgerError("v4 reconstruction output root is invalid")
    output = output.resolve(strict=True)
    actual_files = _runtime_tree_files(output)
    if (
        receipt["output_root"] != str(output)
        or receipt["output_file_count"] != len(actual_files)
        or receipt["output_files"] != actual_files
        or receipt["output_tree_canonical_sha256"]
        != canonical_sha256(actual_files)
        or not isinstance(receipt["python_source_files_compiled"], int)
        or isinstance(receipt["python_source_files_compiled"], bool)
        or receipt["python_source_files_compiled"] <= 0
        or not isinstance(receipt["required_patched_paths"], list)
        or len(receipt["required_patched_paths"])
        != len(set(receipt["required_patched_paths"]))
    ):
        raise LedgerError("v4 reconstructed runtime tree bytes changed")
    return {
        **receipt,
        "receipt": {
            "path": str(receipt_path),
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        },
    }


def frozen_v4_source_identity(
    base_tree_root: str | Path,
    source_sha256s_path: str | Path,
    integration_patch_path: str | Path,
    upstream_lock_path: str | Path,
    reconstruction_receipt_path: str | Path,
    runtime_seal_receipt_path: str | Path,
    stage: str,
) -> dict[str, Any]:
    """Close official upstream, patch, reconstructed output, and runtime seal."""

    base_identity = frozen_base_source_identity(
        base_tree_root,
        source_sha256s_path,
        integration_patch_path,
        stage,
        verify_all_manifest_entries=True,
    )
    if base_identity["source_sha256s"]["sha256"] != V4_UPSTREAM_MANIFEST_SHA256:
        raise LedgerError("formal base manifest is not the authoritative v4 manifest")
    upstream_lock = _plain_file_record(
        _regular_absolute_file(str(upstream_lock_path), "v4 upstream lock")
    )
    if upstream_lock["sha256"] != V4_UPSTREAM_LOCK_SHA256:
        raise LedgerError("formal upstream lock is not the authoritative v4 lock")
    reconstructed = verify_v4_runtime_reconstruction_receipt(
        reconstruction_receipt_path,
        integration_patch_path=integration_patch_path,
    )
    if (
        reconstructed["source"]["source_root"] != base_identity["base_tree_root"]
        or reconstructed["source"]["lock"] != upstream_lock
        or reconstructed["source"]["manifest"]
        != {**base_identity["source_sha256s"], "file_count": 228}
    ):
        raise LedgerError("v4 receipt upstream identity differs from formal source")
    seal = verify_runtime_tree_seal(runtime_seal_receipt_path)
    if (
        seal["source_root"] != reconstructed["output_root"]
        or seal["file_count"] != reconstructed["output_file_count"]
        or seal["files"] != reconstructed["output_files"]
        or seal["tree_canonical_sha256"]
        != reconstructed["output_tree_canonical_sha256"]
    ):
        raise LedgerError("sealed runtime is not the reconstructed v4 output")
    return {
        "schema": V4_SOURCE_DERIVATION_SCHEMA,
        "status": "official_v4_reconstructed_and_sealed",
        "upstream": base_identity,
        "upstream_lock": upstream_lock,
        "reconstruction_receipt": reconstructed["receipt"],
        "reconstruction_payload_sha256": reconstructed["payload_sha256"],
        "reconstructed_output_root": reconstructed["output_root"],
        "reconstructed_tree_canonical_sha256": reconstructed[
            "output_tree_canonical_sha256"
        ],
        "runtime_seal_receipt": seal["receipt"],
        "old_v1_v2_v3_eligible_as_base": False,
    }


def seal_runtime_tree(source_root: str | Path, output_root: str | Path) -> Path:
    """Create a fresh read-only runtime copy and a detached content seal.

    The copy is populated with exclusive creates from bytes read through a
    no-follow descriptor.  Formal pods must mount this tree read-only and bind
    the immutable image ID as a second, external execution boundary.
    """

    source = Path(source_root)
    output = Path(output_root)
    if not source.is_absolute() or source.is_symlink() or not source.is_dir():
        raise LedgerError("runtime source root must be an absolute regular directory")
    source = source.resolve(strict=True)
    if not output.is_absolute() or output.exists() or output.is_symlink():
        raise LedgerError("runtime sealed output must be a fresh absolute path")
    output_parent = output.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    seal_path = output_parent / f"{output.name}.runtime_seal.json"
    if seal_path.exists() or seal_path.is_symlink():
        raise LedgerError("runtime seal receipt path is not fresh")
    output.mkdir(mode=0o700)
    try:
        source_records = _runtime_tree_files(source)
        for record in source_records:
            relative = Path(record["relative_path"])
            source_path = source / relative
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            _, payload = read_regular_file_once(
                source_path, f"runtime seal source {relative}"
            )
            if (
                len(payload) != record["bytes"]
                or hashlib.sha256(payload).hexdigest() != record["sha256"]
            ):
                raise LedgerError(f"runtime source changed during seal: {relative}")
            descriptor = os.open(
                destination,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                0o400,
            )
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(descriptor, view)
                    view = view[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        copied_records = _runtime_tree_files(output)
        if copied_records != source_records:
            raise LedgerError("sealed runtime copy differs from source tree")
        tree_sha = canonical_sha256(copied_records)
        seal = {
            "schema": RUNTIME_SEAL_SCHEMA,
            "status": "fresh_exclusive_copy_requires_read_only_pod_mount",
            "source_root": str(source),
            "sealed_root": str(output.resolve(strict=True)),
            "file_count": len(copied_records),
            "files": copied_records,
            "tree_canonical_sha256": tree_sha,
        }
        seal["payload_sha256"] = _lf_payload_sha256(seal, "payload_sha256")
        encoded = canonical_bytes(seal) + b"\n"
        descriptor = os.open(
            seal_path,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0),
            0o400,
        )
        try:
            os.write(descriptor, encoded)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return seal_path
    except BaseException:
        # This helper is used before formal authorization.  Preserve the failed
        # partial tree under its fresh path for diagnosis; never silently reuse.
        raise


def verify_runtime_tree_seal(path: str | Path) -> dict[str, Any]:
    seal_path, source = read_regular_file_once(path, "runtime tree seal")
    try:
        seal = json.loads(source)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LedgerError("runtime tree seal is not valid JSON") from exc
    expected = {
        "schema",
        "status",
        "source_root",
        "sealed_root",
        "file_count",
        "files",
        "tree_canonical_sha256",
        "payload_sha256",
    }
    if not isinstance(seal, dict):
        raise LedgerError("runtime tree seal root is not an object")
    _exact_keys(seal, expected, "runtime tree seal")
    root = Path(str(seal["sealed_root"]))
    if (
        seal["schema"] != RUNTIME_SEAL_SCHEMA
        or seal["status"]
        != "fresh_exclusive_copy_requires_read_only_pod_mount"
        or not root.is_absolute()
        or root.is_symlink()
        or not root.is_dir()
        or not _is_sha(seal["tree_canonical_sha256"])
        or not _is_sha(seal["payload_sha256"])
        or _lf_payload_sha256(seal, "payload_sha256") != seal["payload_sha256"]
    ):
        raise LedgerError("runtime tree seal identity/status is invalid")
    actual = _runtime_tree_files(root.resolve(strict=True))
    if (
        seal["file_count"] != len(actual)
        or seal["files"] != actual
        or canonical_sha256(actual) != seal["tree_canonical_sha256"]
    ):
        raise LedgerError("runtime sealed tree bytes changed")
    return {
        **seal,
        "receipt": {
            "path": str(seal_path),
            "bytes": len(source),
            "sha256": hashlib.sha256(source).hexdigest(),
        },
    }


def verify_formal_pod_spec(
    path: str | Path,
    *,
    expected_file_sha256: str,
    formal_launch_binding_path: str | Path,
    formal_launch_binding_sha256: str,
    expected_argv_sha256: str,
    sealed_runtime_root: str | Path,
    container_image_id: str,
    python_interpreter_path: str | Path,
    python_interpreter_sha256: str,
) -> dict[str, Any]:
    """Verify the root-approved direct-exec pod contract before submission.

    This is intentionally post-A: A's own file SHA cannot be embedded in A.
    The orchestrator freezes and approves this pod file separately, then calls
    this verifier with literals that did not come from the candidate YAML.
    """

    if not all(
        _is_sha(value)
        for value in (
            expected_file_sha256,
            formal_launch_binding_sha256,
            expected_argv_sha256,
        )
    ):
        raise LedgerError("formal pod external SHA literals are malformed")
    pod_path, source = read_regular_file_once(path, "formal pod specification")
    if hashlib.sha256(source).hexdigest() != expected_file_sha256:
        raise LedgerError("formal pod differs from root-approved file SHA")
    try:
        pod = yaml.safe_load(source)
    except yaml.YAMLError as exc:
        raise LedgerError("formal pod YAML cannot be parsed") from exc
    if not isinstance(pod, dict) or pod.get("kind") != "Pod":
        raise LedgerError("formal pod must be one Kubernetes Pod object")
    spec = pod.get("spec")
    containers = spec.get("containers") if isinstance(spec, dict) else None
    if (
        not isinstance(spec, dict)
        or spec.get("restartPolicy") != "Never"
        or not isinstance(containers, list)
        or len(containers) != 1
        or not isinstance(containers[0], dict)
    ):
        raise LedgerError("formal pod execution shape is invalid")
    container = containers[0]
    command = container.get("command")
    args = container.get("args")
    interpreter = Path(python_interpreter_path)
    if (
        not isinstance(command, list)
        or len(command) != 1
        or not isinstance(command[0], str)
        or not Path(command[0]).is_absolute()
        or not interpreter.is_absolute()
        or command[0] != str(interpreter)
        or not _is_sha(python_interpreter_sha256)
        or not isinstance(args, list)
        or len(args) < 2
        or any(not isinstance(value, str) or not value for value in args)
    ):
        raise LedgerError("formal pod must directly exec Python with list argv")
    root = Path(sealed_runtime_root)
    entrypoint = Path(args[0])
    if (
        not root.is_absolute()
        or not entrypoint.is_absolute()
        or entrypoint != root / "train.py"
    ):
        raise LedgerError("formal pod entrypoint is not sealed_root/train.py")
    process_argv = args[1:]

    def occurrences(flag: str) -> list[int]:
        return [
            index
            for index, value in enumerate(process_argv)
            if value == flag or value.startswith(f"{flag}=")
        ]

    counts = {flag: len(occurrences(flag)) for flag in FORMAL_SENSITIVE_FLAGS}
    if any(count != 1 for count in counts.values()):
        raise LedgerError(f"formal pod sensitive flags must be unique: {counts}")

    def flag_value(flag: str) -> str:
        index = occurrences(flag)[0]
        value = process_argv[index]
        if value == flag:
            if index + 1 >= len(process_argv) or process_argv[index + 1].startswith("--"):
                raise LedgerError(f"formal pod flag {flag} has no value")
            return process_argv[index + 1]
        return value.split("=", 1)[1]

    normalized = list(process_argv)
    digest_index = occurrences("--expected-formal-argv-sha256")[0]
    if normalized[digest_index] == "--expected-formal-argv-sha256":
        del normalized[digest_index : digest_index + 2]
    else:
        del normalized[digest_index]
    actual_argv_sha = canonical_sha256(normalized)
    binding_path = Path(formal_launch_binding_path)
    if (
        flag_value("--formal-launch-binding") != str(binding_path)
        or flag_value("--expected-formal-launch-binding-sha256")
        != formal_launch_binding_sha256
        or flag_value("--expected-formal-argv-sha256") != expected_argv_sha256
        or actual_argv_sha != expected_argv_sha256
        or flag_value("--seed") != "0"
    ):
        raise LedgerError("formal pod A/seed/argv literals differ")
    if not isinstance(container_image_id, str) or not (
        container_image_id.startswith("sha256:") and _is_sha(container_image_id[7:])
    ):
        raise LedgerError("formal pod image ID literal is malformed")
    image = container.get("image")
    if not isinstance(image, str) or not image.endswith(f"@{container_image_id}"):
        raise LedgerError("formal pod image is not pinned by the approved digest")
    mounts = container.get("volumeMounts")
    if not isinstance(mounts, list) or not any(
        isinstance(mount, dict)
        and mount.get("mountPath") == str(root)
        and mount.get("readOnly") is True
        for mount in mounts
    ):
        raise LedgerError("formal pod lacks the sealed runtime read-only mount")
    environment = container.get("env")
    env_map = {
        item.get("name"): item.get("value")
        for item in environment
        if isinstance(item, dict)
    } if isinstance(environment, list) else {}
    if env_map.get("PYTHONHASHSEED") != "0" or env_map.get(
        "ANEWOMNI_FORMAL_IMAGE_ID"
    ) != container_image_id or env_map.get("ANEWOMNI_RUNTIME_SEALED_ROOT") != str(root):
        raise LedgerError("formal pod deterministic/runtime identity env differs")
    return {
        "pod_spec": {
            "path": str(pod_path),
            "bytes": len(source),
            "sha256": expected_file_sha256,
            "canonical_content_sha256": canonical_sha256(pod),
        },
        "formal_launch_binding_path": str(binding_path),
        "formal_launch_binding_sha256": formal_launch_binding_sha256,
        "process_argv": process_argv,
        "argv_without_digest_flag_canonical_sha256": actual_argv_sha,
        "container_image_id": container_image_id,
        "python_interpreter": {
            "path": str(interpreter),
            "sha256": python_interpreter_sha256,
        },
        "sealed_runtime_root": str(root),
        "sealed_runtime_mount_read_only": True,
    }


def _string_list(value: Any, field: str) -> list[str]:
    if (
        not isinstance(value, list)
        or any(not isinstance(item, str) or not item for item in value)
        or len(value) != len(set(value))
    ):
        raise LedgerError(f"{field} must be a unique non-empty string list")
    return list(value)


def frozen_validation_identity(
    new_mg_dev_manifest_path: str | Path,
    frozen_batch_manifest_path: str | Path,
) -> dict[str, Any]:
    """Bind new-MG dev membership and the exact loaded validation pairing."""

    new_path = _regular_absolute_file(
        str(new_mg_dev_manifest_path), "new_mg_dev validation manifest"
    )
    frozen_path = _regular_absolute_file(
        str(frozen_batch_manifest_path), "frozen validation batch manifest"
    )
    new_manifest = load_json(new_path)
    if (
        not isinstance(new_manifest, dict)
        or new_manifest.get("schema")
        != "anewomni.molecular_glue.sample_manifest.v1"
        or new_manifest.get("status") != "frozen"
        or new_manifest.get("role") != "new_mg_dev_manifest"
    ):
        raise LedgerError("new_mg_dev validation manifest identity is invalid")
    expected_sample_ids = _string_list(
        new_manifest.get("sample_ids"), "new_mg_dev_manifest.sample_ids"
    )
    frozen = load_json(frozen_path)
    if not isinstance(frozen, dict) or frozen.get("schema") != (
        "anewomni.frozen_batches.v1"
    ):
        raise LedgerError("validation batch manifest is not frozen-batches v1")
    declared_payload = frozen.get("manifest_payload_sha256")
    frozen_payload = dict(frozen)
    frozen_payload.pop("manifest_payload_sha256", None)
    if (
        not _is_sha(declared_payload)
        or canonical_sha256(frozen_payload) != declared_payload
    ):
        raise LedgerError("validation batch manifest payload SHA is invalid")
    sweeps = frozen.get("sweeps")
    if not isinstance(sweeps, list) or len(sweeps) != 1:
        raise LedgerError("new_mg_dev validation must contain exactly one sweep")
    sweep = sweeps[0]
    batches = sweep.get("batches") if isinstance(sweep, dict) else None
    if not isinstance(batches, list) or not batches:
        raise LedgerError("new_mg_dev validation sweep has no batches")
    records: list[dict[str, Any]] = []
    pairing_lines: list[str] = []
    observed_sample_ids: list[str] = []
    observed_pair_ids: list[str] = []
    for index, batch in enumerate(batches):
        if not isinstance(batch, dict):
            raise LedgerError(f"validation batch {index} is malformed")
        batch_id = batch.get("batch_id")
        group_id = batch.get("batch_group_id")
        pair_ids = batch.get("pair_ids")
        sample_keys = batch.get("sample_keys")
        if (
            not isinstance(batch_id, str)
            or not batch_id
            or not isinstance(group_id, str)
            or not group_id
            or not isinstance(pair_ids, list)
            or not isinstance(sample_keys, list)
            or not pair_ids
            or len(pair_ids) != len(sample_keys)
            or any(not isinstance(item, str) or not item for item in pair_ids)
            or any(not isinstance(item, str) or "@" not in item for item in sample_keys)
        ):
            raise LedgerError(f"validation batch {index} pairing shape is invalid")
        record = {
            "batch_id": batch_id,
            "batch_group_id": group_id,
            "pair_ids": list(pair_ids),
            "sample_keys": list(sample_keys),
        }
        records.append(record)
        pairing_lines.append(
            "\t".join([batch_id, group_id, ",".join(pair_ids)])
        )
        observed_pair_ids.extend(pair_ids)
        observed_sample_ids.extend(key.rsplit("@", 1)[0] for key in sample_keys)
    if len(observed_pair_ids) != len(set(observed_pair_ids)):
        raise LedgerError("validation pairing repeats pair IDs")
    if len(observed_sample_ids) != len(set(observed_sample_ids)):
        raise LedgerError("validation pairing repeats sample IDs")
    if set(observed_sample_ids) != set(expected_sample_ids):
        raise LedgerError(
            "frozen validation samples differ from execution new_mg_dev manifest"
        )
    pairing_sha = sha256_lines(pairing_lines)
    if frozen.get("pairing_sha256") != pairing_sha:
        raise LedgerError("validation pairing SHA differs from frozen records")
    pairing_map_path = _regular_absolute_file(
        frozen.get("pairing_map_path"), "validation pairing map"
    )
    pairing_map = _plain_file_record(pairing_map_path)
    if frozen.get("pairing_map_sha256") != pairing_map["sha256"]:
        raise LedgerError("validation pairing-map SHA differs")
    return {
        "new_mg_dev_manifest": _plain_file_record(new_path),
        "new_mg_dev_sample_ids": expected_sample_ids,
        "frozen_batch_manifest": {
            **_plain_file_record(frozen_path),
            "manifest_payload_sha256": declared_payload,
        },
        "pairing_map": pairing_map,
        "pairing_sha256": pairing_sha,
        "pairing_records": records,
        "pairing_records_canonical_sha256": canonical_sha256(records),
    }


def verify_authorized_ledger_artifact(
    ledger_path: str | Path,
    *,
    expected_file_sha256: str,
    expected_canonical_sha256: str,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Verify one ledger against hashes supplied by an external authorization.

    ``verify_ledger`` deliberately proves internal scientific consistency.  It
    cannot decide which internally consistent ledger was authorized.  Callers
    such as evaluation must therefore obtain both expected hashes from a
    separately frozen authorization receipt and use this entry point instead
    of accepting hashes embedded only in the candidate ledger itself.
    """

    if not _is_sha(expected_file_sha256) or not _is_sha(
        expected_canonical_sha256
    ):
        raise LedgerError("authorized ledger hashes are malformed")
    path = _regular_absolute_file(str(ledger_path), "authorized ledger")
    actual_file_sha = sha256_file(path)
    if actual_file_sha != expected_file_sha256:
        raise LedgerError(
            "ledger file SHA differs from the external authorization receipt"
        )
    document = load_json(path)
    actual_canonical_sha = verify_ledger(document, verify_files=verify_files)
    if actual_canonical_sha != expected_canonical_sha256:
        raise LedgerError(
            "ledger canonical SHA differs from the external authorization receipt"
        )
    return document


def _lf_payload_sha256(value: Mapping[str, Any], field: str) -> str:
    payload = dict(value)
    payload.pop(field, None)
    return hashlib.sha256(canonical_bytes(payload) + b"\n").hexdigest()


def _load_launch_file_record(
    value: Any,
    field: str,
    *,
    payload_field: str | None = None,
    extra_fields: Iterable[str] = (),
) -> tuple[Path, dict[str, Any] | None]:
    expected = {"path", "bytes", "sha256", *extra_fields}
    if payload_field is not None:
        expected.add(payload_field)
    if not isinstance(value, dict):
        raise LedgerError(f"launch receipt {field} record must be an object")
    _exact_keys(value, expected, f"launch receipt {field}")
    path, source = read_regular_file_once(
        value["path"], f"launch receipt {field}.path"
    )
    size = _strict_int(value["bytes"], f"launch receipt {field}.bytes", 1)
    if not _is_sha(value["sha256"]):
        raise LedgerError(f"launch receipt {field}.sha256 is malformed")
    if len(source) != size or hashlib.sha256(source).hexdigest() != value["sha256"]:
        raise LedgerError(f"launch receipt {field} bytes/SHA changed")
    document: dict[str, Any] | None = None
    if payload_field is not None:
        if not _is_sha(value[payload_field]):
            raise LedgerError(
                f"launch receipt {field}.{payload_field} is malformed"
            )
        try:
            loaded = json.loads(source)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerError(
                f"launch receipt {field} JSON cannot be parsed"
            ) from exc
        if not isinstance(loaded, dict):
            raise LedgerError(f"launch receipt {field} document is not an object")
        if (
            loaded.get(payload_field) != value[payload_field]
            or _lf_payload_sha256(loaded, payload_field) != value[payload_field]
        ):
            raise LedgerError(f"launch receipt {field} payload SHA changed")
        document = loaded
    return path, document


def _load_bound_python_module(path: Path, role: str) -> Any:
    """Compile and execute the exact bytes read through one secure descriptor."""

    resolved, source = read_regular_file_once(path, role)
    module_name = (
        f"_anewomni_bound_{hashlib.sha256(source).hexdigest()}_"
        f"{hashlib.sha256(str(resolved).encode()).hexdigest()}"
    )
    module = types.ModuleType(module_name)
    module.__file__ = str(resolved)
    module.__package__ = ""
    parent = str(path.parent)
    inserted = parent not in sys.path
    if inserted:
        sys.path.insert(0, parent)
    try:
        code = compile(source, str(resolved), "exec", dont_inherit=True)
        exec(code, module.__dict__)
    except Exception as exc:
        raise LedgerError(f"cannot import bound Python verifier {role}: {exc}") from exc
    finally:
        if inserted:
            try:
                sys.path.remove(parent)
            except ValueError:
                pass
    return module


def _verify_launch_authorization_prerequisites(
    value: Any,
) -> dict[str, Any]:
    """Re-run execution and old-domain authoritative preflight verifiers."""

    expected = {
        "issuer",
        "execution_static_preflight_verifier",
        "old_authoritative_verifier",
        "execution_binding",
        "execution_inventory",
        "execution_static_preflight",
        "old_final_gate",
        "old_authoritative_verification",
    }
    if not isinstance(value, dict):
        raise LedgerError("formal launch authorization_prerequisites is malformed")
    _exact_keys(value, expected, "formal launch authorization_prerequisites")

    plain_paths: dict[str, Path] = {}
    for name in (
        "issuer",
        "execution_static_preflight_verifier",
        "old_authoritative_verifier",
        "execution_binding",
    ):
        path, _ = _load_launch_file_record(value[name], f"prerequisite.{name}")
        plain_paths[name] = path
    inventory_path, inventory = _load_launch_file_record(
        value["execution_inventory"],
        "prerequisite.execution_inventory",
        payload_field="inventory_payload_sha256",
    )
    static_path, static_receipt = _load_launch_file_record(
        value["execution_static_preflight"],
        "prerequisite.execution_static_preflight",
        payload_field="receipt_payload_sha256",
    )
    old_gate_path, old_gate = _load_launch_file_record(
        value["old_final_gate"],
        "prerequisite.old_final_gate",
        payload_field="payload_sha256",
    )
    if inventory is None or static_receipt is None or old_gate is None:
        raise LedgerError("formal launch prerequisite JSON was not loaded")
    if (
        old_gate.get("schema") != OLD_FINAL_GATE_SCHEMA
        or old_gate.get("status")
        != "passed_old_proxy_bundle_not_gpu_authorization"
        or old_gate.get("formal_25_run_launch_authorized") is not False
        or old_gate.get("production_group_profile")
        != {
            "schema": OLD_PRODUCTION_GROUP_PROFILE_SCHEMA,
            "canonical_sha256": OLD_PRODUCTION_GROUP_PROFILE_SHA256,
        }
    ):
        raise LedgerError("old final gate production profile/status is invalid")

    binding = load_json(plain_paths["execution_binding"])
    if not isinstance(binding, dict) or set(binding) != {
        "schema",
        "study_id",
        "seed",
        "artifacts",
    }:
        raise LedgerError("formal launch execution binding is malformed")
    artifacts = binding.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise LedgerError("formal launch execution artifacts are absent")
    for role, record in artifacts.items():
        if not isinstance(role, str) or not role or not isinstance(record, dict):
            raise LedgerError("formal launch execution artifact record is malformed")
        artifact_path, _ = _load_launch_file_record(
            record, f"execution_binding.artifacts.{role}"
        )
        if str(artifact_path) != os.path.realpath(record["path"]):
            raise LedgerError(f"execution artifact {role} path is not canonical")

    static_keys = {
        "schema",
        "status",
        "started_at_utc",
        "finished_at_utc",
        "binding_path",
        "inventory_path",
        "checks",
        "errors",
        "static_input_preflight_passed",
        "gpu_launch_authorized",
        "live_allocation_preflight_required",
        "notes",
        "receipt_payload_sha256",
    }
    if set(static_receipt) != static_keys:
        raise LedgerError("execution static-preflight receipt fields changed")
    checks = static_receipt.get("checks")
    if (
        static_receipt.get("schema") != EXECUTION_PREFLIGHT_RECEIPT_SCHEMA
        or static_receipt.get("status") != "passed_static_inputs_only"
        or static_receipt.get("static_input_preflight_passed") is not True
        or static_receipt.get("gpu_launch_authorized") is not False
        or static_receipt.get("errors") != []
        or static_receipt.get("binding_path")
        != str(plain_paths["execution_binding"])
        or static_receipt.get("inventory_path") != str(inventory_path)
        or not isinstance(checks, list)
        or not checks
        or any(
            not isinstance(check, dict)
            or set(check) != {"name", "status"}
            or check.get("status") != "passed"
            for check in checks
        )
    ):
        raise LedgerError("execution static-preflight evidence did not pass exactly")
    check_names = [check["name"] for check in checks]
    if (
        len(check_names) != len(set(check_names))
        or "inventory_and_25_configs" not in check_names
        or "old_proxy_authoritative_read_only_reverification" not in check_names
    ):
        raise LedgerError("execution static-preflight required checks are absent")

    bound_old_gate = artifacts.get("old_proxy_final_gate_receipt")
    bound_old_verifier = artifacts.get("old_proxy_final_verifier_code")
    if (
        bound_old_gate
        != {
            "path": str(old_gate_path),
            "bytes": value["old_final_gate"]["bytes"],
            "sha256": value["old_final_gate"]["sha256"],
        }
        or bound_old_verifier
        != {
            "path": str(plain_paths["old_authoritative_verifier"]),
            "bytes": value["old_authoritative_verifier"]["bytes"],
            "sha256": value["old_authoritative_verifier"]["sha256"],
        }
    ):
        raise LedgerError("old final gate/verifier differs from execution binding")

    preflight_module = _load_bound_python_module(
        plain_paths["execution_static_preflight_verifier"],
        "execution static-preflight verifier",
    )
    old_api = getattr(
        preflight_module,
        "authoritative_verify_existing_old_proxy_bundle",
        None,
    )
    if not callable(old_api):
        raise LedgerError(
            "bound execution verifier lacks authoritative old-bundle loader"
        )
    closure_roles = (
        "old_proxy_manifest_builder_code",
        "old_proxy_overlap_auditor_code",
        "old_proxy_exclusion_sealer_code",
        "old_proxy_final_verifier_code",
    )
    try:
        old_code_closure = {role: artifacts[role] for role in closure_roles}
    except KeyError as exc:
        raise LedgerError(f"old authoritative code closure is absent: {exc}") from exc
    try:
        recomputed_old = old_api(old_gate_path, old_code_closure)
    except Exception as exc:
        raise LedgerError(f"authoritative old bundle verification failed: {exc}") from exc
    old_evidence = value["old_authoritative_verification"]
    if (
        recomputed_old != old_gate
        or not isinstance(old_evidence, dict)
        or old_evidence
        != {
            "api": "verify_existing_bundle_from_receipt",
            "verified_final_gate_payload_sha256": old_gate["payload_sha256"],
        }
    ):
        raise LedgerError("old authoritative recomputation/evidence differs")

    preflight_api = getattr(preflight_module, "evaluate_preflight", None)
    if not callable(preflight_api):
        raise LedgerError("bound execution verifier lacks evaluate_preflight")
    try:
        recomputed_preflight = preflight_api(
            plain_paths["execution_binding"], inventory_path
        )
    except Exception as exc:
        raise LedgerError(f"authoritative execution preflight failed: {exc}") from exc
    recomputed_checks = recomputed_preflight.get("checks")
    if (
        recomputed_preflight.get("schema") != EXECUTION_PREFLIGHT_RECEIPT_SCHEMA
        or recomputed_preflight.get("static_input_preflight_passed") is not True
        or recomputed_preflight.get("status") != "passed_static_inputs_only"
        or recomputed_preflight.get("errors") != []
        or not isinstance(recomputed_checks, list)
        or [check.get("name") for check in recomputed_checks] != check_names
        or any(check.get("status") != "passed" for check in recomputed_checks)
    ):
        raise LedgerError("authoritative execution static preflight did not pass")

    return {
        "binding": binding,
        "inventory": inventory,
        "inventory_path": inventory_path,
        "static_receipt_path": static_path,
        "old_gate": old_gate,
        "old_gate_path": old_gate_path,
    }


def verify_formal_launch_authorization_receipt(
    path: str | Path, *, verify_files: bool = True
) -> dict[str, Any]:
    """Verify the single end-to-end authorization consumed by evaluation.

    The caller still binds this receipt file by SHA in its immutable evaluation
    binding.  This function owns every field inside the receipt and recursively
    checks the execution config, input, materialization receipt, authorized
    ledger, start checkpoint, exact LR, and old-manifest/composite alignment.
    """

    receipt_path = _regular_absolute_file(str(path), "formal launch receipt")
    receipt = load_json(receipt_path)
    if not isinstance(receipt, dict):
        raise LedgerError("formal launch receipt root must be an object")
    top_keys = {
        "schema",
        "status",
        "created_at_utc",
        "run_id",
        "stage",
        "seed",
        "attempt_id",
        "authorization_prerequisites",
        "execution_config",
        "source_aware_input",
        "materialization_receipt",
        "train_ledger",
        "start_checkpoint",
        "optimization",
        "validation",
        "training_config",
        "attempt_output",
        "runtime",
        "old_rehearsal",
        "resume_policy",
        "gpu_launch_authorized",
        "receipt_payload_sha256",
    }
    _exact_keys(receipt, top_keys, "formal launch receipt")
    if (
        receipt["schema"] != FORMAL_LAUNCH_RECEIPT_SCHEMA
        or receipt["status"] != "authorized"
        or receipt["gpu_launch_authorized"] is not True
        or receipt["seed"] != SEED
        or isinstance(receipt["seed"], bool)
        or not _is_sha(receipt["receipt_payload_sha256"])
        or _lf_payload_sha256(receipt, "receipt_payload_sha256")
        != receipt["receipt_payload_sha256"]
    ):
        raise LedgerError("formal launch receipt status/payload authorization is invalid")
    run_id = receipt["run_id"]
    attempt_id = receipt["attempt_id"]
    stage = receipt["stage"]
    safe_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    if (
        not isinstance(run_id, str)
        or not run_id
        or set(run_id) - safe_chars
        or not isinstance(attempt_id, str)
        or not attempt_id
        or set(attempt_id) - safe_chars
        or stage not in {"vae", "ldm"}
    ):
        raise LedgerError("formal launch run/stage/attempt identity is invalid")
    if receipt["resume_policy"] != {
        "checkpoint_resume_allowed": False,
        "crash_recovery": "fresh_attempt_from_bound_base_checkpoint",
        "preserve_interrupted_attempt": True,
    }:
        raise LedgerError("formal launch resume policy must be fresh-attempt-only")

    prerequisites = _verify_launch_authorization_prerequisites(
        receipt["authorization_prerequisites"]
    )

    execution_path, execution = _load_launch_file_record(
        receipt["execution_config"],
        "execution_config",
        payload_field="config_payload_sha256",
    )
    input_path, _ = _load_launch_file_record(
        receipt["source_aware_input"],
        "source_aware_input",
        extra_fields=("canonical_sha256",),
    )
    materialization_path, materialization = _load_launch_file_record(
        receipt["materialization_receipt"],
        "materialization_receipt",
        payload_field="receipt_payload_sha256",
    )
    ledger_record = receipt["train_ledger"]
    if not isinstance(ledger_record, dict):
        raise LedgerError("formal launch train_ledger record must be an object")
    _exact_keys(
        ledger_record,
        {"path", "bytes", "sha256", "canonical_sha256"},
        "formal launch train_ledger",
    )
    if not _is_sha(ledger_record["canonical_sha256"]):
        raise LedgerError("formal launch train_ledger canonical SHA is malformed")
    ledger_path = _regular_absolute_file(
        ledger_record["path"], "formal launch train_ledger.path"
    )
    if (
        ledger_path.stat().st_size
        != _strict_int(
            ledger_record["bytes"], "formal launch train_ledger.bytes", 1
        )
    ):
        raise LedgerError("formal launch train_ledger byte count changed")
    ledger = verify_authorized_ledger_artifact(
        ledger_path,
        expected_file_sha256=ledger_record["sha256"],
        expected_canonical_sha256=ledger_record["canonical_sha256"],
        verify_files=verify_files,
    )
    if execution is None or materialization is None:
        raise LedgerError("formal launch bound JSON documents were not loaded")
    if (
        execution.get("schema") != "anewomni.molecular_glue.run_config.v1"
        or execution.get("run_id") != run_id
        or execution.get("layer") != stage
        or execution.get("seed") != 0
    ):
        raise LedgerError("formal launch execution identity differs")
    binding = prerequisites["binding"]
    inventory = prerequisites["inventory"]
    binding_sha = hashlib.sha256(canonical_bytes(binding) + b"\n").hexdigest()
    inventory_configs = inventory.get("configs")
    matching_config_records = [
        record
        for record in inventory_configs
        if isinstance(record, dict)
        and os.path.realpath(str(record.get("path", ""))) == str(execution_path)
    ] if isinstance(inventory_configs, list) else []
    if (
        execution.get("artifact_bindings") != binding.get("artifacts")
        or execution.get("binding_sha256") != binding_sha
        or len(matching_config_records) != 1
        or matching_config_records[0].get("sha256")
        != receipt["execution_config"]["sha256"]
        or matching_config_records[0].get("bytes")
        != receipt["execution_config"]["bytes"]
        or matching_config_records[0].get("config_payload_sha256")
        != execution.get("config_payload_sha256")
        or matching_config_records[0].get("run_id") != run_id
        or matching_config_records[0].get("layer") != stage
    ):
        raise LedgerError(
            "formal launch execution config is not the static-preflight inventory config"
        )
    if (
        ledger.get("run_id") != run_id
        or ledger.get("stage") != stage
        or ledger.get("seed") != SEED
        or isinstance(ledger.get("seed"), bool)
    ):
        raise LedgerError("formal launch ledger identity differs")

    input_document = load_json(input_path)
    normalized_input = normalize_input(input_document, verify_files=verify_files)
    input_record = receipt["source_aware_input"]
    if not isinstance(input_record, dict):
        raise LedgerError("formal launch source_aware_input record is malformed")
    if set(input_record) != {"path", "bytes", "sha256", "canonical_sha256"}:
        raise LedgerError("formal launch source_aware_input fields are not exact")
    if (
        not _is_sha(input_record["canonical_sha256"])
        or canonical_sha256(normalized_input) != input_record["canonical_sha256"]
        or ledger.get("input_canonical_sha256") != input_record["canonical_sha256"]
        or normalized_input["run_id"] != run_id
        or normalized_input["stage"] != stage
        or normalized_input["seed"] != SEED
    ):
        raise LedgerError("formal launch input canonical/identity binding differs")

    materialization_keys = {
        "schema",
        "status",
        "created_at_utc",
        "run_id",
        "stage",
        "seed",
        "input",
        "ledger",
        "actual_R",
        "batch_count",
        "curve_point_labels",
        "formal_v2_execution_budget_cross_validation",
        "gpu_launch_authorized",
        "receipt_payload_sha256",
    }
    if set(materialization) != materialization_keys:
        raise LedgerError("materialization receipt fields changed")
    if (
        materialization.get("schema")
        != "anewomni.mg.run_ledger_materialization_receipt.v2"
        or materialization.get("status")
        != "materialized_cpu_only_gpu_not_started"
        or materialization.get("run_id") != run_id
        or materialization.get("stage") != stage
        or materialization.get("seed") != 0
        or materialization.get("gpu_launch_authorized") is not False
        or not isinstance(materialization.get("input"), dict)
        or os.path.realpath(materialization["input"].get("path", ""))
        != str(input_path)
        or materialization["input"].get("sha256") != sha256_file(input_path)
        or not isinstance(materialization.get("ledger"), dict)
        or os.path.realpath(materialization["ledger"].get("path", ""))
        != str(ledger_path)
        or materialization["ledger"].get("file_sha256")
        != ledger_record["sha256"]
        or materialization["ledger"].get("canonical_sha256")
        != ledger_record["canonical_sha256"]
        or materialization.get("batch_count") != len(ledger["batches"])
        or materialization.get("curve_point_labels")
        != ledger["curve_point_labels"]
    ):
        raise LedgerError("materialization receipt does not bind this exact bundle")

    metadata = ledger.get("metadata")
    if not isinstance(metadata, dict):
        raise LedgerError("authorized ledger metadata is malformed")
    execution_metadata = metadata.get("execution_run_config")
    execution_cross = metadata.get("execution_budget_cross_validation")
    if (
        execution_metadata
        != {
            "path": str(execution_path),
            "sha256": sha256_file(execution_path),
            "config_payload_sha256": execution["config_payload_sha256"],
        }
        or not isinstance(execution_cross, dict)
        or materialization.get("formal_v2_execution_budget_cross_validation")
        != execution_cross
    ):
        raise LedgerError("execution config/input/materialization cross-binding differs")

    optimization = receipt["optimization"]
    if not isinstance(optimization, dict) or set(optimization) != {
        "learning_rate_decimal"
    }:
        raise LedgerError("formal launch optimization fields are not exact")
    try:
        launch_lr = Decimal(optimization["learning_rate_decimal"])
        execution_lr = Decimal(str(execution["optimization"]["learning_rate"]))
        ledger_lr = Decimal(str(execution_cross["optimization"]["learning_rate"]))
    except (KeyError, TypeError, InvalidOperation) as exc:
        raise LedgerError("formal launch learning rate binding is invalid") from exc
    if (
        not launch_lr.is_finite()
        or launch_lr <= 0
        or launch_lr != execution_lr
        or launch_lr != ledger_lr
    ):
        raise LedgerError("formal launch learning rate differs end to end")

    start = receipt["start_checkpoint"]
    if not isinstance(start, dict) or set(start) != {
        "role",
        "path",
        "bytes",
        "sha256",
    }:
        raise LedgerError("formal launch start_checkpoint fields are not exact")
    start_path = _regular_absolute_file(
        start["path"], "formal launch start_checkpoint.path"
    )
    start_role = "vae_base_checkpoint" if stage == "vae" else "ldm_base_checkpoint"
    start_cross = execution_cross.get("start_checkpoint")
    execution_artifacts = execution.get("artifact_bindings")
    if (
        start["role"] != start_role
        or execution.get("start_checkpoint_role") != start_role
        or start_path.stat().st_size != start["bytes"]
        or sha256_file(start_path) != start["sha256"]
        or not isinstance(execution_artifacts, dict)
        or execution_artifacts.get(start_role, {}).get("sha256") != start["sha256"]
        or start_cross
        != {
            "role": start_role,
            "sha256": start["sha256"],
            "bytes": start["bytes"],
            "paths": {
                "execution_path": execution_artifacts[start_role]["path"],
                "runtime_path": str(start_path),
            },
        }
    ):
        raise LedgerError("formal launch start checkpoint differs end to end")

    validation = receipt["validation"]
    if not isinstance(validation, dict):
        raise LedgerError("formal launch validation identity is malformed")
    _exact_keys(
        validation,
        {
            "new_mg_dev_manifest",
            "new_mg_dev_sample_ids",
            "frozen_batch_manifest",
            "pairing_map",
            "pairing_sha256",
            "pairing_records",
            "pairing_records_canonical_sha256",
        },
        "formal launch validation",
    )
    new_dev_path, _ = _load_launch_file_record(
        validation["new_mg_dev_manifest"], "validation.new_mg_dev_manifest"
    )
    frozen_valid_path, _ = _load_launch_file_record(
        validation["frozen_batch_manifest"],
        "validation.frozen_batch_manifest",
        extra_fields=("manifest_payload_sha256",),
    )
    recomputed_validation = frozen_validation_identity(
        new_dev_path, frozen_valid_path
    )
    if validation != recomputed_validation:
        raise LedgerError("formal launch validation manifest/pairing differs")
    if execution_artifacts.get("new_mg_dev_manifest") != validation[
        "new_mg_dev_manifest"
    ]:
        raise LedgerError(
            "formal launch validation is not the execution-bound new_mg_dev"
        )

    training_record = receipt["training_config"]
    training_path, _ = _load_launch_file_record(
        training_record,
        "training_config",
        extra_fields=("canonical_content_sha256",),
    )
    training_config, training_canonical_sha = load_canonical_training_yaml(
        training_path
    )
    if training_record["canonical_content_sha256"] != training_canonical_sha:
        raise LedgerError("formal launch canonical training YAML differs")
    trainer_section = training_config.get("trainer")
    trainer_config = (
        trainer_section.get("config") if isinstance(trainer_section, dict) else None
    )
    model_section = training_config.get("model")
    dataset_section = training_config.get("dataset")
    if not all(
        isinstance(value, dict)
        for value in (trainer_section, trainer_config, model_section, dataset_section)
    ):
        raise LedgerError("formal launch training YAML sections are incomplete")
    if any(
        name in trainer_config
        for name in (
            "formal_launch_binding_path",
            "expected_formal_launch_binding_sha256",
        )
    ):
        raise LedgerError(
            "root launch-binding path/SHA must not be self-reported by YAML"
        )

    attempt_output = receipt["attempt_output"]
    if not isinstance(attempt_output, dict):
        raise LedgerError("formal launch attempt output is malformed")
    _exact_keys(
        attempt_output,
        {
            "base_save_dir",
            "save_dir",
            "version",
            "claim_path",
            "fresh_at_issuance",
        },
        "formal launch attempt output",
    )
    base_save_dir = Path(str(attempt_output["base_save_dir"]))
    save_dir = Path(str(attempt_output["save_dir"]))
    claim_path = Path(str(attempt_output["claim_path"]))
    if (
        not base_save_dir.is_absolute()
        or not save_dir.is_absolute()
        or not claim_path.is_absolute()
        or ".." in base_save_dir.parts
        or ".." in save_dir.parts
        or ".." in claim_path.parts
        or attempt_output["version"] != 0
        or isinstance(attempt_output["version"], bool)
        or attempt_output["fresh_at_issuance"] is not True
        or save_dir != base_save_dir / "version_0"
        or claim_path != save_dir / ATTEMPT_CLAIM_FILENAME
    ):
        raise LedgerError("formal launch fresh attempt output identity is invalid")

    runtime = receipt["runtime"]
    if not isinstance(runtime, dict):
        raise LedgerError("formal launch runtime identity is malformed")
    _exact_keys(
        runtime,
        {
            "stage_contract",
            "code",
            "code_relative_paths",
            "sealed_tree",
            "container_image_id",
            "python_interpreter",
            "source_derivation",
            "execution_alignment",
        },
        "formal launch runtime",
    )
    expected_stage_contract = {"stage": stage, **STAGE_RUNTIME_CLASSES[stage]}
    if runtime["stage_contract"] != expected_stage_contract:
        raise LedgerError("formal launch model/trainer class stage mapping differs")
    runtime_code = runtime["code"]
    if not isinstance(runtime_code, dict) or set(runtime_code) != set(
        RUNTIME_CODE_ROLES
    ):
        raise LedgerError("formal launch runtime code roles/order differ")
    for role in RUNTIME_CODE_ROLES:
        _load_launch_file_record(runtime_code[role], f"runtime.code.{role}")
    relative_paths = runtime["code_relative_paths"]
    if (
        not isinstance(relative_paths, dict)
        or set(relative_paths) != set(RUNTIME_CODE_ROLES)
        or any(
            not isinstance(value, str)
            or not value
            or Path(value).is_absolute()
            or ".." in Path(value).parts
            for value in relative_paths.values()
        )
    ):
        raise LedgerError("formal launch runtime relative code paths are invalid")
    sealed_identity = runtime["sealed_tree"]
    if not isinstance(sealed_identity, dict):
        raise LedgerError("formal launch sealed runtime identity is malformed")
    _exact_keys(
        sealed_identity,
        {
            "receipt",
            "sealed_root",
            "file_count",
            "tree_canonical_sha256",
            "pod_mount_read_only_required",
        },
        "formal launch sealed runtime identity",
    )
    seal_receipt_path, _ = _load_launch_file_record(
        sealed_identity["receipt"], "runtime.sealed_tree.receipt"
    )
    recomputed_seal = verify_runtime_tree_seal(seal_receipt_path)
    if sealed_identity != {
        "receipt": recomputed_seal["receipt"],
        "sealed_root": recomputed_seal["sealed_root"],
        "file_count": recomputed_seal["file_count"],
        "tree_canonical_sha256": recomputed_seal["tree_canonical_sha256"],
        "pod_mount_read_only_required": True,
    }:
        raise LedgerError("formal launch sealed runtime tree changed")
    sealed_root = Path(recomputed_seal["sealed_root"]).resolve(strict=True)
    for role, record in runtime_code.items():
        if Path(record["path"]).resolve(strict=True) != (
            sealed_root / relative_paths[role]
        ).resolve(strict=True):
            raise LedgerError(f"runtime code {role} is outside its sealed relative path")
    if not isinstance(runtime["container_image_id"], str) or not (
        runtime["container_image_id"].startswith("sha256:")
        and _is_sha(runtime["container_image_id"][7:])
    ):
        raise LedgerError("formal launch container image ID is not immutable")
    _load_launch_file_record(
        runtime["python_interpreter"], "runtime.python_interpreter"
    )
    source_identity = runtime["source_derivation"]
    if not isinstance(source_identity, dict):
        raise LedgerError("formal launch base source identity is malformed")
    _exact_keys(
        source_identity,
        {
            "schema",
            "status",
            "upstream",
            "upstream_lock",
            "reconstruction_receipt",
            "reconstruction_payload_sha256",
            "reconstructed_output_root",
            "reconstructed_tree_canonical_sha256",
            "runtime_seal_receipt",
            "old_v1_v2_v3_eligible_as_base",
        },
        "formal launch v4 source derivation",
    )
    upstream = source_identity.get("upstream")
    if not isinstance(upstream, dict):
        raise LedgerError("formal launch v4 upstream identity is malformed")
    source_manifest = upstream.get("source_sha256s")
    patch_record = upstream.get("integration_patch")
    upstream_lock = source_identity.get("upstream_lock")
    reconstruction = source_identity.get("reconstruction_receipt")
    if not all(
        isinstance(value, dict)
        for value in (
            source_manifest,
            patch_record,
            upstream_lock,
            reconstruction,
        )
    ):
        raise LedgerError("formal launch v4 source records are malformed")
    recomputed_source_identity = frozen_v4_source_identity(
        upstream.get("base_tree_root", ""),
        source_manifest.get("path", ""),
        patch_record.get("path", ""),
        upstream_lock.get("path", ""),
        reconstruction.get("path", ""),
        seal_receipt_path,
        stage,
    )
    if source_identity != recomputed_source_identity:
        raise LedgerError("formal launch authoritative v4 derivation changed")
    trainer_role = execution.get("trainer_role")
    expected_trainer_role = "vae_trainer" if stage == "vae" else "ldm_trainer"
    expected_alignment = {
        "trainer_execution_role": expected_trainer_role,
        "trainer_runtime_role": "stage_trainer",
        "scheduler_execution_role": "source_aware_scheduler",
        "scheduler_runtime_role": "source_aware_frozen",
    }
    if (
        trainer_role != expected_trainer_role
        or runtime["execution_alignment"] != expected_alignment
        or execution_artifacts.get(expected_trainer_role)
        != runtime_code["stage_trainer"]
        or execution_artifacts.get("source_aware_scheduler")
        != runtime_code["source_aware_frozen"]
    ):
        raise LedgerError("formal launch runtime code differs from execution roles")

    train_dataset = dataset_section.get("train")
    valid_dataset = dataset_section.get("valid")
    if not isinstance(train_dataset, dict) or not isinstance(valid_dataset, dict):
        raise LedgerError("formal launch training YAML datasets are incomplete")
    configured_base_save = Path(str(trainer_config.get("save_dir", "")))
    configured_load_checkpoint = Path(str(training_config.get("load_ckpt", "")))
    if (
        training_config.get("load_ckpt_exclude_prefixes", []) != []
        or not configured_base_save.is_absolute()
        or configured_base_save.resolve(strict=False) != base_save_dir
        or configured_load_checkpoint.resolve(strict=False) != start_path
        or trainer_section.get("class")
        != expected_stage_contract["trainer_class"]
        or model_section.get("class") != expected_stage_contract["model_class"]
        or trainer_config.get("strict_formal") is not True
        or trainer_config.get("formal_seed") != SEED
        or isinstance(trainer_config.get("formal_seed"), bool)
        or trainer_config.get("formal_run_id") != run_id
        or trainer_config.get("formal_attempt_id") != attempt_id
        or trainer_config.get("expected_version") != 0
        or trainer_config.get("expected_train_ledger_sha256")
        != ledger_record["canonical_sha256"]
        or os.path.realpath(str(train_dataset.get("ledger", "")))
        != str(ledger_path)
        or os.path.realpath(str(valid_dataset.get("manifest", "")))
        != str(frozen_valid_path)
        or trainer_config.get("expected_valid_manifest_sha256")
        != validation["frozen_batch_manifest"]["sha256"]
        or trainer_config.get("expected_valid_pairing_sha256")
        != validation["pairing_sha256"]
    ):
        raise LedgerError("formal launch complete training YAML contract differs")
    try:
        configured_training_lr = Decimal(
            str(trainer_config["expected_learning_rate"])
        )
    except (KeyError, InvalidOperation, TypeError, ValueError) as exc:
        raise LedgerError("training YAML expected learning rate is invalid") from exc
    if configured_training_lr != launch_lr:
        raise LedgerError("training YAML learning rate differs from launch A")

    old = receipt["old_rehearsal"]
    if not isinstance(old, dict) or set(old) != {
        "ratio_to_core_budget",
        "manifest",
        "selection_policy_amendment",
        "composite_receipt",
        "alignment_payload_sha256",
        "backward_scope",
    }:
        raise LedgerError("formal launch old_rehearsal fields are not exact")
    old_cross = execution_cross.get("old_rehearsal")
    old_binding = old_cross.get("binding") if isinstance(old_cross, dict) else None
    if not isinstance(old_binding, dict):
        raise LedgerError("authorized ledger old rehearsal binding is absent")
    old_roles = (
        ("manifest", "old_proxy_rehearsal_manifest"),
        ("selection_policy_amendment", "old_proxy_selection_policy_amendment"),
        (
            "composite_receipt",
            "old_proxy_rehearsal_molecule_composite_receipt",
        ),
    )
    loaded_old: dict[str, dict[str, Any]] = {}
    for receipt_name, execution_role in old_roles:
        old_path, old_document = _load_launch_file_record(
            old[receipt_name],
            f"old_rehearsal.{receipt_name}",
            payload_field="payload_sha256",
        )
        if old_document is None:
            raise LedgerError(f"old rehearsal {receipt_name} was not loaded")
        execution_record = execution_artifacts.get(execution_role)
        bound_section_name = (
            "selection_policy" if receipt_name == "selection_policy_amendment" else receipt_name
        )
        bound_section = old_binding.get(bound_section_name)
        if (
            not isinstance(execution_record, dict)
            or execution_record.get("sha256") != old[receipt_name]["sha256"]
            or not isinstance(bound_section, dict)
            or bound_section.get("payload_sha256")
            != old[receipt_name]["payload_sha256"]
            or bound_section.get("paths", {}).get("runtime_path") != str(old_path)
        ):
            raise LedgerError(
                f"formal launch old {receipt_name} differs from execution/ledger"
            )
        loaded_old[receipt_name] = old_document
    manifest = loaded_old["manifest"]
    policy = loaded_old["selection_policy_amendment"]
    composite = loaded_old["composite_receipt"]
    alignment = ledger["source_bindings"]["old"].get("old_manifest_alignment")
    expected_alignment_sha = (
        alignment.get("payload_sha256") if isinstance(alignment, dict) else None
    )
    if (
        old["ratio_to_core_budget"] != old_cross.get("ratio_to_core_budget")
        or old["alignment_payload_sha256"] != expected_alignment_sha
        or old["backward_scope"] != old_binding.get("backward_scope")
        or manifest.get("selection_policy_amendment_payload_sha256")
        != policy.get("payload_sha256")
        or composite.get("input_manifest", {}).get("payload_sha256")
        != manifest.get("payload_sha256")
        or composite.get("selection_policy_amendment_payload_sha256")
        != policy.get("payload_sha256")
    ):
        raise LedgerError("formal launch old manifest/policy/composite chain differs")
    return receipt


def verify_formal_launch_binding(
    path: str | Path,
    *,
    expected_file_sha256: str,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Verify the orchestrator-approved outer trust anchor, then its receipt.

    ``expected_file_sha256`` is deliberately mandatory.  It must be a literal
    frozen in the immutable training pod specification; deriving it from the
    candidate binding file would let that candidate authorize itself.
    """

    if not _is_sha(expected_file_sha256):
        raise LedgerError("expected formal launch binding SHA is malformed")
    binding_path = _regular_absolute_file(str(path), "formal launch binding")
    if sha256_file(binding_path) != expected_file_sha256:
        raise LedgerError(
            "formal launch binding differs from orchestrator-approved SHA literal"
        )
    binding = load_json(binding_path)
    if not isinstance(binding, dict):
        raise LedgerError("formal launch binding root must be an object")
    keys = {
        "schema",
        "status",
        "created_at_utc",
        "run_id",
        "stage",
        "attempt_id",
        "formal_launch_receipt",
        "consumer_contract",
        "payload_sha256",
    }
    _exact_keys(binding, keys, "formal launch binding")
    if (
        binding.get("schema") != FORMAL_LAUNCH_BINDING_SCHEMA
        or binding.get("status") != "frozen_pending_orchestrator_approval"
        or not _is_sha(binding.get("payload_sha256"))
        or _lf_payload_sha256(binding, "payload_sha256")
        != binding.get("payload_sha256")
        or binding.get("consumer_contract")
        != {
            "expected_verifier": (
                "source_aware_ledger.verify_formal_launch_binding"
            ),
            "expected_formal_launch_verifier": (
                "source_aware_ledger."
                "verify_formal_launch_authorization_receipt"
            ),
            "verify_files": True,
            "candidate_derived_expected_sha256_forbidden": True,
            "orchestrator_approved_literal_required": True,
            "root_approved_argv_digest_required": True,
            "duplicate_sensitive_flags_forbidden": True,
            "sealed_runtime_read_only_mount_required": True,
            "immutable_container_image_id_required": True,
            "absolute_interpreter_record_required": True,
        }
    ):
        raise LedgerError("formal launch binding status/payload/contract is invalid")
    receipt_path, receipt_document = _load_launch_file_record(
        binding["formal_launch_receipt"],
        "formal_launch_binding.formal_launch_receipt",
        payload_field="receipt_payload_sha256",
    )
    if receipt_document is None:
        raise LedgerError("formal launch binding receipt was not loaded")
    receipt = verify_formal_launch_authorization_receipt(
        receipt_path, verify_files=verify_files
    )
    if receipt != receipt_document or any(
        binding.get(field) != receipt.get(field)
        for field in ("run_id", "stage", "attempt_id")
    ):
        raise LedgerError("formal launch binding identity differs from receipt")
    return receipt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze-source", help="bind one AnewOmni mmap/index")
    freeze.add_argument("--data", required=True, type=Path)
    freeze.add_argument("--index", required=True, type=Path)
    freeze.add_argument("--output", required=True, type=Path)
    unused = sub.add_parser(
        "freeze-unused-source",
        help="bind an explicit zero-row/zero-byte source that must have zero exposure",
    )
    unused.add_argument("--data", required=True, type=Path)
    unused.add_argument("--index", required=True, type=Path)
    unused.add_argument("--output", required=True, type=Path)
    materialize = sub.add_parser("materialize", help="create a p0.25..p20 ledger")
    materialize.add_argument("--input", required=True, type=Path)
    materialize.add_argument("--output", required=True, type=Path)
    verify = sub.add_parser("verify", help="verify a frozen ledger")
    verify.add_argument("--ledger", required=True, type=Path)
    authorized = sub.add_parser(
        "verify-authorized",
        help="verify a ledger against file/canonical hashes from authorization",
    )
    authorized.add_argument("--ledger", required=True, type=Path)
    authorized.add_argument("--expected-file-sha256", required=True)
    authorized.add_argument("--expected-canonical-sha256", required=True)
    launch = sub.add_parser(
        "verify-launch-receipt",
        help="verify one externally SHA-bound formal launch receipt end to end",
    )
    launch.add_argument("--receipt", required=True, type=Path)
    launch_binding = sub.add_parser(
        "verify-launch-binding",
        help="verify the orchestrator-approved outer launch binding and receipt",
    )
    launch_binding.add_argument("--binding", required=True, type=Path)
    launch_binding.add_argument(
        "--expected-file-sha256",
        required=True,
        help="literal approved outside the candidate binding file",
    )
    seal = sub.add_parser(
        "seal-runtime-tree", help="create one fresh exclusive runtime tree copy"
    )
    seal.add_argument("--source-root", required=True, type=Path)
    seal.add_argument("--output-root", required=True, type=Path)
    pod = sub.add_parser(
        "verify-formal-pod", help="verify the separately root-approved pod YAML"
    )
    pod.add_argument("--pod", required=True, type=Path)
    pod.add_argument("--expected-file-sha256", required=True)
    pod.add_argument("--formal-launch-binding", required=True, type=Path)
    pod.add_argument("--formal-launch-binding-sha256", required=True)
    pod.add_argument("--expected-argv-sha256", required=True)
    pod.add_argument("--sealed-runtime-root", required=True, type=Path)
    pod.add_argument("--container-image-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command in {"freeze-source", "freeze-unused-source"}:
            binding = freeze_mmap_source(
                args.data,
                args.index,
                allow_unused_empty=args.command == "freeze-unused-source",
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            try:
                with args.output.open("xb") as handle:
                    handle.write(canonical_bytes(binding) + b"\n")
            except FileExistsError as exc:
                raise LedgerError(f"fresh-only: refusing to overwrite {args.output}") from exc
            result = {
                "status": (
                    "frozen_unused_zero_row"
                    if args.command == "freeze-unused-source"
                    else "frozen"
                ),
                "output": str(args.output.resolve()),
                "sample_count": binding["sample_count"],
            }
        elif args.command == "materialize":
            ledger = materialize_ledger(load_json(args.input))
            write_fresh(args.output, ledger)
            result = {"status": "materialized", "output": str(args.output.resolve()), "canonical_sha256": ledger["canonical_sha256"], "batch_count": len(ledger["batches"])}
        elif args.command == "verify":
            ledger = load_json(args.ledger)
            result = {"status": "verified", "ledger": str(args.ledger.resolve()), "canonical_sha256": verify_ledger(ledger)}
        elif args.command == "verify-authorized":
            ledger = verify_authorized_ledger_artifact(
                args.ledger,
                expected_file_sha256=args.expected_file_sha256,
                expected_canonical_sha256=args.expected_canonical_sha256,
            )
            result = {
                "status": "verified_authorized",
                "ledger": str(args.ledger.resolve()),
                "file_sha256": sha256_file(args.ledger),
                "canonical_sha256": ledger["canonical_sha256"],
            }
        elif args.command == "verify-launch-receipt":
            receipt = verify_formal_launch_authorization_receipt(args.receipt)
            result = {
                "status": "verified_formal_launch_authorization",
                "receipt": str(args.receipt.resolve()),
                "run_id": receipt["run_id"],
                "stage": receipt["stage"],
                "attempt_id": receipt["attempt_id"],
                "receipt_payload_sha256": receipt["receipt_payload_sha256"],
            }
        elif args.command == "verify-launch-binding":
            receipt = verify_formal_launch_binding(
                args.binding,
                expected_file_sha256=args.expected_file_sha256,
            )
            result = {
                "status": "verified_formal_launch_binding",
                "binding": str(args.binding.resolve()),
                "binding_file_sha256": sha256_file(args.binding),
                "run_id": receipt["run_id"],
                "attempt_id": receipt["attempt_id"],
                "receipt_payload_sha256": receipt["receipt_payload_sha256"],
            }
        elif args.command == "seal-runtime-tree":
            seal_path = seal_runtime_tree(args.source_root, args.output_root)
            result = {
                "status": "sealed_runtime_tree",
                "receipt": str(seal_path),
                "sealed_root": str(args.output_root.resolve()),
            }
        else:
            result = {
                "status": "verified_formal_pod",
                **verify_formal_pod_spec(
                    args.pod,
                    expected_file_sha256=args.expected_file_sha256,
                    formal_launch_binding_path=args.formal_launch_binding,
                    formal_launch_binding_sha256=(
                        args.formal_launch_binding_sha256
                    ),
                    expected_argv_sha256=args.expected_argv_sha256,
                    sealed_runtime_root=args.sealed_runtime_root,
                    container_image_id=args.container_image_id,
                ),
            }
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False, sort_keys=True), file=os.sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
