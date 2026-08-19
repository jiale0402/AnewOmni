#!/usr/bin/env python3
"""AnewOmni runtime adapter for a frozen source-aware MG ledger.

The wrapper is intentionally boring at training time: every DataLoader index
maps to one already frozen minibatch.  There is no shuffle, resampling,
dynamic packing, or oversized-example skip path left to execute on a GPU.

This module can be imported without torch for unit tests.  Inside AnewOmni it
registers ``SourceAwareFrozenBatchWrapper`` with the normal class registry.
"""

from __future__ import annotations

import hashlib
import json
import os
import inspect
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

from source_aware_ledger import (
    ATTEMPT_CLAIM_FILENAME,
    EXPOSURE_SOURCES,
    RUNTIME_CODE_ROLES,
    SOURCE_DATASETS,
    STAGE_RUNTIME_CLASSES,
    LedgerError,
    canonical_bytes,
    canonical_sha256,
    frozen_validation_identity,
    load_json,
    read_regular_file_once,
    sha256_file,
    verify_formal_launch_binding,
    verify_forbidden_property_sidecars,
    verify_ledger,
)

__all__ = [
    "SourceAwareTrainerSession",
    "checkpoint_pair_seal_path",
    "commit_completed_validation",
    "durable_checkpoint_pair",
    "expected_boundary_validations",
    "claim_formal_attempt_output",
    "canonical_formal_argv_sha256",
    "discover_runtime_code_records",
    "sha256_file",
    "validate_isolated_smoke_contracts",
    "validate_formal_runtime_provenance",
    "validate_formal_process_argv",
    "validate_optimizer_state_learning_rates",
    "verify_formal_launch_binding",
]


try:  # pragma: no cover - exercised in the HGX/AnewOmni environment.
    import torch

    _DatasetBase = torch.utils.data.Dataset
except ModuleNotFoundError:  # Local schema/unit tests need no heavyweight torch.
    torch = None

    class _DatasetBase:  # type: ignore[no-redef]
        pass


try:  # pragma: no cover - exercised only after installation into AnewOmni.
    from utils import register as _registry
except (ModuleNotFoundError, ImportError):
    _registry = None


AUDIT_FIELD = "__anewomni_mg_source_audit_v1__"
ENVELOPE_PAYLOAD = "__anewomni_mg_payload_v1__"
ENVELOPE_ENTRY = "__anewomni_mg_entry_v1__"
AUDIT_RECORD_SCHEMA = "anewomni.mg.successful_update_audit.v3"
CHECKPOINT_PROGRESS_SCHEMA = "anewomni.mg.checkpoint_progress_evidence.v3"
CHECKPOINT_PAIR_PROVENANCE_SCHEMA = "anewomni.mg.checkpoint_pair_provenance.v1"
CHECKPOINT_PAIR_SEAL_SCHEMA = "anewomni.mg.checkpoint_pair_seal.v1"
RUNTIME_PROVENANCE_SCHEMA = "anewomni.mg.formal_runtime_provenance.v2"
ATTEMPT_CLAIM_SCHEMA = "anewomni.mg.formal_attempt_claim.v1"
SMOKE_SCHEMA = "anewomni.mg.isolated_smoke.v1"
VALIDATION_CHECKPOINT_SMOKE_SCHEMA = (
    "anewomni.mg.isolated_validation_checkpoint_smoke.v1"
)


class IntegrationError(RuntimeError):
    """The runtime no longer matches its frozen scientific contract."""


SENSITIVE_FORMAL_FLAGS = (
    "--config",
    "--seed",
    "--formal-launch-binding",
    "--expected-formal-launch-binding-sha256",
    "--expected-formal-argv-sha256",
)


def _flag_occurrences(argv: Sequence[str], flag: str) -> list[int]:
    return [
        index
        for index, value in enumerate(argv)
        if value == flag or value.startswith(f"{flag}=")
    ]


def canonical_formal_argv_sha256(argv: Sequence[str]) -> str:
    """Digest argv after removing only the digest flag's own value.

    This avoids a self-referential hash while still binding A path/SHA,
    config, seed, and every other argument exactly as the process received it.
    """

    if not isinstance(argv, Sequence) or isinstance(argv, (str, bytes)) or any(
        not isinstance(value, str) or not value for value in argv
    ):
        raise IntegrationError("formal process argv must be non-empty strings")
    indexes = _flag_occurrences(argv, "--expected-formal-argv-sha256")
    if len(indexes) != 1:
        raise IntegrationError(
            "formal argv must contain expected argv SHA flag exactly once"
        )
    index = indexes[0]
    normalized = list(argv)
    if normalized[index] == "--expected-formal-argv-sha256":
        if index + 1 >= len(normalized) or normalized[index + 1].startswith("--"):
            raise IntegrationError("formal expected argv SHA flag has no value")
        del normalized[index : index + 2]
    else:
        del normalized[index]
    return canonical_sha256(normalized)


def validate_formal_process_argv(
    argv: Sequence[str], expected_argv_sha256: str
) -> dict[str, Any]:
    expected = _sha256_literal(expected_argv_sha256, "formal argv SHA")
    counts = {
        flag: len(_flag_occurrences(argv, flag)) for flag in SENSITIVE_FORMAL_FLAGS
    }
    if any(count != 1 for count in counts.values()):
        raise IntegrationError(
            f"formal sensitive flags must occur exactly once: {counts}"
        )
    digest_index = _flag_occurrences(
        argv, "--expected-formal-argv-sha256"
    )[0]
    digest_argument = argv[digest_index]
    if digest_argument == "--expected-formal-argv-sha256":
        if digest_index + 1 >= len(argv):
            raise IntegrationError("formal expected argv SHA flag has no value")
        embedded_expected = argv[digest_index + 1]
    else:
        embedded_expected = digest_argument.split("=", 1)[1]
    if embedded_expected != expected:
        raise IntegrationError("formal argv embeds another expected argv SHA")
    actual = canonical_formal_argv_sha256(argv)
    if actual != expected:
        raise IntegrationError("formal process argv differs from root-approved digest")
    return {
        "argv": list(argv),
        "argv_without_digest_flag_canonical_sha256": actual,
        "sensitive_flag_occurrences": counts,
    }


def _safe_attempt_id(value: Any) -> str:
    safe = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
    if not isinstance(value, str) or not value or set(value) - safe:
        raise IntegrationError("attempt_id must be a safe non-empty identifier")
    return value


def _sha256_literal(value: Any, field: str) -> str:
    chars = set("0123456789abcdef")
    if not isinstance(value, str) or len(value) != 64 or set(value) - chars:
        raise IntegrationError(f"{field} must be a lowercase SHA256 literal")
    return value


def validate_optimizer_state_learning_rates(
    optimizer_state: Mapping[str, Any], authorized_learning_rate: Any
) -> dict[str, Any]:
    """Bind every serialized optimizer param-group LR to the authorized LR."""

    if isinstance(authorized_learning_rate, bool):
        raise IntegrationError("authorized learning rate is invalid")
    try:
        authorized = Decimal(str(authorized_learning_rate))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise IntegrationError("authorized learning rate is invalid") from exc
    if not authorized.is_finite() or authorized <= 0:
        raise IntegrationError("authorized learning rate must be finite and positive")
    if not isinstance(optimizer_state, Mapping):
        raise IntegrationError("optimizer_state must be an object")
    groups = optimizer_state.get("param_groups")
    if not isinstance(groups, list) or not groups:
        raise IntegrationError("optimizer_state.param_groups must be non-empty")
    observed: list[str] = []
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping) or "lr" not in group or isinstance(
            group.get("lr"), bool
        ):
            raise IntegrationError(f"optimizer param group {index} has no valid lr")
        try:
            actual = Decimal(str(group["lr"]))
        except (InvalidOperation, TypeError, ValueError) as exc:
            raise IntegrationError(
                f"optimizer param group {index} lr is invalid"
            ) from exc
        if not actual.is_finite() or actual != authorized:
            raise IntegrationError(
                f"optimizer param group {index} lr={actual} differs from "
                f"authorized lr={authorized}"
            )
        observed.append(str(actual))
    return {
        "authorized_learning_rate_decimal": str(authorized),
        "optimizer_param_group_learning_rates_decimal": observed,
    }


def _runtime_file_record(path_value: Any, field: str) -> dict[str, Any]:
    if not isinstance(path_value, (str, os.PathLike)):
        raise IntegrationError(f"{field} path is invalid")
    try:
        path, source = read_regular_file_once(path_value, field)
    except LedgerError as exc:
        raise IntegrationError(str(exc)) from exc
    return {
        "path": str(path),
        "bytes": len(source),
        "sha256": hashlib.sha256(source).hexdigest(),
    }


def _module_path(value: Any, field: str) -> Path:
    module = inspect.getmodule(value)
    path = getattr(module, "__file__", None)
    if not isinstance(path, str):
        raise IntegrationError(f"{field} module has no __file__")
    return Path(path)


def discover_runtime_code_records(
    *,
    train_entrypoint_record: Mapping[str, Any],
    trainer_base_path: str | Path,
    trainer_class: type,
    model_class: type,
    validation_dataset: Any,
    train_wrapper: Any,
) -> dict[str, dict[str, Any]]:
    """Rehash the modules actually imported by the running trainer."""

    train_record = _runtime_file_record(
        train_entrypoint_record.get("path"), "train entrypoint"
    )
    if train_record != dict(train_entrypoint_record):
        raise IntegrationError("train entrypoint runtime audit changed")
    def loaded_module_path(name: str) -> Path:
        module = sys.modules.get(name)
        path = getattr(module, "__file__", None)
        if not isinstance(path, str):
            raise IntegrationError(f"required runtime module {name} is not loaded")
        return Path(path)

    datasets = getattr(train_wrapper, "datasets", None)
    if not isinstance(datasets, Mapping) or "R" not in datasets:
        raise IntegrationError("source-aware train wrapper lacks its R dataset")
    molecule_class_path = _module_path(type(datasets["R"]), "MoleculeDataset")
    records = {
        "train_entrypoint": train_record,
        "trainer_base": _runtime_file_record(trainer_base_path, "trainer base"),
        "stage_trainer": _runtime_file_record(
            _module_path(trainer_class, "stage trainer"), "stage trainer"
        ),
        "model_class_module": _runtime_file_record(
            _module_path(model_class, "model class"), "model class module"
        ),
        "models_package_init": _runtime_file_record(
            loaded_module_path("models"), "models package init"
        ),
        "utils_register": _runtime_file_record(
            loaded_module_path("utils.register"), "utils.register"
        ),
        "data_package_init": _runtime_file_record(
            loaded_module_path("data"), "data package init"
        ),
        "molecule_dataset": _runtime_file_record(
            molecule_class_path, "MoleculeDataset module"
        ),
        "mmap_dataset": _runtime_file_record(
            loaded_module_path("data.mmap_dataset"), "MMAPDataset module"
        ),
        "peptide_dataset": _runtime_file_record(
            loaded_module_path("data.peptide"), "PeptideDataset module"
        ),
        "file_loader": _runtime_file_record(
            loaded_module_path("data.file_loader"), "file_loader module"
        ),
        "collate_module": _runtime_file_record(
            loaded_module_path("data.base"), "collate implementation module"
        ),
        "source_aware_frozen": _runtime_file_record(
            Path(__file__), "source-aware runtime"
        ),
        "dataset_wrapper": _runtime_file_record(
            _module_path(type(validation_dataset), "validation wrapper"),
            "validation wrapper",
        ),
        "source_aware_ledger": _runtime_file_record(
            _module_path(verify_formal_launch_binding, "ledger verifier"),
            "ledger verifier",
        ),
    }
    if set(records) != set(RUNTIME_CODE_ROLES):
        raise IntegrationError("discovered runtime code roles are incomplete")
    return records


def _loaded_validation_identity(
    validation_dataset: Any, authorized: Mapping[str, Any]
) -> dict[str, Any]:
    manifest_path = getattr(validation_dataset, "manifest_path", None)
    new_record = authorized.get("new_mg_dev_manifest")
    if not isinstance(new_record, Mapping):
        raise IntegrationError("authorized new_mg_dev manifest record is absent")
    identity = frozen_validation_identity(new_record.get("path"), manifest_path)
    if identity != dict(authorized):
        raise IntegrationError("loaded validation manifest identity differs from A")
    if (
        getattr(validation_dataset, "manifest_sha256", None)
        != identity["frozen_batch_manifest"]["sha256"]
        or getattr(validation_dataset, "pairing_sha256", None)
        != identity["pairing_sha256"]
    ):
        raise IntegrationError("loaded validation wrapper audit differs from A")
    loaded_keys = _loaded_index_keys(validation_dataset.dataset)
    records = []
    try:
        iterator = zip(
            validation_dataset.batch_ids,
            validation_dataset.batch_group_ids,
            validation_dataset.pair_ids,
            validation_dataset.batch_indexes,
        )
        for batch_id, group_id, pair_ids, indexes in iterator:
            records.append(
                {
                    "batch_id": batch_id,
                    "batch_group_id": group_id,
                    "pair_ids": list(pair_ids),
                    "sample_keys": [loaded_keys[int(index)] for index in indexes],
                }
            )
    except (AttributeError, IndexError, TypeError, ValueError) as exc:
        raise IntegrationError("loaded validation pairing audit is malformed") from exc
    if records != identity["pairing_records"]:
        raise IntegrationError("loaded validation pairing records differ from A")
    return identity


def validate_formal_runtime_provenance(
    launch_receipt: Mapping[str, Any],
    *,
    formal_launch_binding_sha256: str,
    runtime_audit: Mapping[str, Any],
    train_wrapper: Any,
    validation_dataset: Any,
    formal_seed: Any,
    actual_model_class: str,
    actual_trainer_class: str,
    actual_save_dir: str | Path,
    actual_runtime_code: Mapping[str, Any],
    actual_runtime_mount_read_only: bool,
    actual_process_argv: Sequence[str],
) -> dict[str, Any]:
    """Close A against what this process actually loaded before first forward."""

    binding_sha = _sha256_literal(
        formal_launch_binding_sha256, "formal launch binding SHA"
    )
    required_audit = {
        "formal_launch_binding_path",
        "expected_formal_launch_binding_sha256",
        "training_config",
        "load_checkpoint",
        "load_checkpoint_path",
        "load_checkpoint_bytes",
        "load_checkpoint_sha256",
        "load_checkpoint_exclude_prefixes",
        "cli_seed",
        "pythonhashseed",
        "train_entrypoint_code",
        "cli_overrides",
        "formal_process_argv",
        "python_interpreter",
    }
    if not isinstance(runtime_audit, Mapping) or not required_audit.issubset(
        runtime_audit
    ):
        raise IntegrationError("train.py runtime audit fields are incomplete")
    if runtime_audit["expected_formal_launch_binding_sha256"] != binding_sha:
        raise IntegrationError("train.py used another root-approved A SHA")
    run_id = launch_receipt.get("run_id")
    attempt_id = _safe_attempt_id(launch_receipt.get("attempt_id"))
    stage = launch_receipt.get("stage")
    if stage not in STAGE_RUNTIME_CLASSES or launch_receipt.get("seed") != 0:
        raise IntegrationError("launch A stage/seed is invalid")
    if (
        train_wrapper.ledger.get("run_id") != run_id
        or train_wrapper.ledger.get("stage") != stage
        or train_wrapper.ledger.get("seed") != 0
        or formal_seed != 0
        or isinstance(formal_seed, bool)
        or runtime_audit["cli_seed"] != 0
        or runtime_audit["pythonhashseed"] != "0"
        or os.environ.get("PYTHONHASHSEED") != "0"
    ):
        raise IntegrationError("runtime seed/run/stage differs from A/ledger")
    expected_classes = {"stage": stage, **STAGE_RUNTIME_CLASSES[stage]}
    if (
        launch_receipt.get("runtime", {}).get("stage_contract")
        != expected_classes
        or actual_model_class != expected_classes["model_class"]
        or actual_trainer_class != expected_classes["trainer_class"]
    ):
        raise IntegrationError("actual model/trainer classes differ from A stage")
    actual_checkpoint = dict(runtime_audit["load_checkpoint"])
    audit_checkpoint = {
        "role": actual_checkpoint.get("role"),
        "path": runtime_audit["load_checkpoint_path"],
        "bytes": runtime_audit["load_checkpoint_bytes"],
        "sha256": runtime_audit["load_checkpoint_sha256"],
    }
    if (
        actual_checkpoint != audit_checkpoint
        or audit_checkpoint != launch_receipt.get("start_checkpoint")
        or runtime_audit["load_checkpoint_exclude_prefixes"] != []
    ):
        raise IntegrationError("actual loaded checkpoint differs from A")
    if dict(runtime_audit["training_config"]) != launch_receipt.get(
        "training_config"
    ) or runtime_audit["cli_overrides"] != []:
        raise IntegrationError("actual canonical training YAML differs from A")
    if dict(actual_runtime_code) != launch_receipt.get("runtime", {}).get("code"):
        raise IntegrationError("actual imported runtime code differs from A")
    runtime = launch_receipt.get("runtime", {})
    sealed = runtime.get("sealed_tree", {})
    sealed_root = Path(str(sealed.get("sealed_root", "")))
    if (
        actual_runtime_mount_read_only is not True
        or sealed.get("pod_mount_read_only_required") is not True
        or os.environ.get("ANEWOMNI_FORMAL_IMAGE_ID")
        != runtime.get("container_image_id")
        or os.environ.get("ANEWOMNI_RUNTIME_SEALED_ROOT") != str(sealed_root)
    ):
        raise IntegrationError("runtime image/sealed read-only mount differs from A")
    actual_interpreter = _runtime_file_record(
        Path(sys.executable).resolve(strict=True), "live Python interpreter"
    )
    if (
        runtime_audit["python_interpreter"] != actual_interpreter
        or runtime.get("python_interpreter") != actual_interpreter
    ):
        raise IntegrationError("live Python interpreter differs from A")
    argv_audit = runtime_audit["formal_process_argv"]
    if not isinstance(argv_audit, Mapping):
        raise IntegrationError("formal process argv audit is absent")
    if list(actual_process_argv) != argv_audit.get("argv"):
        raise IntegrationError("runtime argv audit differs from live process argv")
    expected_argv_sha = argv_audit.get(
        "argv_without_digest_flag_canonical_sha256"
    )
    if validate_formal_process_argv(
        argv_audit.get("argv", []), expected_argv_sha
    ) != dict(argv_audit):
        raise IntegrationError("formal process argv audit differs from live argv")
    live_argv = list(actual_process_argv)

    def live_flag_value(flag: str) -> str:
        index = _flag_occurrences(live_argv, flag)[0]
        argument = live_argv[index]
        return (
            live_argv[index + 1]
            if argument == flag
            else argument.split("=", 1)[1]
        )

    if (
        live_flag_value("--formal-launch-binding")
        != runtime_audit["formal_launch_binding_path"]
        or live_flag_value("--expected-formal-launch-binding-sha256")
        != binding_sha
        or live_flag_value("--seed") != "0"
    ):
        raise IntegrationError("live formal argv A/seed values differ from provenance")
    for role, record in actual_runtime_code.items():
        try:
            Path(record["path"]).resolve(strict=True).relative_to(
                sealed_root.resolve(strict=True)
            )
        except (KeyError, OSError, ValueError) as exc:
            raise IntegrationError(
                f"runtime code {role} did not load from sealed root"
            ) from exc
    validation = _loaded_validation_identity(
        validation_dataset, launch_receipt.get("validation", {})
    )
    save_dir = Path(actual_save_dir).resolve(strict=False)
    if str(save_dir) != launch_receipt.get("attempt_output", {}).get("save_dir"):
        raise IntegrationError("actual save_dir differs from A attempt identity")
    provenance = {
        "schema": RUNTIME_PROVENANCE_SCHEMA,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "stage": stage,
        "seed": 0,
        "formal_launch_binding_sha256": binding_sha,
        "start_checkpoint": dict(launch_receipt["start_checkpoint"]),
        "validation": validation,
        "training_config": dict(launch_receipt["training_config"]),
        "attempt_output": dict(launch_receipt["attempt_output"]),
        "runtime": dict(launch_receipt["runtime"]),
    }
    provenance["canonical_sha256"] = canonical_sha256(provenance)
    return provenance


def claim_formal_attempt_output(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically consume one A+attempt at its only authorized save directory."""

    expected = dict(provenance)
    declared = expected.pop("canonical_sha256", None)
    if not _sha256_literal(declared, "runtime provenance canonical SHA") or (
        canonical_sha256(expected) != declared
    ):
        raise IntegrationError("runtime provenance canonical SHA differs")
    output = expected.get("attempt_output")
    if not isinstance(output, Mapping):
        raise IntegrationError("runtime provenance attempt output is absent")
    save_dir = Path(str(output.get("save_dir", "")))
    claim_path = Path(str(output.get("claim_path", "")))
    base_save_dir = Path(str(output.get("base_save_dir", "")))
    if (
        not base_save_dir.is_absolute()
        or not save_dir.is_absolute()
        or claim_path != save_dir / ATTEMPT_CLAIM_FILENAME
        or save_dir != base_save_dir / "version_0"
        or any(".." in path.parts for path in (base_save_dir, save_dir, claim_path))
    ):
        raise IntegrationError("attempt claim path differs from A")
    parent_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    base_parent = base_save_dir.parent
    base_parent.mkdir(parents=True, exist_ok=True)
    for ancestor in (base_parent, *base_parent.parents):
        if ancestor.is_symlink():
            raise IntegrationError("attempt save_dir ancestry must not contain symlinks")
    try:
        parent_fd = os.open(base_parent, parent_flags)
    except OSError as exc:
        raise IntegrationError("cannot anchor attempt save_dir parent") from exc
    parent_stat = os.fstat(parent_fd)
    try:
        try:
            os.mkdir(base_save_dir.name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError:
            pass
        base_fd = os.open(base_save_dir.name, parent_flags, dir_fd=parent_fd)
    except OSError as exc:
        os.close(parent_fd)
        raise IntegrationError(
            "attempt base save_dir must be a regular non-symlink directory"
        ) from exc
    except BaseException:
        os.close(parent_fd)
        raise
    base_stat = os.fstat(base_fd)
    try:
        try:
            os.mkdir("version_0", mode=0o700, dir_fd=base_fd)
        except FileExistsError as exc:
            raise IntegrationError(
                "formal A+attempt was already consumed at its authorized save_dir"
            ) from exc
        save_fd = os.open("version_0", parent_flags, dir_fd=base_fd)
    except BaseException:
        os.close(base_fd)
        os.close(parent_fd)
        raise
    save_stat = os.fstat(save_fd)
    claim = {
        "schema": ATTEMPT_CLAIM_SCHEMA,
        "status": "claimed_before_first_forward",
        "run_id": expected["run_id"],
        "attempt_id": expected["attempt_id"],
        "formal_launch_binding_sha256": expected[
            "formal_launch_binding_sha256"
        ],
        "save_dir": str(save_dir),
        "runtime_provenance_sha256": declared,
        "gpu_forward_started": False,
    }
    claim["payload_sha256"] = canonical_sha256(claim)
    encoded = canonical_bytes(claim) + b"\n"
    try:
        descriptor = os.open(
            ATTEMPT_CLAIM_FILENAME,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=save_fd,
        )
        try:
            view = memoryview(encoded)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.fsync(save_fd)
        os.fsync(base_fd)
        os.fsync(parent_fd)
        if (
            os.stat(base_parent, follow_symlinks=False).st_ino
            != parent_stat.st_ino
            or os.stat(base_parent, follow_symlinks=False).st_dev
            != parent_stat.st_dev
            or os.stat(base_save_dir, follow_symlinks=False).st_ino
            != base_stat.st_ino
            or os.stat(base_save_dir, follow_symlinks=False).st_dev
            != base_stat.st_dev
            or os.stat(save_dir, follow_symlinks=False).st_ino != save_stat.st_ino
            or os.stat(save_dir, follow_symlinks=False).st_dev != save_stat.st_dev
        ):
            raise IntegrationError("attempt save_dir parent was replaced during claim")
    except BaseException:
        # Keep the fresh directory as failure evidence; it also prevents reuse.
        raise
    finally:
        os.close(save_fd)
        os.close(base_fd)
        os.close(parent_fd)
    return claim


def _register(name: str):
    if _registry is None:
        return lambda cls: cls
    return _registry.register(name)


def _construct(value: Any) -> Any:
    if _registry is None or not isinstance(value, dict):
        return value
    return _registry.recur_construct(value)


def _loaded_index_keys(dataset: Any) -> list[str]:
    indexes = getattr(dataset, "_indexes", None)
    if not isinstance(indexes, (list, tuple)):
        raise IntegrationError("dataset does not expose an ordered _indexes sequence")
    keys: list[str] = []
    for position, row in enumerate(indexes):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise IntegrationError(f"dataset _indexes[{position}] is malformed")
        sample_id, start, end = row
        if not isinstance(sample_id, str):
            raise IntegrationError(
                f"dataset _indexes[{position}] sample ID is not a string"
            )
        keys.append(f"{sample_id}@{int(start)}:{int(end)}")
    return keys


def _identity_dynamic_indexes(dataset: Any) -> bool:
    dynamic = getattr(dataset, "dynamic_idxs", None)
    return dynamic is None or list(dynamic) == list(range(len(dataset)))


def _preflight_formal_molecule_spec(
    source_name: str,
    spec: Any,
    binding: Mapping[str, Any],
) -> None:
    """Reject wrong paths/sidecars before ``MoleculeDataset`` opens anything."""

    if not isinstance(spec, Mapping) or spec.get("class") != "MoleculeDataset":
        raise IntegrationError(
            f"formal source {source_name} must be a raw MoleculeDataset spec"
        )
    mmap_dir = spec.get("mmap_dir")
    if not isinstance(mmap_dir, str) or not Path(mmap_dir).is_absolute():
        raise IntegrationError(f"formal source {source_name} mmap_dir is invalid")
    configured_data = spec.get("specify_data")
    configured_index = spec.get("specify_index")
    data_path = (
        Path(configured_data)
        if isinstance(configured_data, str)
        else Path(mmap_dir) / "data.bin"
    )
    index_path = (
        Path(configured_index)
        if isinstance(configured_index, str)
        else Path(mmap_dir) / "index.txt"
    )
    if (
        not data_path.is_absolute()
        or not index_path.is_absolute()
        or os.path.realpath(data_path) != os.path.realpath(binding["data_path"])
        or os.path.realpath(index_path) != os.path.realpath(binding["index_path"])
    ):
        raise IntegrationError(
            f"formal source {source_name} configured paths differ from ledger"
        )
    if spec.get("property_sidecar_policy") != "forbid":
        raise IntegrationError(
            f"formal source {source_name} must set property_sidecar_policy=forbid"
        )
    try:
        verify_forbidden_property_sidecars(
            binding["index_path"], binding["property_sidecars"]
        )
    except LedgerError as exc:
        raise IntegrationError(
            f"formal source {source_name} property sidecar preflight failed: {exc}"
        ) from exc


@_register("SourceAwareFrozenBatchWrapper")
class SourceAwareFrozenBatchWrapper(_DatasetBase):
    """Load R/P/old MoleculeDatasets according to an immutable batch ledger."""

    def __init__(
        self,
        datasets: Mapping[str, Any],
        ledger: str,
        expected_ledger_sha256: str,
        verify_files: bool = True,
        formal_require_molecule: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(datasets, Mapping) or set(datasets) != set(SOURCE_DATASETS):
            raise IntegrationError(
                f"datasets must contain exactly {SOURCE_DATASETS}, got "
                f"{sorted(datasets) if isinstance(datasets, Mapping) else type(datasets)}"
            )
        self.ledger_path = str(Path(ledger).resolve())
        document = load_json(Path(self.ledger_path))
        try:
            ledger_sha = verify_ledger(document, verify_files=verify_files)
        except LedgerError as exc:
            raise IntegrationError(f"ledger verification failed: {exc}") from exc
        if ledger_sha != expected_ledger_sha256:
            raise IntegrationError(
                f"ledger SHA {ledger_sha} != configured {expected_ledger_sha256}"
            )
        self.ledger = document
        self.ledger_sha256 = ledger_sha
        self.manifest_sha256 = sha256_file(Path(self.ledger_path))
        self.required_length_type = document["required_dataset_length_type"]
        self.budget_unit = document["budget_unit"]
        self.datasets = {}
        for name in SOURCE_DATASETS:
            binding = document["source_bindings"][name]
            if formal_require_molecule:
                _preflight_formal_molecule_spec(name, datasets[name], binding)
            self.datasets[name] = _construct(datasets[name])

        for name in SOURCE_DATASETS:
            dataset = self.datasets[name]
            if formal_require_molecule and type(dataset).__name__ != "MoleculeDataset":
                raise IntegrationError(
                    f"source {name} is {type(dataset).__name__}, expected MoleculeDataset"
                )
            if getattr(dataset, "resampler", None) is not None:
                raise IntegrationError(
                    f"source {name} has forbidden cluster resampling"
                )
            if not _identity_dynamic_indexes(dataset):
                raise IntegrationError(f"source {name} dynamic_idxs is not identity")
            if getattr(dataset, "length_type", None) != self.required_length_type:
                raise IntegrationError(
                    f"source {name} length_type={getattr(dataset, 'length_type', None)!r}, "
                    f"expected {self.required_length_type!r}"
                )
            if getattr(dataset, "in_memory", False):
                raise IntegrationError(
                    f"source {name} in_memory=True is forbidden because AnewOmni "
                    "collation mutates bond offsets and R/RR intentionally repeat rows"
                )
            binding = document["source_bindings"][name]
            if formal_require_molecule:
                if getattr(dataset, "property_sidecar_policy", None) != "forbid":
                    raise IntegrationError(
                        f"source {name} did not retain the formal sidecar policy"
                    )
                expected_sidecars = (
                    os.path.realpath(binding["property_sidecars"]["npy_path"]),
                    os.path.realpath(binding["property_sidecars"]["prop_path"]),
                )
                if tuple(getattr(dataset, "_property_sidecar_paths", ())) != (
                    expected_sidecars
                ):
                    raise IntegrationError(
                        f"source {name} loader sidecar paths differ from ledger"
                    )
                try:
                    verify_forbidden_property_sidecars(
                        binding["index_path"], binding["property_sidecars"]
                    )
                except LedgerError as exc:
                    raise IntegrationError(
                        f"source {name} forbidden property sidecar appeared: {exc}"
                    ) from exc
            loaded_data = getattr(dataset, "_data_path", None)
            loaded_index = getattr(dataset, "_index_path", None)
            if loaded_data is None or os.path.realpath(loaded_data) != os.path.realpath(
                binding["data_path"]
            ):
                raise IntegrationError(
                    f"source {name} loaded data path differs from ledger"
                )
            if loaded_index is None or os.path.realpath(
                loaded_index
            ) != os.path.realpath(binding["index_path"]):
                raise IntegrationError(
                    f"source {name} loaded index path differs from ledger"
                )
            loaded_keys = _loaded_index_keys(dataset)
            expected_samples = document["source_samples"][name]
            expected_keys = [sample["index_key"] for sample in expected_samples]
            if loaded_keys != expected_keys:
                raise IntegrationError(
                    f"source {name} sample IDs/offsets do not align with ledger order"
                )
            if len(dataset) != len(expected_samples):
                raise IntegrationError(f"source {name} length differs from ledger")
            for index, sample in enumerate(expected_samples):
                loaded_weight = int(dataset.get_len(index))
                expected_weight = int(sample[self.budget_unit])
                if loaded_weight != expected_weight:
                    raise IntegrationError(
                        f"source {name} row {index} weight {loaded_weight} != "
                        f"ledger {expected_weight} ({self.budget_unit})"
                    )

        self._key_to_index = {
            name: {
                key: position
                for position, key in enumerate(_loaded_index_keys(self.datasets[name]))
            }
            for name in SOURCE_DATASETS
        }
        self.batches = document["batches"]
        self.batch_ids = [batch["batch_id"] for batch in self.batches]
        self._occurrences_to_batch = {}
        for index, batch in enumerate(self.batches):
            signature = tuple(entry["occurrence_id"] for entry in batch["entries"])
            if signature in self._occurrences_to_batch:
                raise IntegrationError(
                    "ledger contains duplicate batch occurrence signatures"
                )
            self._occurrences_to_batch[signature] = index
        self.point_boundaries = document["boundaries"]
        self.point_labels_at_stop: dict[int, list[str]] = {}
        for boundary in self.point_boundaries:
            stop = int(boundary["batch_stop_exclusive"])
            if stop in self.point_labels_at_stop:
                raise IntegrationError(
                    "ledger maps multiple validation labels to one batch stop"
                )
            self.point_labels_at_stop[stop] = [boundary["label"]]
        self.batch_audits = [
            self._make_batch_audit(index) for index in range(len(self.batches))
        ]
        self.total_batch_count = len(self.batches)
        self.start_batch_index = 0
        self.n_sweeps = 20
        self.collate_dataset = self.datasets["R"]
        if not hasattr(self.collate_dataset, "collate_fn"):
            raise IntegrationError("R dataset does not expose collate_fn")

    def _make_batch_audit(self, index: int) -> dict[str, Any]:
        batch = self.batches[index]
        before = (
            self.batches[index - 1]["exposure_after"]
            if index > 0
            else {source: 0 for source in EXPOSURE_SOURCES}
        )
        return {
            "schema": "anewomni.mg.batch_audit.v1",
            "ledger_sha256": self.ledger_sha256,
            "batch_index": index,
            "batch_id": batch["batch_id"],
            "batch_payload_sha256": batch["batch_payload_sha256"],
            "checkpoint_segment_end": batch["checkpoint_segment_end"],
            "entries": [
                {
                    "occurrence_id": entry["occurrence_id"],
                    "source": entry["source"],
                    "dataset_source": entry["dataset_source"],
                    "sample_id": entry["sample_id"],
                    "index_key": entry["index_key"],
                    "budget_weight": entry["budget_weight"],
                    "intentional_repeat": entry["intentional_repeat"],
                    **{
                        field: entry[field]
                        for field in (
                            "old_manifest_sample_ref_id",
                            "old_manifest_payload_sha256",
                            "old_manifest_properties_sha256",
                        )
                        if field in entry
                    },
                }
                for entry in batch["entries"]
            ],
            "source_sample_counts": batch["source_sample_counts"],
            "source_budget": batch["source_budget"],
            "exposure_before": before,
            "exposure_after": batch["exposure_after"],
            "point_labels_reached": self.point_labels_at_stop.get(index + 1, []),
        }

    def set_start_batch(self, next_batch_index: int) -> None:
        if isinstance(next_batch_index, bool) or not isinstance(next_batch_index, int):
            raise IntegrationError("next_batch_index must be an integer")
        if not 0 <= next_batch_index <= self.total_batch_count:
            raise IntegrationError(
                f"next_batch_index {next_batch_index} outside [0, {self.total_batch_count}]"
            )
        self.start_batch_index = next_batch_index

    def update_epoch(self) -> None:
        # The entire p0.25..p20 trajectory is already frozen.
        return

    def __len__(self) -> int:
        return self.total_batch_count - self.start_batch_index

    def __getitem__(self, index: int) -> list[dict[str, Any]]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("batch index must be an integer")
        absolute = self.start_batch_index + index
        if not 0 <= absolute < self.total_batch_count:
            raise IndexError(index)
        result: list[dict[str, Any]] = []
        for entry in self.batches[absolute]["entries"]:
            dataset_name = entry["dataset_source"]
            dataset_index = self._key_to_index[dataset_name][entry["index_key"]]
            payload = self.datasets[dataset_name][dataset_index]
            result.append(
                {
                    ENVELOPE_PAYLOAD: payload,
                    ENVELOPE_ENTRY: {
                        "occurrence_id": entry["occurrence_id"],
                        "source": entry["source"],
                        "dataset_source": dataset_name,
                        "index_key": entry["index_key"],
                    },
                }
            )
        return result

    def collate_fn(
        self, dataloader_batch: Sequence[list[dict[str, Any]]]
    ) -> dict[str, Any]:
        # Formal DataLoader must use batch_size=1.  Fusing multiple frozen
        # minibatches would erase checkpoint boundaries and exposure accounting.
        if not isinstance(dataloader_batch, Sequence) or len(dataloader_batch) != 1:
            raise IntegrationError(
                "SourceAwareFrozenBatchWrapper requires DataLoader batch_size=1"
            )
        minibatch = dataloader_batch[0]
        if not isinstance(minibatch, list) or not minibatch:
            raise IntegrationError("frozen minibatch envelope is malformed or empty")
        first_entry = minibatch[0].get(ENVELOPE_ENTRY, {})
        occurrence_id = first_entry.get("occurrence_id")
        try:
            absolute = int(occurrence_id.split(":", 1)[1])  # not a batch index
        except (AttributeError, ValueError, IndexError) as exc:
            raise IntegrationError(
                "minibatch occurrence envelope is malformed"
            ) from exc
        # Find by the exact ordered occurrence tuple; this is robust when a
        # source-local occurrence index is not equal to the global batch index.
        observed_occurrences = [
            envelope.get(ENVELOPE_ENTRY, {}).get("occurrence_id")
            for envelope in minibatch
        ]
        batch_index = self._occurrences_to_batch.get(tuple(observed_occurrences))
        if batch_index is None or batch_index < self.start_batch_index:
            raise IntegrationError(
                f"could not identify exactly one frozen batch from occurrence order; "
                f"batch_index={batch_index}, first_source_position={absolute}"
            )
        payloads = [envelope[ENVELOPE_PAYLOAD] for envelope in minibatch]
        model_batch = self.collate_dataset.collate_fn(payloads)
        if not isinstance(model_batch, dict):
            raise IntegrationError(
                "AnewOmni MoleculeDataset.collate_fn must return a dict"
            )
        if AUDIT_FIELD in model_batch:
            raise IntegrationError(
                f"model batch already contains reserved field {AUDIT_FIELD}"
            )
        model_batch[AUDIT_FIELD] = self.batch_audits[batch_index]
        return model_batch


def pop_model_batch_audit(
    batch: Any, expected_batch_index: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remove audit-only metadata before any ``to_device`` or model forward."""

    if not isinstance(batch, dict):
        raise IntegrationError("source-aware model batch must be a dict")
    if AUDIT_FIELD not in batch:
        raise IntegrationError(f"source-aware model batch lacks {AUDIT_FIELD}")
    model_batch = dict(batch)
    audit = model_batch.pop(AUDIT_FIELD)
    if not isinstance(audit, dict) or audit.get("batch_index") != expected_batch_index:
        raise IntegrationError(
            f"batch audit index {getattr(audit, 'get', lambda *_: None)('batch_index')} "
            f"!= expected {expected_batch_index}"
        )
    # Round-trip guarantees no tensor/object accidentally enters JSONL, and
    # makes the audit independent from future mutation of the batch object.
    audit = json.loads(canonical_bytes(audit))
    return model_batch, audit


def validate_smoke_contract(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise IntegrationError("smoke contract must be an object")
    expected = {
        "schema",
        "isolated_smoke",
        "max_successful_updates",
        "counts_toward_25_run",
        "fresh_output",
    }
    if set(value) != expected:
        raise IntegrationError("smoke contract fields are not exact")
    updates = value["max_successful_updates"]
    if value["schema"] != SMOKE_SCHEMA:
        raise IntegrationError(f"smoke schema must be {SMOKE_SCHEMA}")
    if (
        value["isolated_smoke"] is not True
        or value["counts_toward_25_run"] is not False
    ):
        raise IntegrationError(
            "smoke must be isolated and excluded from the 25-run inventory"
        )
    if value["fresh_output"] is not True:
        raise IntegrationError("smoke output must be fresh")
    if (
        isinstance(updates, bool)
        or not isinstance(updates, int)
        or not 1 <= updates <= 10
    ):
        raise IntegrationError("smoke max_successful_updates must be in [1, 10]")
    return dict(value)


def validate_validation_checkpoint_smoke_contract(value: Any) -> dict[str, Any]:
    """Validate the isolated smoke that exercises real validation/checkpoints.

    This is deliberately a different schema from ``SMOKE_SCHEMA``.  Its
    fields cannot be copied into the no-validation smoke (or vice versa) to
    change the behaviour of an already classified run.
    """

    if not isinstance(value, dict):
        raise IntegrationError("validation/checkpoint smoke contract must be an object")
    expected = {
        "schema",
        "isolated_validation_checkpoint_smoke",
        "max_successful_updates",
        "counts_toward_25_run",
        "fresh_output",
        "validation_and_checkpoint_pairs_required",
    }
    if set(value) != expected:
        raise IntegrationError(
            "validation/checkpoint smoke contract fields are not exact"
        )
    updates = value["max_successful_updates"]
    if value["schema"] != VALIDATION_CHECKPOINT_SMOKE_SCHEMA:
        raise IntegrationError(
            "validation/checkpoint smoke schema must be "
            f"{VALIDATION_CHECKPOINT_SMOKE_SCHEMA}"
        )
    if (
        value["isolated_validation_checkpoint_smoke"] is not True
        or value["counts_toward_25_run"] is not False
    ):
        raise IntegrationError(
            "validation/checkpoint smoke must be isolated and excluded from "
            "the 25-run inventory"
        )
    if value["fresh_output"] is not True:
        raise IntegrationError("validation/checkpoint smoke output must be fresh")
    if value["validation_and_checkpoint_pairs_required"] is not True:
        raise IntegrationError(
            "validation/checkpoint smoke requires every reached validation "
            "and durable checkpoint pair"
        )
    if (
        isinstance(updates, bool)
        or not isinstance(updates, int)
        or not 1 <= updates <= 10
    ):
        raise IntegrationError(
            "validation/checkpoint smoke max_successful_updates must be in [1, 10]"
        )
    return dict(value)


def validate_isolated_smoke_contracts(
    smoke_contract: Mapping[str, Any] | None,
    validation_checkpoint_smoke_contract: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and make the two isolated smoke modes strongly exclusive."""

    if smoke_contract is not None and validation_checkpoint_smoke_contract is not None:
        raise IntegrationError(
            "no-validation smoke and validation/checkpoint smoke are mutually exclusive"
        )
    smoke = (
        validate_smoke_contract(smoke_contract) if smoke_contract is not None else None
    )
    validation_smoke = (
        validate_validation_checkpoint_smoke_contract(
            validation_checkpoint_smoke_contract
        )
        if validation_checkpoint_smoke_contract is not None
        else None
    )
    return smoke, validation_smoke


def expected_boundary_validations(wrapper: Any, max_successful_updates: int) -> int:
    """Count frozen boundary labels whose batch stop is within an update cap."""

    if (
        isinstance(max_successful_updates, bool)
        or not isinstance(max_successful_updates, int)
        or max_successful_updates < 0
    ):
        raise IntegrationError("max_successful_updates must be an integer >= 0")
    point_labels_at_stop = getattr(wrapper, "point_labels_at_stop", None)
    if not isinstance(point_labels_at_stop, dict):
        raise IntegrationError("wrapper point_labels_at_stop is absent or malformed")
    count = 0
    for stop, labels in point_labels_at_stop.items():
        if isinstance(stop, bool) or not isinstance(stop, int) or stop <= 0:
            raise IntegrationError("wrapper contains an invalid boundary stop")
        if (
            not isinstance(labels, list)
            or len(labels) != 1
            or not all(isinstance(label, str) and label for label in labels)
        ):
            raise IntegrationError(
                "wrapper must map exactly one validation label to each boundary stop"
            )
        if stop <= max_successful_updates:
            count += len(labels)
    return count


def commit_completed_validation(owner: Any, save_checkpoint: Any) -> Any:
    """Persist one successful validation with the new count inside ``.states``.

    The caller must finish and log every validation metric before entering this
    transaction.  ``save_checkpoint`` observes the incremented count; if saving
    fails, the in-memory counter is restored and no later code may seal the
    partial checkpoint pair.
    """

    previous = getattr(owner, "completed_validations", None)
    if isinstance(previous, bool) or not isinstance(previous, int) or previous < 0:
        raise IntegrationError("completed_validations must be an integer >= 0")
    if not callable(save_checkpoint):
        raise IntegrationError("save_checkpoint must be callable")
    owner.completed_validations = previous + 1
    try:
        return save_checkpoint()
    except Exception:
        owner.completed_validations = previous
        raise


def _fsync_regular_file(path: Path) -> None:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise IntegrationError(
            f"checkpoint temp is absent, symlinked, or empty: {path}"
        )
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def checkpoint_pair_seal_path(checkpoint_path: str | Path) -> Path:
    return Path(str(Path(checkpoint_path)) + ".pair.json")


def is_committed_checkpoint_pair(checkpoint_path: str | Path) -> bool:
    """Accept a model/states pair only when its detached byte seal is valid."""

    checkpoint = Path(checkpoint_path)
    states = Path(str(checkpoint) + ".states")
    pair_seal = checkpoint_pair_seal_path(checkpoint)
    try:
        if any(
            not path.is_file() or path.is_symlink() or path.stat().st_size <= 0
            for path in (checkpoint, states, pair_seal)
        ):
            return False
        _, seal_bytes = read_regular_file_once(pair_seal, "checkpoint pair seal")
        seal = json.loads(seal_bytes)
        if not isinstance(seal, dict):
            return False
        payload = dict(seal)
        declared = payload.pop("payload_sha256", None)
        if (
            seal.get("schema") != CHECKPOINT_PAIR_SEAL_SCHEMA
            or seal.get("status") != "committed"
            or canonical_sha256(payload) != declared
        ):
            return False
        for role, path in (("model", checkpoint), ("states", states)):
            _, value = read_regular_file_once(path, f"checkpoint {role}")
            if seal.get(role) != {
                "path": str(path),
                "bytes": len(value),
                "sha256": hashlib.sha256(value).hexdigest(),
            }:
                return False
        audit = seal.get("audit")
        if not isinstance(audit, dict):
            return False
        _, audit_bytes = read_regular_file_once(
            audit.get("path", ""), "checkpoint-bound audit JSONL"
        )
        prefix_bytes = audit.get("prefix_bytes")
        if (
            isinstance(prefix_bytes, bool)
            or not isinstance(prefix_bytes, int)
            or prefix_bytes <= 0
            or len(audit_bytes) < prefix_bytes
            or hashlib.sha256(audit_bytes[:prefix_bytes]).hexdigest()
            != audit.get("prefix_sha256")
        ):
            return False
        return True
    except (LedgerError, OSError, ValueError, json.JSONDecodeError):
        return False


def _checkpoint_writer_receipt(
    value: Any,
    role: str,
    provenance_sha256: str,
    *,
    model_file_sha256: str | None = None,
) -> None:
    expected_kind = (
        "state_dict_with_formal_provenance"
        if role == "model"
        else "optimizer_states_with_formal_provenance"
    )
    expected = {
        "payload_kind": expected_kind,
        "checkpoint_provenance_sha256": provenance_sha256,
    }
    if role == "states":
        expected["bound_model_file_sha256"] = model_file_sha256
    if value != expected:
        raise IntegrationError(
            f"checkpoint {role} writer did not attest embedded provenance"
        )


def durable_checkpoint_pair(
    checkpoint_path: str | Path,
    write_model: Any,
    write_states: Any,
    *,
    checkpoint_provenance: Mapping[str, Any],
    failure_injector: Any = None,
) -> tuple[str, str]:
    """Commit model + states + audit provenance behind one byte-level seal."""

    checkpoint = Path(checkpoint_path)
    states = Path(str(checkpoint) + ".states")
    pair_seal = checkpoint_pair_seal_path(checkpoint)
    parent = checkpoint.parent
    if not checkpoint.is_absolute() or checkpoint.suffix != ".ckpt":
        raise IntegrationError(
            "checkpoint final path must be absolute and end in .ckpt"
        )
    if not parent.is_dir() or parent.is_symlink():
        raise IntegrationError("checkpoint parent must be a regular existing directory")
    for final in (checkpoint, states, pair_seal):
        if final.exists() or final.is_symlink():
            raise IntegrationError(f"fresh-only: refusing checkpoint final {final}")
    if not callable(write_model) or not callable(write_states):
        raise IntegrationError("checkpoint writers must be callable")
    if failure_injector is not None and not callable(failure_injector):
        raise IntegrationError("failure_injector must be callable")
    provenance = dict(checkpoint_provenance)
    provenance_sha = provenance.pop("canonical_sha256", None)
    audit = provenance.get("audit")
    if (
        provenance.get("schema") != CHECKPOINT_PAIR_PROVENANCE_SCHEMA
        or not _sha256_literal(provenance_sha, "checkpoint provenance SHA")
        or canonical_sha256(provenance) != provenance_sha
        or not isinstance(audit, Mapping)
        or isinstance(audit.get("record_count"), bool)
        or not isinstance(audit.get("record_count"), int)
        or audit.get("record_count") <= 0
        or not _sha256_literal(audit.get("tail_sha256"), "audit tail SHA")
    ):
        raise IntegrationError("checkpoint pair provenance is invalid")

    model_fd, model_temp_text = tempfile.mkstemp(
        prefix=f".{checkpoint.name}.model.", suffix=".tmp", dir=parent
    )
    states_fd, states_temp_text = tempfile.mkstemp(
        prefix=f".{checkpoint.name}.states.", suffix=".tmp", dir=parent
    )
    seal_fd, seal_temp_text = tempfile.mkstemp(
        prefix=f".{checkpoint.name}.pair.", suffix=".tmp", dir=parent
    )
    os.close(model_fd)
    os.close(states_fd)
    os.close(seal_fd)
    model_temp = Path(model_temp_text)
    states_temp = Path(states_temp_text)
    seal_temp = Path(seal_temp_text)

    def inject(stage: str) -> None:
        if failure_injector is not None:
            failure_injector(stage)

    try:
        model_receipt = write_model(str(model_temp), dict(checkpoint_provenance))
        _checkpoint_writer_receipt(model_receipt, "model", provenance_sha)
        _fsync_regular_file(model_temp)
        inject("after_model_fsync")
        model_temp_sha = _runtime_file_record(
            model_temp, "checkpoint temporary model"
        )["sha256"]
        states_receipt = write_states(
            str(states_temp),
            dict(checkpoint_provenance),
            model_temp_sha,
        )
        _checkpoint_writer_receipt(
            states_receipt,
            "states",
            provenance_sha,
            model_file_sha256=model_temp_sha,
        )
        _fsync_regular_file(states_temp)
        inject("after_states_fsync")
        if any(path.exists() or path.is_symlink() for path in (states, checkpoint, pair_seal)):
            raise IntegrationError("checkpoint final appeared during fresh commit")
        os.replace(states_temp, states)
        _fsync_directory(parent)
        inject("after_states_rename")
        os.replace(model_temp, checkpoint)
        _fsync_directory(parent)
        inject("after_model_rename")
        model_record = _runtime_file_record(checkpoint, "checkpoint model")
        states_record = _runtime_file_record(states, "checkpoint states")
        seal = {
            "schema": CHECKPOINT_PAIR_SEAL_SCHEMA,
            "status": "committed",
            "checkpoint_provenance_sha256": provenance_sha,
            "audit": dict(audit),
            "model": model_record,
            "states": states_record,
        }
        seal["payload_sha256"] = canonical_sha256(seal)
        with seal_temp.open("r+b") as handle:
            handle.write(canonical_bytes(seal) + b"\n")
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
        inject("after_seal_fsync")
        os.replace(seal_temp, pair_seal)
        try:
            _fsync_directory(parent)
            if not is_committed_checkpoint_pair(checkpoint):
                raise IntegrationError("checkpoint pair is not visible after commit")
        except Exception:
            try:
                pair_seal.unlink()
                _fsync_directory(parent)
            except FileNotFoundError:
                pass
            raise
        return str(checkpoint), str(states)
    except BaseException:
        # Without the seal there is no committed pair.  Retract a model final
        # that may have appeared; states-only debris preserves interruption
        # evidence while remaining unusable as a checkpoint.
        if not pair_seal.exists() and checkpoint.exists() and not checkpoint.is_symlink():
            try:
                checkpoint.unlink()
                _fsync_directory(parent)
            except FileNotFoundError:
                pass
        raise
    finally:
        for temporary in (model_temp, states_temp, seal_temp):
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def _record_without_hash(record: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(record)
    value.pop("record_sha256", None)
    return value


class SuccessfulUpdateAuditTrail:
    """Append-only, hash-chained JSONL for *successful* optimizer updates."""

    def __init__(
        self,
        wrapper: SourceAwareFrozenBatchWrapper,
        jsonl_path: str,
        *,
        attempt_id: str,
        formal_launch_binding_sha256: str,
        runtime_provenance: Mapping[str, Any],
        tensorboard_writer: Any = None,
        resume: bool = False,
    ) -> None:
        self.wrapper = wrapper
        self.run_id = wrapper.ledger.get("run_id")
        if not isinstance(self.run_id, str) or not self.run_id:
            raise IntegrationError("source-aware ledger run_id is absent")
        self.attempt_id = _safe_attempt_id(attempt_id)
        self.formal_launch_binding_sha256 = _sha256_literal(
            formal_launch_binding_sha256,
            "formal_launch_binding_sha256",
        )
        self.runtime_provenance = dict(runtime_provenance)
        provenance_payload = dict(self.runtime_provenance)
        provenance_sha = provenance_payload.pop("canonical_sha256", None)
        if (
            self.runtime_provenance.get("schema") != RUNTIME_PROVENANCE_SCHEMA
            or provenance_sha != canonical_sha256(provenance_payload)
            or self.runtime_provenance.get("run_id") != self.run_id
            or self.runtime_provenance.get("attempt_id") != self.attempt_id
            or self.runtime_provenance.get("formal_launch_binding_sha256")
            != self.formal_launch_binding_sha256
        ):
            raise IntegrationError("runtime provenance differs from audit identity")
        self.path = Path(jsonl_path).resolve()
        self.writer = tensorboard_writer
        self.records: list[dict[str, Any]] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            raise IntegrationError(
                "formal checkpoint resume is disabled: preserve this attempt and "
                "restart from the bound base checkpoint in a fresh attempt directory"
            )
        try:
            with self.path.open("xb"):
                pass
        except FileExistsError as exc:
            raise IntegrationError(
                f"fresh-only: refusing existing audit JSONL {self.path}"
            ) from exc
        self.next_batch_index = len(self.records)

    def _load_and_verify(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        previous_sha: str | None = None
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise IntegrationError(f"cannot read audit JSONL: {exc}") from exc
        for line_number, line in enumerate(lines, 1):
            if not line:
                raise IntegrationError(f"blank/partial audit row {line_number}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IntegrationError(f"malformed audit row {line_number}") from exc
            if not isinstance(record, dict):
                raise IntegrationError(f"audit row {line_number} is not an object")
            actual_sha = canonical_sha256(_record_without_hash(record))
            if actual_sha != record.get("record_sha256"):
                raise IntegrationError(f"audit row {line_number} record SHA mismatch")
            batch_index = line_number - 1
            expected_batch = (
                self.wrapper.batches[batch_index]
                if batch_index < self.wrapper.total_batch_count
                else None
            )
            if expected_batch is None:
                raise IntegrationError("audit has more rows than frozen batches")
            expected = {
                "schema": AUDIT_RECORD_SCHEMA,
                "run_id": self.run_id,
                "attempt_id": self.attempt_id,
                "formal_launch_binding_sha256": (
                    self.formal_launch_binding_sha256
                ),
                "runtime_provenance": self.runtime_provenance,
                "ledger_sha256": self.wrapper.ledger_sha256,
                "successful_step": line_number,
                "batch_index": batch_index,
                "batch_id": expected_batch["batch_id"],
                "batch_payload_sha256": expected_batch["batch_payload_sha256"],
                "exposure_after": expected_batch["exposure_after"],
                "source_sample_counts": expected_batch["source_sample_counts"],
                "source_budget": expected_batch["source_budget"],
                "point_labels_reached": self.wrapper.point_labels_at_stop.get(
                    line_number, []
                ),
                "previous_record_sha256": previous_sha,
            }
            if _record_without_hash(record) != expected:
                raise IntegrationError(
                    f"audit row {line_number} does not match frozen ledger"
                )
            records.append(record)
            previous_sha = record["record_sha256"]
        return records

    @property
    def exposure(self) -> dict[str, int]:
        if not self.records:
            return {source: 0 for source in EXPOSURE_SOURCES}
        return dict(self.records[-1]["exposure_after"])

    @property
    def tail_sha256(self) -> str | None:
        return self.records[-1]["record_sha256"] if self.records else None

    def checkpoint_progress(self) -> dict[str, Any]:
        labels = list(
            self.wrapper.point_labels_at_stop.get(self.next_batch_index, [])
        )
        if len(labels) != 1:
            raise IntegrationError(
                "formal checkpoint must occur at exactly one frozen curve label"
            )
        next_id = (
            self.wrapper.batch_ids[self.next_batch_index]
            if self.next_batch_index < self.wrapper.total_batch_count
            else None
        )
        return {
            "schema": CHECKPOINT_PROGRESS_SCHEMA,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "formal_launch_binding_sha256": self.formal_launch_binding_sha256,
            "runtime_provenance": self.runtime_provenance,
            "ledger_sha256": self.wrapper.ledger_sha256,
            "next_batch_index": self.next_batch_index,
            "next_batch_id": next_id,
            "exposure": self.exposure,
            "audit_record_count": len(self.records),
            "audit_tail_sha256": self.tail_sha256,
            "curve_point_label": labels[0],
            "curve_point_labels": labels,
        }

    def commit_success(
        self, batch_audit: Mapping[str, Any], successful_step: int
    ) -> dict[str, Any]:
        batch_index = self.next_batch_index
        if successful_step != batch_index + 1:
            raise IntegrationError(
                f"successful_step {successful_step} != expected {batch_index + 1}"
            )
        expected_audit = self.wrapper.batch_audits[batch_index]
        if dict(batch_audit) != expected_audit:
            raise IntegrationError(
                f"successful batch {batch_index} audit differs from ledger"
            )
        record: dict[str, Any] = {
            "schema": AUDIT_RECORD_SCHEMA,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "formal_launch_binding_sha256": self.formal_launch_binding_sha256,
            "runtime_provenance": self.runtime_provenance,
            "ledger_sha256": self.wrapper.ledger_sha256,
            "successful_step": successful_step,
            "batch_index": batch_index,
            "batch_id": expected_audit["batch_id"],
            "batch_payload_sha256": expected_audit["batch_payload_sha256"],
            "exposure_after": expected_audit["exposure_after"],
            "source_sample_counts": expected_audit["source_sample_counts"],
            "source_budget": expected_audit["source_budget"],
            "point_labels_reached": expected_audit["point_labels_reached"],
            "previous_record_sha256": self.tail_sha256,
        }
        record["record_sha256"] = canonical_sha256(record)
        encoded = canonical_bytes(record) + b"\n"
        with self.path.open("ab") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        self.records.append(record)
        self.next_batch_index += 1
        self._write_tensorboard(record)
        return record

    def _write_tensorboard(self, record: Mapping[str, Any]) -> None:
        if self.writer is None:
            return
        step = int(record["successful_step"])
        for source in EXPOSURE_SOURCES:
            self.writer.add_scalar(
                f"audit/source_budget/{source}",
                record["exposure_after"][source],
                step,
            )
            cumulative_count = sum(
                row["source_sample_counts"][source] for row in self.records
            )
            self.writer.add_scalar(
                f"audit/source_occurrences/{source}", cumulative_count, step
            )
        self.writer.add_scalar(
            "audit/R_core/pass_equivalent",
            record["exposure_after"]["R_core"]
            / self.wrapper.ledger["real_pass_budget"],
            step,
        )
        for label in record["point_labels_reached"]:
            self.writer.add_scalar(f"audit/curve_point/{label}", 1, step)
        flush = getattr(self.writer, "flush", None)
        if callable(flush):
            flush()


class SourceAwareTrainerSession:
    """Small trainer-facing state machine used by the integration patch."""

    def __init__(
        self,
        wrapper: SourceAwareFrozenBatchWrapper,
        jsonl_path: str,
        *,
        attempt_id: str,
        formal_launch_binding_sha256: str,
        runtime_provenance: Mapping[str, Any],
        tensorboard_writer: Any = None,
        resume_checkpoint_attrs: Mapping[str, Any] | None = None,
        smoke_contract: Mapping[str, Any] | None = None,
        validation_checkpoint_smoke_contract: Mapping[str, Any] | None = None,
    ) -> None:
        self.wrapper = wrapper
        self.smoke, self.validation_checkpoint_smoke = (
            validate_isolated_smoke_contracts(
                smoke_contract,
                validation_checkpoint_smoke_contract,
            )
        )
        self.isolated_contract = self.smoke or self.validation_checkpoint_smoke
        if resume_checkpoint_attrs is not None:
            raise IntegrationError(
                "formal checkpoint resume is disabled: keep the interrupted attempt "
                "immutable and start a new attempt from the bound base checkpoint"
            )
        self.trail = SuccessfulUpdateAuditTrail(
            wrapper,
            jsonl_path,
            attempt_id=attempt_id,
            formal_launch_binding_sha256=formal_launch_binding_sha256,
            runtime_provenance=runtime_provenance,
            tensorboard_writer=tensorboard_writer,
            resume=False,
        )
        wrapper.set_start_batch(self.trail.next_batch_index)

    @property
    def next_batch_index(self) -> int:
        return self.trail.next_batch_index

    @property
    def max_successful_updates(self) -> int | None:
        if self.isolated_contract is None:
            return None
        return int(self.isolated_contract["max_successful_updates"])

    @property
    def expected_validation_count(self) -> int:
        if self.validation_checkpoint_smoke is not None:
            return expected_boundary_validations(
                self.wrapper,
                self.validation_checkpoint_smoke["max_successful_updates"],
            )
        if self.smoke is not None:
            return 0
        return sum(len(labels) for labels in self.wrapper.point_labels_at_stop.values())

    def prepare(
        self, batch: Any, global_step: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if global_step != self.next_batch_index:
            raise IntegrationError(
                f"trainer global_step={global_step} != ledger next batch {self.next_batch_index}"
            )
        if (
            self.max_successful_updates is not None
            and global_step >= self.max_successful_updates
        ):
            raise IntegrationError("isolated smoke successful-update cap reached")
        return pop_model_batch_audit(batch, global_step)

    def commit(
        self, audit: Mapping[str, Any], global_step_after_optimizer: int
    ) -> dict[str, Any]:
        if (
            self.max_successful_updates is not None
            and global_step_after_optimizer > self.max_successful_updates
        ):
            raise IntegrationError("isolated smoke exceeded max successful updates")
        return self.trail.commit_success(audit, global_step_after_optimizer)

    def checkpoint_attrs(self) -> dict[str, Any]:
        return {
            "source_aware_progress": self.trail.checkpoint_progress(),
            "formal_runtime_provenance": self.trail.runtime_provenance,
        }

    def checkpoint_provenance(self, model_state_sha256: str) -> dict[str, Any]:
        """Freeze the exact audit prefix and state-dict identity for one boundary."""

        model_sha = _sha256_literal(model_state_sha256, "model state SHA")
        verified_records = self.trail._load_and_verify()
        if verified_records != self.trail.records or not verified_records:
            raise IntegrationError("checkpoint audit trail is not durably synchronized")
        _, audit_bytes = read_regular_file_once(
            self.trail.path, "successful-update audit JSONL"
        )
        expected_prefix = b"".join(
            canonical_bytes(record) + b"\n" for record in verified_records
        )
        if audit_bytes != expected_prefix:
            raise IntegrationError("checkpoint audit bytes differ from verified records")
        progress = self.trail.checkpoint_progress()
        provenance = {
            "schema": CHECKPOINT_PAIR_PROVENANCE_SCHEMA,
            "run_id": self.trail.run_id,
            "attempt_id": self.trail.attempt_id,
            "formal_launch_binding_sha256": self.trail.formal_launch_binding_sha256,
            "runtime_provenance_sha256": self.trail.runtime_provenance[
                "canonical_sha256"
            ],
            "ledger_sha256": self.wrapper.ledger_sha256,
            "curve_point_label": progress["curve_point_label"],
            "source_aware_progress": progress,
            "model_state_sha256": model_sha,
            "audit": {
                "path": str(self.trail.path),
                "record_count": len(verified_records),
                "tail_sha256": verified_records[-1]["record_sha256"],
                "prefix_bytes": len(expected_prefix),
                "prefix_sha256": hashlib.sha256(expected_prefix).hexdigest(),
            },
        }
        provenance["canonical_sha256"] = canonical_sha256(provenance)
        return provenance

    def validation_labels_now(self) -> list[str]:
        if self.smoke is not None:
            # The isolated smoke checks load/collate/forward/backward/update and
            # audit wiring only.  It is not a curve point and must not emit a
            # validation result that could be confused with one of the 25 runs.
            return []
        return list(self.wrapper.point_labels_at_stop.get(self.next_batch_index, []))

    def finished(self) -> bool:
        if self.max_successful_updates is not None:
            return self.next_batch_index >= self.max_successful_updates
        return self.next_batch_index >= self.wrapper.total_batch_count

    def verify_finished(self, completed_validations: int) -> None:
        """Fail closed when an isolated boundary smoke missed a validation/pair."""

        if self.validation_checkpoint_smoke is None:
            return
        if not self.finished() or self.next_batch_index != self.max_successful_updates:
            raise IntegrationError(
                "validation/checkpoint smoke did not finish at its exact update cap"
            )
        if (
            isinstance(completed_validations, bool)
            or not isinstance(completed_validations, int)
            or completed_validations != self.expected_validation_count
        ):
            raise IntegrationError(
                "validation/checkpoint smoke completed_validations="
                f"{completed_validations!r}, expected {self.expected_validation_count}"
            )
