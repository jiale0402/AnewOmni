"""Reproduce acceptance of one sample in both training and validation."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import source_aware_ledger as ledger_api


def _source(name, samples):
    index_path = f"/fake/{name}/index.txt"
    return {
        "data_path": f"/fake/{name}/data.bin",
        "index_path": index_path,
        "data_sha256": "0" * 64,
        "index_sha256": "1" * 64,
        "sample_count": len(samples),
        "ordered_index_keys_sha256": ledger_api.sha256_lines(
            sample["index_key"] for sample in samples
        ),
        "ordered_sample_metadata_sha256": ledger_api.canonical_sha256(samples),
        "property_sidecars": ledger_api.forbidden_property_sidecar_identity(
            index_path, verify_absence=False
        ),
        "samples": samples,
    }


def _training_ids():
    samples = []
    for index in range(80):
        sample_id = "LEAK" if index == 0 else f"R{index}"
        samples.append(
            {
                "sample_id": sample_id,
                "index_key": f"{sample_id}@{index}:{index + 1}",
                "modeled_atoms": 1,
                "modeled_blocks": 1,
            }
        )

    training_input = {
        "schema": ledger_api.INPUT_SCHEMA,
        "run_id": "validation_overlap_reproducer",
        "stage": "ldm",
        "seed": 0,
        "fresh_only": True,
        "recipe": {
            "filler_kind": "none",
            "filler_ratio_to_R": "0",
            "old_ratio_to_R": "0",
        },
        "batching": {
            "complexity": "n*n",
            "ubound_per_batch": 10,
            "n_use_max_in_batch": True,
            "max_batch_size": 10,
        },
        "sources": {
            "R": _source("R", samples),
            "P": _source("P", []),
            "old": _source("old", []),
        },
        "metadata": {},
    }

    # Fake mmap paths avoid bundling data files. All semantic normalization,
    # scheduling, and ledger verification still execute.
    training_ledger = ledger_api.materialize_ledger(
        training_input, verify_files=False
    )
    training_ids = {
        entry["sample_id"]
        for batch in training_ledger["batches"]
        for entry in batch["entries"]
    }
    leak_occurrences = sum(
        entry["sample_id"] == "LEAK"
        for batch in training_ledger["batches"]
        for entry in batch["entries"]
    )
    assert leak_occurrences == 20
    return training_ids, leak_occurrences


def _validation_ids():
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        new_manifest_path = root / "new_mg_dev.json"
        pairing_map_path = root / "pairing.tsv"
        frozen_manifest_path = root / "frozen_validation.json"

        new_manifest_path.write_text(
            json.dumps(
                {
                    "schema": "anewomni.molecular_glue.sample_manifest.v1",
                    "status": "frozen",
                    "role": "new_mg_dev_manifest",
                    "sample_ids": ["LEAK"],
                }
            ),
            encoding="utf-8",
        )
        pairing_map_path.write_text(
            "pair_id\tseen_sample_key\tunseen_sample_key\t"
            "seen_atoms\tunseen_atoms\tjoint_atoms\n"
            "pair0\tLEAK@0:1\tLEAK@0:1\t1\t1\t1\n",
            encoding="utf-8",
        )

        batch_id = "s00b000000"
        group_id = "g0"
        pair_id = "pair0"
        pairing_line = f"{batch_id}\t{group_id}\t{pair_id}"
        frozen_manifest = {
            "schema": "anewomni.frozen_batches.v1",
            "pairing_map_path": str(pairing_map_path),
            "pairing_map_sha256": ledger_api.sha256_file(pairing_map_path),
            "pairing_sha256": ledger_api.sha256_lines([pairing_line]),
            "sweeps": [
                {
                    "sweep": 0,
                    "batches": [
                        {
                            "batch_id": batch_id,
                            "batch_group_id": group_id,
                            "pair_ids": [pair_id],
                            "sample_keys": ["LEAK@0:1"],
                        }
                    ],
                }
            ],
        }
        frozen_manifest["manifest_payload_sha256"] = (
            ledger_api.canonical_sha256(frozen_manifest)
        )
        frozen_manifest_path.write_text(
            json.dumps(frozen_manifest), encoding="utf-8"
        )

        identity = ledger_api.frozen_validation_identity(
            new_manifest_path, frozen_manifest_path
        )
        return set(identity["new_mg_dev_sample_ids"])


def main():
    training_ids, leak_occurrences = _training_ids()
    validation_ids = _validation_ids()
    intersection = training_ids & validation_ids
    assert intersection == {"LEAK"}
    print("LEAK train occurrences:", leak_occurrences)
    print("accepted train/validation intersection:", intersection)


if __name__ == "__main__":
    main()
