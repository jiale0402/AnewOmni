# Train/validation disjointness audit

This directory contains a minimal executable reproducer for a missing
train-versus-validation disjointness invariant in the molecular-glue training
patch.

Run it from the repository root:

```bash
python audit/reproduce_validation_overlap.py
```

The reproducer places the same sample key, `LEAK@0:1`, in the training source
and the frozen validation manifest. It then calls the patch's real
`materialize_ledger` and `frozen_validation_identity` functions. Both artifacts
are accepted, and the sample is scheduled for training while also remaining in
the validation identity.

Expected output:

```text
LEAK train occurrences: 20
accepted train/validation intersection: {'LEAK'}
```

This demonstrates that the submitted code does not enforce disjointness across
the independently validated training and validation artifacts. It does not, by
itself, establish that the unavailable production manifests or ledgers contain
an overlap.
