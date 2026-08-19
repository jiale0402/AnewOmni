# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import hashlib
import json
import os
from collections import Counter
from typing import Callable
from tqdm import tqdm

import numpy as np
import torch
import sympy

from utils import register as R


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fin:
        while True:
            chunk = fin.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_lines(lines):
    payload = ''.join(f'{line}\n' for line in lines).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _sha256_indexed_data(dataset, ordered_keys):
    digest = hashlib.sha256()
    for key, (_, start, end) in zip(ordered_keys, dataset._indexes):
        digest.update(f'{key}\t{int(start)}\t{int(end)}\n'.encode('utf-8'))
        digest.update(dataset._mmap[int(start):int(end)])
    return digest.hexdigest()


@R.register('MixDatasetWrapper')
class MixDatasetWrapper(torch.utils.data.Dataset):
    def __init__(self, datasets, collate_fn: Callable=None, weights=None) -> None:
        super().__init__()
        self.datasets = [R.recur_construct(dataset) for dataset in datasets]
        self.cum_len = []
        self.total_len = 0
        for dataset in self.datasets:
            self.total_len += len(dataset)
            self.cum_len.append(self.total_len)
        self.collate_fn = self.datasets[0].collate_fn if collate_fn is None else collate_fn
        if weights is not None: assert len(weights) == len(datasets)
        self.weights = weights
        self.dynamic_idx = []
        self.update_epoch()

    def _get_dataset_and_idx(self, idx: int):
        assert idx < self.total_len
        last_cum_len = 0
        for i, cum_len in enumerate(self.cum_len):
            if idx < cum_len:
                return self.datasets[i], idx - last_cum_len
            last_cum_len = cum_len
        return None, None  # this is not possible

    def update_epoch(self):
        for dataset in self.datasets:
            if hasattr(dataset, 'update_epoch'):
                dataset.update_epoch()
        if self.weights is None:
            self.dynamic_idx = [i for i in range(self.total_len)]
        else:
            self.dynamic_idx = []
            start_idx = 0
            for i, (w, dataset) in enumerate(zip(self.weights, self.datasets)):
                add_len, end_idx = int(len(dataset) * w), self.cum_len[i]
                self.dynamic_idx.extend(np.random.choice(
                    list(range(start_idx, end_idx)),
                    size=add_len, replace=True # maybe weight > 1.0
                ))
                start_idx = end_idx

    def get_len(self, idx):
        idx = self.dynamic_idx[idx]
        dataset, idx = self._get_dataset_and_idx(idx)
        return dataset.get_len(idx)

    def __len__(self):
        return len(self.dynamic_idx)
    
    def __getitem__(self, idx):
        idx = self.dynamic_idx[idx]
        dataset, idx = self._get_dataset_and_idx(idx)
        return dataset[idx]


@R.register('FrozenBatchWrapper')
class FrozenBatchWrapper(torch.utils.data.Dataset):
    """Replay an audited batch manifest without resampling or silent skips.

    The manifest is deliberately strict.  Each sweep must contain every row in
    the configured index exactly once, and each batch must satisfy the declared
    complexity bound.  A mismatch fails construction before a GPU is touched.
    """

    SCHEMA = 'anewomni.frozen_batches.v1'

    def __init__(self, dataset, manifest, complexity, ubound_per_batch,
                 n_use_max_in_batch=True, expected_sweeps=None,
                 expected_pairing_sha256=None):
        super().__init__()
        self.dataset = R.recur_construct(dataset)
        self.manifest_path = os.path.realpath(manifest)
        self.eval_func = sympy.lambdify('n', sympy.simplify(complexity))
        self.complexity = complexity
        self.ubound_per_batch = int(ubound_per_batch)
        self.n_use_max_in_batch = bool(n_use_max_in_batch)

        with open(self.manifest_path, 'r', encoding='utf-8') as fin:
            spec = json.load(fin)
        if spec.get('schema') != self.SCHEMA:
            raise ValueError(
                f'Frozen batch schema must be {self.SCHEMA!r}, got '
                f'{spec.get("schema")!r}')

        declared_manifest_sha = spec.get('manifest_payload_sha256')
        if not isinstance(declared_manifest_sha, str):
            raise ValueError('Manifest payload SHA is required')
        payload = dict(spec)
        payload.pop('manifest_payload_sha256')
        canonical = json.dumps(
            payload, sort_keys=True, separators=(',', ':'),
            ensure_ascii=False).encode('utf-8')
        actual = hashlib.sha256(canonical).hexdigest()
        if actual != declared_manifest_sha:
            raise ValueError(
                f'Manifest payload SHA mismatch: {actual} != '
                f'{declared_manifest_sha}')

        dataset_spec = spec.get('dataset')
        if not isinstance(dataset_spec, dict):
            raise ValueError('Manifest dataset field must be an object')
        index_path = os.path.realpath(dataset_spec['index_path'])
        loaded_index_path = getattr(self.dataset, '_index_path', None)
        if loaded_index_path is None:
            raise ValueError('Wrapped dataset does not expose its loaded index path')
        if os.path.realpath(loaded_index_path) != index_path:
            raise ValueError(
                f'Loaded index path {loaded_index_path} != manifest {index_path}')
        actual_index_sha = _sha256_file(index_path)
        if actual_index_sha != dataset_spec.get('index_sha256'):
            raise ValueError(
                f'Index SHA mismatch: {actual_index_sha} != '
                f'{dataset_spec.get("index_sha256")}')

        if getattr(self.dataset, 'resampler', None) is not None:
            raise ValueError('Frozen batches forbid dataset cluster resampling')
        dynamic_idxs = getattr(self.dataset, 'dynamic_idxs', None)
        if dynamic_idxs is not None and list(dynamic_idxs) != list(range(len(self.dataset))):
            raise ValueError('Frozen batches require identity dataset.dynamic_idxs')

        key_to_idx = {}
        ordered_keys = []
        for idx, raw_index in enumerate(self.dataset._indexes):
            sample_id, start, end = raw_index
            key = f'{sample_id}@{int(start)}:{int(end)}'
            if key in key_to_idx:
                raise ValueError(f'Duplicate sample key in loaded dataset: {key}')
            key_to_idx[key] = idx
            ordered_keys.append(key)
        if len(ordered_keys) != dataset_spec.get('sample_count'):
            raise ValueError(
                f'Sample count mismatch: {len(ordered_keys)} != '
                f'{dataset_spec.get("sample_count")}')
        ordered_keys_sha = _sha256_lines(ordered_keys)
        if ordered_keys_sha != dataset_spec.get('ordered_sample_keys_sha256'):
            raise ValueError(
                f'Ordered sample-key SHA mismatch: {ordered_keys_sha} != '
                f'{dataset_spec.get("ordered_sample_keys_sha256")}')
        if getattr(self.dataset, 'length_type', None) != dataset_spec.get('length_type'):
            raise ValueError(
                f'Length type mismatch: {getattr(self.dataset, "length_type", None)} '
                f'!= {dataset_spec.get("length_type")}')

        if spec.get('complexity') != complexity:
            raise ValueError(
                f'Complexity mismatch: {complexity!r} != {spec.get("complexity")!r}')
        if int(spec.get('ubound_per_batch', -1)) != self.ubound_per_batch:
            raise ValueError(
                f'Batch bound mismatch: {self.ubound_per_batch} != '
                f'{spec.get("ubound_per_batch")}')
        if bool(spec.get('n_use_max_in_batch')) != self.n_use_max_in_batch:
            raise ValueError('n_use_max_in_batch mismatch')
        data_path = os.path.realpath(dataset_spec['data_path'])
        loaded_data_path = getattr(self.dataset, '_data_path', None)
        if loaded_data_path is None:
            raise ValueError('Wrapped dataset does not expose its loaded data path')
        if os.path.realpath(loaded_data_path) != data_path:
            raise ValueError(
                f'Loaded data path {loaded_data_path} != manifest {data_path}')
        indexed_data_sha = _sha256_indexed_data(self.dataset, ordered_keys)
        if indexed_data_sha != dataset_spec.get('indexed_data_sha256'):
            raise ValueError(
                f'Indexed data SHA mismatch: {indexed_data_sha} != '
                f'{dataset_spec.get("indexed_data_sha256")}')

        domain = spec.get('domain')
        if domain not in {'seen', 'unseen'}:
            raise ValueError(f'Frozen manifest has invalid domain {domain!r}')
        pairing_map_path = os.path.realpath(spec['pairing_map_path'])
        pairing_map_sha = _sha256_file(pairing_map_path)
        if pairing_map_sha != spec.get('pairing_map_sha256'):
            raise ValueError(
                f'Pair-map SHA mismatch: {pairing_map_sha} != '
                f'{spec.get("pairing_map_sha256")}')
        expected_header = [
            'pair_id', 'seen_sample_key', 'unseen_sample_key', 'seen_atoms',
            'unseen_atoms', 'joint_atoms']
        pair_to_key = {}
        with open(pairing_map_path, 'r', encoding='utf-8') as fin:
            header = fin.readline().rstrip('\n').split('\t')
            if header != expected_header:
                raise ValueError(f'Unexpected pair-map header: {header}')
            key_column = 1 if domain == 'seen' else 2
            for line_number, line in enumerate(fin, 2):
                fields = line.rstrip('\n').split('\t')
                if len(fields) != len(expected_header):
                    raise ValueError(
                        f'Malformed pair-map row {line_number}')
                pair_id, key = fields[0], fields[key_column]
                try:
                    seen_atoms = int(fields[3])
                    unseen_atoms = int(fields[4])
                    joint_atoms = int(fields[5])
                except ValueError as exc:
                    raise ValueError(
                        f'Non-integer pair-map size at row {line_number}') from exc
                if seen_atoms <= 0 or unseen_atoms <= 0 or \
                        joint_atoms != max(seen_atoms, unseen_atoms):
                    raise ValueError(
                        f'Invalid pair-map sizes at row {line_number}')
                if key not in key_to_idx:
                    raise ValueError(
                        f'Pair-map row {line_number} has unknown domain key {key}')
                domain_atoms = seen_atoms if domain == 'seen' else unseen_atoms
                loaded_atoms = int(self.dataset.get_len(key_to_idx[key]))
                if domain_atoms != loaded_atoms:
                    raise ValueError(
                        f'Pair-map row {line_number} atom count {domain_atoms} '
                        f'!= loaded {loaded_atoms}')
                if pair_id in pair_to_key:
                    raise ValueError(f'Duplicate pair ID in pair map: {pair_id}')
                pair_to_key[pair_id] = key
        if len(pair_to_key) != len(ordered_keys):
            raise ValueError(
                f'Pair-map count {len(pair_to_key)} != dataset count '
                f'{len(ordered_keys)}')
        if set(pair_to_key.values()) != set(ordered_keys):
            raise ValueError(
                'Pair-map domain keys are not an exact dataset-key cover')

        sweeps = spec.get('sweeps')
        if not isinstance(sweeps, list) or not sweeps:
            raise ValueError('Manifest must contain at least one sweep')
        if expected_sweeps is not None and len(sweeps) != int(expected_sweeps):
            raise ValueError(f'Sweep count mismatch: {len(sweeps)} != {expected_sweeps}')

        expected_keys = set(ordered_keys)
        self.batch_indexes = []
        self.batch_ids = []
        self.batch_group_ids = []
        self.pair_ids = []
        first_pair_universe = None
        first_batch_groups = None
        batches_per_sweep = None
        for sweep_number, sweep in enumerate(sweeps):
            if sweep.get('sweep') != sweep_number:
                raise ValueError(
                    f'Non-canonical sweep number {sweep.get("sweep")} at '
                    f'position {sweep_number}')
            batches = sweep.get('batches')
            if not isinstance(batches, list) or not batches:
                raise ValueError(f'Sweep {sweep_number} has no batches')
            if batches_per_sweep is None:
                batches_per_sweep = len(batches)
            elif len(batches) != batches_per_sweep:
                raise ValueError(
                    f'Sweep {sweep_number} batch count {len(batches)} differs '
                    f'from sweep 0 count {batches_per_sweep}')
            sweep_keys = []
            sweep_pair_ids = []
            sweep_batch_groups = {}
            for batch_number, batch in enumerate(batches):
                batch_id = batch.get('batch_id')
                expected_batch_id = f's{sweep_number:02d}b{batch_number:06d}'
                if batch_id != expected_batch_id:
                    raise ValueError(
                        f'Non-canonical batch id {batch_id!r}; expected '
                        f'{expected_batch_id!r}')
                batch_group_id = batch.get('batch_group_id')
                if not isinstance(batch_group_id, str) or not batch_group_id:
                    raise ValueError(f'Batch {batch_id} lacks batch_group_id')
                if batch_group_id in sweep_batch_groups:
                    raise ValueError(
                        f'Sweep {sweep_number} repeats batch_group_id '
                        f'{batch_group_id!r}')
                sample_keys = batch.get('sample_keys')
                pair_ids = batch.get('pair_ids')
                if not isinstance(sample_keys, list) or not sample_keys:
                    raise ValueError(f'Batch {batch_id} is empty or malformed')
                if not isinstance(pair_ids, list) or len(pair_ids) != len(sample_keys):
                    raise ValueError(f'Batch {batch_id} has malformed pair_ids')
                if len(set(pair_ids)) != len(pair_ids):
                    raise ValueError(f'Batch {batch_id} repeats a pair_id')
                for pair_id, key in zip(pair_ids, sample_keys):
                    if pair_to_key.get(pair_id) != key:
                        raise ValueError(
                            f'Batch {batch_id} violates pair map for '
                            f'{pair_id}: {key} != {pair_to_key.get(pair_id)}')
                unknown = set(sample_keys) - expected_keys
                if unknown:
                    raise ValueError(
                        f'Batch {batch_id} references unknown keys: '
                        f'{sorted(unknown)[:3]}')

                indexes = [key_to_idx[key] for key in sample_keys]
                lengths = [int(self.dataset.get_len(i)) for i in indexes]
                if any(length <= 0 for length in lengths):
                    raise ValueError(f'Batch {batch_id} contains non-positive length')
                if self.n_use_max_in_batch:
                    cost = float(self.eval_func(max(lengths))) * len(lengths)
                else:
                    cost = sum(float(self.eval_func(length)) for length in lengths)
                if not np.isfinite(cost) or cost > self.ubound_per_batch:
                    raise ValueError(
                        f'Batch {batch_id} cost {cost} exceeds '
                        f'{self.ubound_per_batch}')

                declared_lengths = batch.get('lengths')
                if declared_lengths != lengths:
                    raise ValueError(
                        f'Batch {batch_id} loaded lengths differ from manifest')
                if batch.get('cost') != int(cost):
                    raise ValueError(
                        f'Batch {batch_id} cost differs: {batch.get("cost")} '
                        f'!= {int(cost)}')

                self.batch_indexes.append(indexes)
                self.batch_ids.append(batch_id)
                self.batch_group_ids.append(batch_group_id)
                self.pair_ids.append(pair_ids)
                sweep_keys.extend(sample_keys)
                sweep_pair_ids.extend(pair_ids)
                sweep_batch_groups[batch_group_id] = tuple(pair_ids)
            counts = Counter(sweep_keys)
            repeated = [key for key, count in counts.items() if count != 1]
            missing = expected_keys - set(sweep_keys)
            if repeated or missing or len(sweep_keys) != len(expected_keys):
                raise ValueError(
                    f'Sweep {sweep_number} is not an exact dataset cover: '
                    f'{len(repeated)} repeated, {len(missing)} missing, '
                    f'{len(sweep_keys)} rows vs {len(expected_keys)} expected')
            pair_counts = Counter(sweep_pair_ids)
            repeated_pairs = [
                pair_id for pair_id, count in pair_counts.items() if count != 1]
            if repeated_pairs or len(sweep_pair_ids) != len(expected_keys):
                raise ValueError(
                    f'Sweep {sweep_number} pair IDs are not a one-to-one cover: '
                    f'{len(repeated_pairs)} repeated, {len(sweep_pair_ids)} IDs '
                    f'vs {len(expected_keys)} expected')
            pair_universe = set(sweep_pair_ids)
            if first_pair_universe is None:
                first_pair_universe = pair_universe
            elif pair_universe != first_pair_universe:
                raise ValueError(
                    f'Sweep {sweep_number} pair-ID universe differs from sweep 0')
            if first_batch_groups is None:
                first_batch_groups = sweep_batch_groups
            elif sweep_batch_groups != first_batch_groups:
                raise ValueError(
                    f'Sweep {sweep_number} changes frozen batch membership')

        declared_schedule_sha = spec.get('schedule_sha256')
        schedule_lines = []
        for batch_id, batch_group_id, pair_ids, indexes in zip(
                self.batch_ids, self.batch_group_ids, self.pair_ids,
                self.batch_indexes):
            schedule_lines.append('\t'.join(
                [batch_id, batch_group_id, ','.join(pair_ids),
                 ','.join(ordered_keys[index] for index in indexes)]))
        schedule_sha = _sha256_lines(schedule_lines)
        if schedule_sha != declared_schedule_sha:
            raise ValueError(
                f'Schedule SHA mismatch: {schedule_sha} != '
                f'{declared_schedule_sha}')
        pairing_lines = [
            '\t'.join([batch_id, batch_group_id, ','.join(pair_ids)])
            for batch_id, batch_group_id, pair_ids in zip(
                self.batch_ids, self.batch_group_ids, self.pair_ids)
        ]
        pairing_sha = _sha256_lines(pairing_lines)
        if pairing_sha != spec.get('pairing_sha256'):
            raise ValueError(
                f'Computed pairing SHA mismatch: {pairing_sha} != '
                f'{spec.get("pairing_sha256")}')
        if expected_pairing_sha256 is not None and \
                pairing_sha != expected_pairing_sha256:
            raise ValueError(
                f'Pairing SHA mismatch: {pairing_sha} != '
                f'{expected_pairing_sha256}')
        self.manifest_sha256 = _sha256_file(self.manifest_path)
        self.schedule_sha256 = schedule_sha
        self.pairing_sha256 = pairing_sha
        self.n_sweeps = len(sweeps)
        self.batches_per_sweep = batches_per_sweep
        self.sample_count = len(ordered_keys)

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return self.__dict__[attr]
        if hasattr(self.dataset, attr):
            return getattr(self.dataset, attr)
        raise AttributeError(
            f"'FrozenBatchWrapper'(or '{type(self.dataset)}') has no "
            f"attribute '{attr}'")

    def update_epoch(self):
        # The full multi-sweep order lives in the manifest.  Re-forming batches
        # here would invalidate the paired experiment.
        return

    def __len__(self):
        return len(self.batch_indexes)

    def __getitem__(self, idx):
        return [self.dataset[i] for i in self.batch_indexes[idx]]

    def collate_fn(self, batched_batch):
        batch = []
        for minibatch in batched_batch:
            batch.extend(minibatch)
        return self.dataset.collate_fn(batch)


class StandardIterator:
    def __init__(self, indexes):
        self.indexes = indexes

    def __len__(self):
        return len(self.indexes)
    
    def __getitem__(self, i):
        return self.indexes[i]
    
    def prefecth(self, i):
        return self.__getitem__(i)

    def done_batch(self):
        pass
    

class PackIterator(StandardIterator):
    def __init__(self, indexes, lengths):
        super().__init__(indexes)
        
        self.ordered_indexes = sorted(self.indexes, key=lambda i: lengths[i], reverse=True)
        self.idx_to_sorted = { i: sorted_i for sorted_i, i in enumerate(self.ordered_indexes) }

        # for recording (dynamically change during iteration)
        self.not_visited = { idx: True for idx in self.indexes }
        self.last_visited = None
        self.within_batch = False

        # TODO: prefetch, and local batch bias

    def done_batch(self):
        self.with_in_batch = False

    def __getitem__(self, i, prefetch=False):
        if self.within_batch:
            rank = self.idx_to_sorted[self.last_visited]
            offset = 1
            while True:
                left, right = rank - offset, rank + offset
                idx = None
                if left >=0 and self.ordered_indexes[left] in self.not_visited:
                    idx = self.ordered_indexes[left]
                elif right < len(self.ordered_indexes) and self.ordered_indexes[right] in self.not_visited:
                    idx = self.ordered_indexes[right]
                offset += 1
                if idx is not None: break
        else: # start a new batch
            assert len(self.not_visited)
            for idx in self.not_visited:
                break
            if not prefetch:
                self.within_batch = True
        if not prefetch:
            self.last_visited = idx
            self.not_visited.pop(idx)
        return idx
    
    def prefecth(self, i):
        return self.__getitem__(i, prefetch=True)


@R.register('DynamicBatchWrapper')
class DynamicBatchWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, complexity, ubound_per_batch, n_use_max_in_batch=False, max_batch_size=None, pack_similar_len=False, silent=False) -> None:
        super().__init__()
        self.dataset = R.recur_construct(dataset)
        self.indexes = [i for i in range(len(self.dataset))]
        self.complexity = complexity
        self.eval_func = sympy.lambdify('n', sympy.simplify(complexity))
        self.ubound_per_batch = ubound_per_batch
        self.n_use_max_in_dataset = n_use_max_in_batch
        self.max_batch_size = max_batch_size
        if self.max_batch_size is None: self.max_batch_size = 1e10 # a very large value
        self.pack_similar_len = pack_similar_len
        if self.pack_similar_len: # put items with similar lengths together
            assert n_use_max_in_batch, 'Pack_similar_len enabled, but not in the mode n_use_max_in_batch' # otherwise the packing algorithm is not necessary
        self.silent = silent
        self.total_size = None
        self.batch_indexes = []
        self._form_batch()

    def __getattr__(self, attr):
        if attr in self.__dict__:
            return self.__dict__[attr]
        elif hasattr(self.dataset, attr):
            return getattr(self.dataset, attr)
        else:
            raise AttributeError(f"'DynamicBatchWrapper'(or '{type(self.dataset)}') object has no attribute '{attr}'")

    def update_epoch(self):
        if hasattr(self.dataset, 'update_epoch'):
            self.dataset.update_epoch()
        self._form_batch()

    ########## overload with your criterion ##########
    def _form_batch(self):

        np.random.shuffle(self.indexes)
        last_batch_indexes = self.batch_indexes
        self.batch_indexes = []

        cur_complexity = 0
        batch = []

        # if self.pack_similar_len:
        #     iterator = PackIterator(self.indexes, [self.dataset.get_len(i) for i in self.indexes])
        # else:
        #     iterator = StandardIterator(self.indexes)
        if self.pack_similar_len:
            batch_max_n = 0
            iterator = PackIterator(self.indexes, [self.dataset.get_len(i) for i in self.indexes])
            pbar = range(len(iterator))
            if not self.silent: pbar = tqdm(pbar, ascii=True)
            for idx in pbar:
                i = iterator.prefecth(idx)
                n = self.dataset.get_len(i)
                if self.eval_func(n) > self.ubound_per_batch:
                    i = iterator[idx] # record visited
                    continue
                batch_max_n = max(batch_max_n, n)
                cur_complexity = self.eval_func(batch_max_n) * len(batch)
                if (cur_complexity > self.ubound_per_batch) or (len(batch) >= self.max_batch_size):
                    self.batch_indexes.append(batch)
                    iterator.done_batch()
                    i = iterator[idx] # get a new one for a new batch
                    n = self.dataset.get_len(i)
                    batch = []
                    batch_max_n = n # for next batch
                batch.append(i)
            self.batch_indexes.append(batch)    # last batch

        elif self.n_use_max_in_dataset:
            batch_max_n = 0
            pbar = self.indexes
            if not self.silent: pbar = tqdm(pbar, ascii=True)
            for i in pbar:
                n = self.dataset.get_len(i)
                if self.eval_func(n) > self.ubound_per_batch:
                    continue
                batch_max_n = max(batch_max_n, n)
                cur_complexity = self.eval_func(batch_max_n) * len(batch)
                if (cur_complexity > self.ubound_per_batch) or (len(batch) >= self.max_batch_size):
                    self.batch_indexes.append(batch)
                    batch = []
                    batch_max_n = n # for next batch
                batch.append(i)
            self.batch_indexes.append(batch)    # last batch
        else:
            pbar = self.indexes
            if not self.silent: pbar = tqdm(pbar, ascii=True)
            for i in pbar:
                item_len = self.eval_func(self.dataset.get_len(i))
                if item_len > self.ubound_per_batch:
                    continue
                cur_complexity += item_len
                if (cur_complexity > self.ubound_per_batch) or (len(batch) >= self.max_batch_size):
                    self.batch_indexes.append(batch)
                    batch = []
                    cur_complexity = item_len
                batch.append(i)
            self.batch_indexes.append(batch)    # last batch

        if self.total_size is None:
            self.total_size = len(self.batch_indexes)
        else:
            # control the lengths of the dataset, otherwise the dataloader will raise error
            if len(self.batch_indexes) < self.total_size:
                num_add = self.total_size - len(self.batch_indexes)
                self.batch_indexes = self.batch_indexes + last_batch_indexes[:num_add]
            else:
                self.batch_indexes = self.batch_indexes[:self.total_size]

    def __len__(self):
        return len(self.batch_indexes)
    
    def __getitem__(self, idx):
        return [self.dataset[i] for i in self.batch_indexes[idx]]
    
    def collate_fn(self, batched_batch):
        batch = []
        for minibatch in batched_batch:
            batch.extend(minibatch)
        return self.dataset.collate_fn(batch)
