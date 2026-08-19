# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import re
import yaml
import hashlib
import json
import random
from decimal import Decimal, InvalidOperation
import sys
from copy import deepcopy
from tqdm import tqdm

import wandb
import atexit
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from utils.oom_decorator import OOMReturn, safe_backward
from utils.logger import print_log
from data.source_aware_frozen import (
    SourceAwareTrainerSession, claim_formal_attempt_output,
    commit_completed_validation, discover_runtime_code_records,
    durable_checkpoint_pair, expected_boundary_validations, sha256_file,
    validate_isolated_smoke_contracts,
    validate_formal_runtime_provenance,
    validate_optimizer_state_learning_rates, verify_formal_launch_binding)

########### Import your packages below ##########


def canonical_model_state_sha256(model, prefixes=None):
    prefixes = tuple(prefixes or ())
    digest = hashlib.sha256()
    matched = 0
    for name, value in sorted(model.state_dict().items()):
        if prefixes and not name.startswith(prefixes):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode('utf-8') + b'\0')
        digest.update(str(tensor.dtype).encode('ascii') + b'\0')
        digest.update(','.join(str(dim) for dim in tensor.shape).encode('ascii') + b'\0')
        digest.update(
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        matched += 1
    if prefixes and matched == 0:
        raise ValueError(f'No state keys matched frozen prefixes {prefixes}')
    return digest.hexdigest()


class TrainConfig:
    def __init__(self, save_dir, max_epoch=None, max_step=None, warmup=0,
                 metric_min_better=True, patience=3,
                 grad_clip=None, save_topk=-1,  # -1 for save all
                 grad_interval=1,  # parameter update interval
                 val_freq=1,       # frequence for validation
                 val_freq_mode='epoch',  # epoch / step
                 logger='tensorboard',          # tensorboard / wandb
                 find_unused_parameters=True,   # for DDP training
                 enable_mixed_precision=False,  # use mixed precision (FP16 or BF16, conditioned on the GPU)
                 continue_version=None,         # the version to continue (None for starting from ground up)
                 **kwargs):
        self.save_dir = save_dir
        self.max_epoch = max_epoch
        self.max_step = max_step
        assert not ((self.max_epoch is None) and (self.max_step is None)), 'At least one of max_epoch and max_step should be specified.'
        self.warmup = warmup
        self.metric_min_better = metric_min_better
        self.patience = patience if patience > 0 else max_epoch
        self.grad_clip = grad_clip
        self.save_topk = save_topk
        self.grad_interval = grad_interval
        self.val_freq = val_freq
        self.val_freq_mode = val_freq_mode
        assert self.val_freq_mode in ['epoch', 'step'], 'val_freq_mode must be epoch or step'
        self.logger = logger
        self.find_unused_parameters = find_unused_parameters
        self.enable_mixed_precision = enable_mixed_precision
        self.continue_version = continue_version
        self.__dict__.update(kwargs)

    def add_parameter(self, **kwargs):
        self.__dict__.update(kwargs)

    def __str__(self):
        return str(self.__class__) + ': ' + str(self.__dict__)


def move_optimizer_to_device(optimizer, device):
    state_dict = optimizer.state_dict()
    state_dict = Trainer.to_device(state_dict, device)
    optimizer.load_state_dict(state_dict)
    return optimizer


class Trainer:
    def __init__(self, model, train_loader, valid_loader, config: dict, save_config: dict):
        self.model = model
        self.config = TrainConfig(**config)
        self.save_config = save_config
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.optimizer = self.get_optimizer()
        sched_config = self.get_scheduler(self.optimizer)
        if sched_config is None:
            sched_config = {
                'scheduler': None,
                'frequency': None
            }
        self.scheduler = sched_config['scheduler']
        self.sched_freq = sched_config['frequency']

        # distributed training
        self.local_rank = -1

        # log
        self.version = self._get_version() if self.config.continue_version is None else self.config.continue_version
        self.config.save_dir = os.path.join(self.config.save_dir, f'version_{self.version}')
        self.model_dir = os.path.join(self.config.save_dir, 'checkpoint')
        self.writer = None  # initialize right before training
        self.writer_buffer = {}

        # training process recording
        self.global_step = 0
        self.valid_global_step = 0
        self.completed_validations = 0
        self.determinism_trace = []
        self.epoch = 0
        self.last_valid_metric = None
        self.topk_ckpt_map = []  # smaller index means better ckpt
        self.source_aware_session = None
        self._source_aware_loaded_attrs = None
        self._source_aware_resume_forbidden = True
        self._formal_runtime_provenance = None
        self._formal_attempt_claim = None
        self.patience = self.config.patience

        # for mixed precision training
        self.half_precision_type = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.scaler = torch.amp.GradScaler() \
            if self.config.enable_mixed_precision and \
            not getattr(self.config, 'strict_formal', False) else None

        self.frozen_parameter_prefixes = tuple(
            getattr(self.config, 'frozen_parameter_prefixes', []))
        self.frozen_state_sha256 = None
        if self.frozen_parameter_prefixes:
            self.frozen_state_sha256 = canonical_model_state_sha256(
                self.model, self.frozen_parameter_prefixes)

        if getattr(self.config, 'strict_formal', False):
            self._validate_formal_contract()

        if self.config.continue_version is not None: self._load_states()

    def _validate_formal_contract(self):
        failures = []
        source_aware = self.train_loader is not None and type(
            self.train_loader.dataset).__name__ == \
            'SourceAwareFrozenBatchWrapper'
        configured_source_smoke = getattr(
            self.config, 'source_aware_smoke_contract', None)
        configured_validation_smoke = getattr(
            self.config,
            'source_aware_validation_checkpoint_smoke_contract', None)
        source_smoke = None
        source_validation_smoke = None
        if source_aware:
            source_smoke, source_validation_smoke = \
                validate_isolated_smoke_contracts(
                    configured_source_smoke, configured_validation_smoke)
        elif configured_source_smoke is not None or \
                configured_validation_smoke is not None:
            failures.append(
                'source-aware isolated smoke contract requires a '
                'SourceAwareFrozenBatchWrapper train dataset')
        required_equal = {
            'max_epoch': None,
            'warmup': 0,
            'grad_clip': 10.0,
            'grad_interval': 1,
            'val_freq_mode': 'step',
            'enable_mixed_precision': True,
            'save_topk': -1,
        }
        required_equal['continue_version'] = None
        if source_aware and any(getattr(self.config, name, None) is not None
                for name in ('source_aware_resume_checkpoint',
                    'source_aware_resume_checkpoint_sha256',
                    'source_aware_resume_states_sha256')):
            failures.append('formal source-aware resume is forbidden; use a fresh attempt')
        for name, expected in required_equal.items():
            actual = getattr(self.config, name)
            if actual != expected:
                failures.append(f'{name}={actual!r}, expected {expected!r}')
        if self.half_precision_type is not torch.bfloat16:
            failures.append(
                f'formal mixed precision must resolve to torch.bfloat16, got '
                f'{self.half_precision_type}')
        if self.scaler is not None:
            failures.append('strict BF16 formal protocol must not use GradScaler')
        if self.scheduler is not None or self.sched_freq is not None:
            failures.append('scheduler must be absent')
        expected_version = getattr(self.config, 'expected_version', None)
        if expected_version != 0 or self.version != expected_version:
            failures.append(
                f'run version={self.version}, expected_version={expected_version}; '
                'formal output directory must be fresh')
        load_exclude_prefixes = tuple(
            self.save_config.get('load_ckpt_exclude_prefixes', []))
        configured_frozen_prefixes = tuple(
            getattr(self.config, 'frozen_parameter_prefixes', []))
        if load_exclude_prefixes != configured_frozen_prefixes:
            failures.append(
                f'load exclusions {load_exclude_prefixes} != frozen parameter '
                f'prefixes {configured_frozen_prefixes}')
        if configured_frozen_prefixes:
            expected_frozen_state_sha = getattr(
                self.config, 'expected_frozen_state_sha256', None)
            if self.frozen_state_sha256 != expected_frozen_state_sha:
                failures.append(
                    f'frozen state SHA={self.frozen_state_sha256}, expected '
                    f'{expected_frozen_state_sha}')

        optimizer_cfg = deepcopy(self.config.optimizer)
        expected_lr = getattr(self.config, 'expected_learning_rate', None)
        if isinstance(expected_lr, bool) or not isinstance(
                expected_lr, (int, float)) or expected_lr <= 0:
            failures.append(
                f'expected_learning_rate is invalid: {expected_lr!r}')
        expected_optimizer = {
            'class': 'AdamW',
            'lr': expected_lr,
            'betas': [0.9, 0.999],
            'eps': 1.0e-8,
            'weight_decay': 0.01,
        }
        if tuple(optimizer_cfg.get('betas', ())) == (0.9, 0.999):
            optimizer_cfg['betas'] = [0.9, 0.999]
        if optimizer_cfg != expected_optimizer:
            failures.append(
                f'optimizer={optimizer_cfg!r}, expected {expected_optimizer!r}')

        required_env = {
            'PYTHONHASHSEED': str(getattr(self.config, 'formal_seed', 'MISSING')),
            'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
            'NVIDIA_TF32_OVERRIDE': '0',
            'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE': '0',
            'PYTHONUNBUFFERED': '1',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'OMP_NUM_THREADS': '8',
            'MKL_NUM_THREADS': '8',
        }
        for name, expected in required_env.items():
            if os.environ.get(name) != expected:
                failures.append(
                    f'env {name}={os.environ.get(name)!r}, expected {expected!r}')
        forbidden_env = (
            'VOCAB',
            'NUMBERING_SYSTEM',
            'RANK',
            'LOCAL_RANK',
            'WORLD_SIZE',
        )
        for name in forbidden_env:
            if name in os.environ:
                failures.append(
                    f'env {name} must be unset, got {os.environ[name]!r}')

        for name, loader, expected_sweeps in (
                ('train', self.train_loader,
                 getattr(self.config, 'expected_train_sweeps', None)),
                ('valid', self.valid_loader, 1)):
            if loader is None:
                failures.append(f'{name} loader is absent')
                continue
            if loader.batch_size != 1:
                failures.append(f'{name} loader batch_size={loader.batch_size}, expected 1')
            if loader.num_workers != 0:
                failures.append(f'{name} loader num_workers={loader.num_workers}, expected 0')
            if not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
                failures.append(
                    f'{name} sampler={type(loader.sampler).__name__}, expected '
                    'SequentialSampler')
            if getattr(loader, 'drop_last', False):
                failures.append(f'{name} loader drop_last must be false')
            dataset = loader.dataset
            if name == 'train' and type(dataset).__name__ == \
                    'SourceAwareFrozenBatchWrapper':
                expected_ledger_sha = getattr(
                    self.config, 'expected_train_ledger_sha256', None)
                if dataset.ledger_sha256 != expected_ledger_sha:
                    failures.append(
                        f'train ledger SHA={dataset.ledger_sha256}, expected '
                        f'{expected_ledger_sha}')
                if expected_sweeps != 20 or dataset.n_sweeps != 20:
                    failures.append(
                        f'source-aware train sweeps={dataset.n_sweeps}, '
                        f'expected_train_sweeps={expected_sweeps}; both must be 20')
                if len(loader) != dataset.total_batch_count:
                    failures.append(
                        f'train loader length={len(loader)} != full source-aware '
                        f'ledger length={dataset.total_batch_count}')
                continue
            if type(dataset).__name__ != 'FrozenBatchWrapper':
                failures.append(
                    f'{name} dataset={type(dataset).__name__}, expected '
                    'FrozenBatchWrapper')
                continue
            if expected_sweeps is None or dataset.n_sweeps != int(expected_sweeps):
                failures.append(
                    f'{name} sweeps={dataset.n_sweeps}, expected '
                    f'{expected_sweeps}')
            expected_manifest_sha = getattr(
                self.config, f'expected_{name}_manifest_sha256', None)
            if dataset.manifest_sha256 != expected_manifest_sha:
                failures.append(
                    f'{name} manifest SHA={dataset.manifest_sha256}, expected '
                    f'{expected_manifest_sha}')
            expected_pairing_sha = getattr(
                self.config, f'expected_{name}_pairing_sha256', None)
            if dataset.pairing_sha256 != expected_pairing_sha:
                failures.append(
                    f'{name} pairing SHA={dataset.pairing_sha256}, expected '
                    f'{expected_pairing_sha}')
            if len(loader) != len(dataset):
                failures.append(
                    f'{name} loader length={len(loader)} != dataset '
                    f'length={len(dataset)}')

        if self.train_loader is not None and \
                type(self.train_loader.dataset).__name__ == 'FrozenBatchWrapper':
            train_dataset = self.train_loader.dataset
            if self.config.max_step != len(train_dataset):
                failures.append(
                    f'max_step={self.config.max_step} != frozen schedule '
                    f'length={len(train_dataset)}')
            if self.config.val_freq != train_dataset.batches_per_sweep:
                failures.append(
                    f'val_freq={self.config.val_freq} != batches/sweep '
                    f'{train_dataset.batches_per_sweep}')
            expected_validations = getattr(
                self.config, 'expected_validation_checkpoints', None)
            if expected_validations != train_dataset.n_sweeps:
                failures.append(
                    f'expected_validation_checkpoints={expected_validations} != '
                    f'n_sweeps={train_dataset.n_sweeps}')
        if source_aware:
            train_dataset = self.train_loader.dataset
            formal_run_id = getattr(self.config, 'formal_run_id', None)
            formal_attempt_id = getattr(self.config, 'formal_attempt_id', None)
            if formal_run_id != train_dataset.ledger.get('run_id'):
                failures.append(
                    'formal_run_id must equal the source-aware ledger run_id')
            safe_attempt_chars = set(
                'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-')
            if not isinstance(formal_attempt_id, str) or not formal_attempt_id \
                    or set(formal_attempt_id) - safe_attempt_chars:
                failures.append(
                    'formal_attempt_id must be a safe non-empty identifier')
            runtime_audit = self.save_config.get('_runtime_audit')
            if not isinstance(runtime_audit, dict):
                runtime_audit = {}
                failures.append('train.py runtime audit is absent')
            launch_binding_sha = runtime_audit.get(
                'expected_formal_launch_binding_sha256')
            if not isinstance(launch_binding_sha, str) or re.fullmatch(
                    r'[0-9a-f]{64}', launch_binding_sha) is None:
                failures.append(
                    'expected_formal_launch_binding_sha256 must be the '
                    'orchestrator-approved lowercase SHA256 literal')
            launch_binding_path = runtime_audit.get(
                'formal_launch_binding_path')
            launch_receipt = None
            if not isinstance(launch_binding_path, str) or not os.path.isabs(
                    launch_binding_path):
                failures.append(
                    'formal_launch_binding_path must be an absolute path')
            elif isinstance(launch_binding_sha, str) and re.fullmatch(
                    r'[0-9a-f]{64}', launch_binding_sha) is not None:
                try:
                    launch_receipt = verify_formal_launch_binding(
                        launch_binding_path,
                        expected_file_sha256=launch_binding_sha,
                        verify_files=True)
                except Exception as error:
                    failures.append(
                        f'formal launch binding verification failed: {error}')
            if launch_receipt is not None:
                if launch_receipt.get('run_id') != formal_run_id or \
                        launch_receipt.get('attempt_id') != formal_attempt_id or \
                        launch_receipt.get('stage') != train_dataset.ledger.get('stage'):
                    failures.append(
                        'formal launch receipt run/stage/attempt differs')
                if launch_receipt.get('train_ledger', {}).get(
                        'canonical_sha256') != train_dataset.ledger_sha256:
                    failures.append(
                        'formal launch receipt train ledger SHA differs')
                try:
                    launch_lr = Decimal(
                        launch_receipt['optimization']['learning_rate_decimal'])
                    configured_lr = Decimal(str(self.config.expected_learning_rate))
                except (KeyError, InvalidOperation, TypeError, ValueError):
                    failures.append('formal launch/configured LR is invalid')
                else:
                    if launch_lr != configured_lr:
                        failures.append(
                            'formal launch LR differs from configured optimizer LR')
                try:
                    runtime_code = discover_runtime_code_records(
                        train_entrypoint_record=runtime_audit.get(
                            'train_entrypoint_code', {}),
                        trainer_base_path=__file__,
                        trainer_class=type(self),
                        model_class=type(self.model),
                        validation_dataset=self.valid_loader.dataset,
                        train_wrapper=train_dataset)
                    sealed_root = launch_receipt['runtime'][
                        'sealed_tree']['sealed_root']
                    sealed_flags = os.statvfs(sealed_root).f_flag
                    runtime_mount_read_only = bool(
                        sealed_flags & getattr(os, 'ST_RDONLY', 1))
                    self._formal_runtime_provenance = \
                        validate_formal_runtime_provenance(
                            launch_receipt,
                            formal_launch_binding_sha256=launch_binding_sha,
                            runtime_audit=runtime_audit,
                            train_wrapper=train_dataset,
                            validation_dataset=self.valid_loader.dataset,
                            formal_seed=getattr(
                                self.config, 'formal_seed', None),
                            actual_model_class=type(self.model).__name__,
                            actual_trainer_class=type(self).__name__,
                            actual_save_dir=self.config.save_dir,
                            actual_runtime_code=runtime_code,
                            actual_runtime_mount_read_only=(
                                runtime_mount_read_only),
                            actual_process_argv=sys.argv[1:])
                except Exception as error:
                    failures.append(
                        f'formal runtime provenance verification failed: '
                        f'{error}')
            expected_steps = train_dataset.total_batch_count
            isolated_smoke = source_smoke or source_validation_smoke
            if isolated_smoke is not None:
                expected_steps = isolated_smoke['max_successful_updates']
            if self.config.max_step != expected_steps:
                failures.append(
                    f'max_step={self.config.max_step} != source-aware expected '
                    f'successful updates={expected_steps}')
            point_stops = train_dataset.point_labels_at_stop
            if source_smoke is not None:
                expected_validations = 0
            elif source_validation_smoke is not None:
                expected_validations = expected_boundary_validations(
                    train_dataset, expected_steps)
            else:
                expected_validations = sum(
                    len(labels) for labels in point_stops.values())
            if getattr(self.config, 'expected_validation_checkpoints', None) \
                    != expected_validations:
                failures.append(
                    f'expected_validation_checkpoints must be '
                    f'{expected_validations} for this ledger/update cap')
        if not torch.are_deterministic_algorithms_enabled():
            failures.append('torch deterministic algorithms are not enabled')
        if torch.backends.cudnn.benchmark:
            failures.append('cudnn benchmark must be false')
        if torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32:
            failures.append('TF32 must be disabled')
        if failures:
            raise ValueError('Strict formal contract failed:\n- ' + '\n- '.join(failures))

        if source_aware:
            if self._formal_runtime_provenance is None:
                raise ValueError(
                    'Strict formal source-aware runtime provenance is absent')
            # Atomic mkdir + claim is the one-time A/attempt consumption point.
            # It occurs here, before model.to(), DataLoader iteration, or forward.
            self._formal_attempt_claim = claim_formal_attempt_output(
                self._formal_runtime_provenance)

        self._assert_model_finite('initialization')

    def _capture_rng_state(self):
        return {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch_cpu': torch.random.get_rng_state(),
            'torch_cuda_all': torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else [],
        }

    def _restore_rng_state(self, state):
        random.setstate(state['python'])
        np.random.set_state(state['numpy'])
        torch.random.set_rng_state(state['torch_cpu'])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['torch_cuda_all'])

    def _rng_states_equal(self, left, right):
        numpy_left, numpy_right = left['numpy'], right['numpy']
        numpy_equal = (
            numpy_left[0] == numpy_right[0]
            and np.array_equal(numpy_left[1], numpy_right[1])
            and numpy_left[2:] == numpy_right[2:]
        )
        return (
            left['python'] == right['python']
            and numpy_equal
            and torch.equal(left['torch_cpu'], right['torch_cpu'])
            and len(left['torch_cuda_all']) == len(right['torch_cuda_all'])
            and all(torch.equal(a, b) for a, b in zip(
                left['torch_cuda_all'], right['torch_cuda_all']))
        )

    def _seed_validation_rng(self):
        seed = int(getattr(self.config, 'validation_seed', 20260805))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _assert_model_finite(self, context):
        model = self.model.module if hasattr(self.model, 'module') else self.model
        bad = []
        for name, value in model.state_dict().items():
            if value.is_floating_point() or value.is_complex():
                if not torch.isfinite(value).all().item():
                    bad.append(name)
                    if len(bad) >= 10:
                        break
        if bad:
            raise FloatingPointError(
                f'Non-finite model state during {context}: {bad}')

    def _assert_frozen_state_unchanged(self, context):
        if not self.frozen_parameter_prefixes:
            return
        model = self.model.module if hasattr(self.model, 'module') else self.model
        actual = canonical_model_state_sha256(
            model, self.frozen_parameter_prefixes)
        if actual != self.frozen_state_sha256:
            raise RuntimeError(
                f'Frozen state changed during {context}: {actual} != '
                f'{self.frozen_state_sha256}')

    @classmethod
    def to_device(cls, data, device):
        if isinstance(data, dict):
            for key in data:
                data[key] = cls.to_device(data[key], device)
        elif isinstance(data, list) or isinstance(data, tuple):
            res = [cls.to_device(item, device) for item in data]
            data = type(data)(res)
        elif hasattr(data, 'to'):
            data = data.to(device)
        return data
    
    def _load_states(self):
        '''
            Continue training on the given version number.
            If saved states are not detected, train from ground up.
        '''
        # find the last checkpoint
        source_aware = self.train_loader is not None and type(
            self.train_loader.dataset).__name__ == \
            'SourceAwareFrozenBatchWrapper'
        if source_aware:
            configured_resume = any(getattr(self.config, name, None) is not None
                for name in ('source_aware_resume_checkpoint',
                    'source_aware_resume_checkpoint_sha256',
                    'source_aware_resume_states_sha256'))
            stale_ckpt = os.path.isdir(self.model_dir) and any(
                re.search(r'epoch\d+_step\d+.ckpt$', name)
                for name in os.listdir(self.model_dir))
            if configured_resume or stale_ckpt:
                raise ValueError('Formal source-aware attempt must be fresh; resume is disabled')
            return
        source_resume = getattr(
            self.config, 'source_aware_resume_checkpoint', None)
        if source_resume is not None:
            forbidden_fields = (
                'source_aware_resume_checkpoint',
                'source_aware_resume_checkpoint_sha256',
                'source_aware_resume_states_sha256')
            configured = [name for name in forbidden_fields
                if getattr(self.config, name, None) is not None]
            raise ValueError(
                'Formal source-aware checkpoint resume is disabled; '
                f'configured forbidden fields={configured}. Preserve the '
                'interrupted attempt and start a new attempt_id/save_dir '
                'from the execution-bound base checkpoint. Existing audit '
                'JSONL and checkpoints must never be deleted, truncated, '
                'or edited to simulate continuation.')
        else:
            found, max_epoch, max_step, result_file = False, -1, -1, None
            if os.path.exists(self.model_dir):
                for f in os.listdir(self.model_dir):
                    match = re.search(r'epoch(\d+)_step(\d+).ckpt$', f)
                    if match:
                        key = (int(match.group(1)), int(match.group(2)))
                        if key > (max_epoch, max_step):
                            found = True
                            max_epoch, max_step, result_file = *key, f
            if not found:
                print_log(f'States not found at {self.model_dir}. Train from ground up.', level='WARN')
                return
            result_file = os.path.join(self.model_dir, result_file)
        print_log(f'Loading states from {result_file}')
        # load checkpoint
        model = torch.load(result_file, weights_only=False, map_location='cpu')
        self.model.load_state_dict(model.state_dict())
        # attributes
        states = torch.load(result_file + '.states', weights_only=False, map_location='cpu')
        attrs = states['attrs']
        self.global_step = attrs['global_step']
        self.valid_global_step = attrs['valid_global_step']
        self.epoch = attrs['epoch'] if source_resume is not None \
            else attrs['epoch'] + 1
        self.last_valid_metric = attrs['last_valid_metric']
        self.topk_ckpt_map = attrs['topk_ckpt_map']
        self.patience = attrs['patience']
        self.completed_validations = attrs.get('completed_validations', 0)
        self.determinism_trace = attrs.get('determinism_trace', [])
        # optimizer
        optimizer_states = states['optimizer_state']
        self.optimizer.load_state_dict(optimizer_states)
        # scheduler
        scheduler_states = states['scheduler_state']
        if (scheduler_states is not None) and (self.scheduler is not None):
            self.scheduler.load_state_dict(scheduler_states)
        if source_resume is not None:
            actual_model_sha = canonical_model_state_sha256(self.model)
            if actual_model_sha != attrs.get('model_state_sha256'):
                raise ValueError('Resume model state hash differs from checkpoint attrs')
            if 'rng_state' not in states:
                raise ValueError('Source-aware resume checkpoint has no RNG state')
            self._source_aware_loaded_attrs = attrs
            self._source_aware_resume_rng = states['rng_state']
    
    def _save_states(self, rng_state=None):

        # model weights
        if self.source_aware_session is not None:
            checkpoint_labels = \
                self.source_aware_session.validation_labels_now()
            if len(checkpoint_labels) != 1:
                raise RuntimeError(
                    'Source-aware checkpoint requires exactly one curve label')
            checkpoint_label = checkpoint_labels[0]
            save_path = os.path.join(
                self.model_dir,
                f'{checkpoint_label}__epoch{self.epoch}_step{self.global_step}.ckpt')
        else:
            save_path = os.path.join(
                self.model_dir,
                f'epoch{self.epoch}_step{self.global_step}.ckpt')
        module_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        self._assert_model_finite(f'checkpoint step {self.global_step}')
        self._assert_frozen_state_unchanged(f'checkpoint step {self.global_step}')
        model_state_sha256 = canonical_model_state_sha256(module_to_save)

        # trainer attributes and states for optimizer and scheduler
        attrs = {
            'global_step': self.global_step,
            'valid_global_step': self.valid_global_step,
            'epoch': self.epoch,
            'last_valid_metric': self.last_valid_metric,
            'topk_ckpt_map': self.topk_ckpt_map,
            'patience': self.patience,
            'model_state_sha256': model_state_sha256,
            'frozen_state_sha256': self.frozen_state_sha256,
            'enable_mixed_precision': bool(
                self.config.enable_mixed_precision),
            'half_precision_type': str(
                self.half_precision_type).removeprefix('torch.'),
            'cuda_bf16_supported': bool(
                torch.cuda.is_bf16_supported()),
            'cuda_device_name': torch.cuda.get_device_name(),
            'strict_grad_scaler_used': False,
            'completed_validations': self.completed_validations,
            'determinism_trace': self.determinism_trace,
        }
        if self.source_aware_session is not None:
            attrs.update(self.source_aware_session.checkpoint_attrs())
        optimizer_state = self.optimizer.state_dict()
        if self.source_aware_session is not None:
            attrs.update(validate_optimizer_state_learning_rates(
                optimizer_state,
                getattr(self.config, 'expected_learning_rate', None)))
            checkpoint_provenance = \
                self.source_aware_session.checkpoint_provenance(
                    model_state_sha256)
            attrs['formal_checkpoint_provenance'] = checkpoint_provenance
        else:
            torch.save({'state_dict': module_to_save.state_dict()}, save_path)
            states_save_path = save_path + '.states'
            torch.save({
                'attrs': attrs,
                'optimizer_state': optimizer_state,
                'scheduler_state': None if self.scheduler is None else
                    self.scheduler.state_dict(),
                'rng_state': self._capture_rng_state()
                    if rng_state is None else rng_state,
            }, states_save_path)
            return save_path, states_save_path
        states_payload = {
            'attrs': attrs,
            'optimizer_state': optimizer_state,
            'scheduler_state': None if self.scheduler is None else self.scheduler.state_dict(),
            'rng_state': self._capture_rng_state()
                if rng_state is None else rng_state,
            'formal_checkpoint_provenance': checkpoint_provenance,
        }
        model_payload = {
            'state_dict': module_to_save.state_dict(),
            'formal_checkpoint_provenance': checkpoint_provenance,
        }
        def write_model(temp_path, provenance):
            if provenance != checkpoint_provenance:
                raise ValueError('Model checkpoint provenance changed')
            torch.save(model_payload, temp_path)
            return {
                'payload_kind': 'state_dict_with_formal_provenance',
                'checkpoint_provenance_sha256':
                    checkpoint_provenance['canonical_sha256'],
            }
        def write_states(temp_path, provenance, model_file_sha256):
            if provenance != checkpoint_provenance:
                raise ValueError('States checkpoint provenance changed')
            bound_states_payload = dict(states_payload)
            bound_states_payload['bound_model_file_sha256'] = \
                model_file_sha256
            torch.save(bound_states_payload, temp_path)
            return {
                'payload_kind': 'optimizer_states_with_formal_provenance',
                'checkpoint_provenance_sha256':
                    checkpoint_provenance['canonical_sha256'],
                'bound_model_file_sha256': model_file_sha256,
            }
        return durable_checkpoint_pair(
            save_path,
            write_model,
            write_states,
            checkpoint_provenance=checkpoint_provenance)

    def _is_main_proc(self):
        if 'RANK' in os.environ:
            return int(os.environ['RANK']) == 0
        return self.local_rank == 0 or self.local_rank == -1

    def _get_version(self):
        version, pattern = -1, r'version_(\d+)'
        if os.path.exists(self.config.save_dir):
            for fname in os.listdir(self.config.save_dir):
                ver = re.findall(pattern, fname)
                if len(ver):
                    version = max(int(ver[0]), version)
        return version + 1

    def is_oom_return(self, value):
        return isinstance(value, OOMReturn)

    def _train_epoch_begin(self, device):
        return

    def _train_epoch(self, device):
        if getattr(self.config, 'strict_formal', False):
            return self._train_epoch_strict(device)
        if self.train_loader.sampler is not None and self.local_rank != -1:  # distributed
            self.train_loader.sampler.set_epoch(self.epoch)
        self._train_epoch_begin(device)
        t_iter = tqdm(self.train_loader, ascii=True) if self._is_main_proc() else self.train_loader
        for batch in t_iter:
            batch = self.to_device(batch, device)
            if self.config.enable_mixed_precision:
                with torch.autocast(device_type='cuda', dtype=self.half_precision_type):
                    loss = self.train_step(batch, self.global_step)
            else:
                loss = self.train_step(batch, self.global_step)

            skip_step = torch.tensor([0], dtype=torch.int, device=device) # abnormal behavior detection
            
            if self.is_oom_return(loss):
                print_log(f'Out of memory, local rank {self.local_rank}', level='WARN')
                # loss = loss.fake_loss
                skip_step.fill_(1)
            elif torch.isnan(loss):
                print_log(f'Loss is nan, local_rank {self.local_rank}', level='WARN')
                skip_step.fill_(1)
                # loss = torch.nan_to_num(loss, nan=0.0)
                # loss = sum([p.norm() for p in self.model.parameters() if p.dtype == torch.float]) * 0.0
            elif torch.isinf(loss):
                print_log(f'Loss is inf, local_rank {self.local_rank}', level='WARN')
                skip_step.fill_(1)
                # loss = torch.nan_to_num(loss, posinf=0.0, neginf=0.0)
            if self.config.grad_interval > 1:
                loss = loss / self.config.grad_interval

            if self.global_step % self.config.grad_interval == 0:
                self.optimizer.zero_grad()
            
            if dist.is_initialized(): dist.all_reduce(skip_step, op=dist.ReduceOp.MAX) # collect flag

            if not torch.any(skip_step):
            # if skip_step.item() == 0:
                if self.config.enable_mixed_precision:
                    backward_ok = safe_backward(self.scaler.scale(loss), self.model)
                else:
                    backward_ok = safe_backward(loss, self.model)
                if not backward_ok:
                    print_log(f'Backward out of memory, skip', level='WARN')
                    loss = loss.detach() # manually delete the computing graph
                    skip_step.fill_(1)              
            
                if dist.is_initialized(): dist.all_reduce(skip_step, op=dist.ReduceOp.MAX) # collect flag
            else:
                if isinstance(loss, torch.Tensor): loss = loss.detach()   # forward loss has some problems, manually delete the computing graph

            if not torch.any(skip_step):
            # if skip_step.item() == 0:
                if (self.global_step + 1) % self.config.grad_interval == 0:
                    if self.config.grad_clip is not None:
                        if self.config.enable_mixed_precision: self.scaler.unscale_(self.optimizer)
                        ori_grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                    else:
                        ori_grad_norm = 0
                        for p in self.model.parameters():
                            if p.grad is not None and p.requires_grad:
                                ori_grad_norm += p.grad.detach().data.norm(2) ** 2
                        ori_grad_norm = ori_grad_norm ** 0.5
                    # recording gradients
                    self.log('Grad Norm', ori_grad_norm.cpu(), self.global_step)
                    if self.config.enable_mixed_precision:
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else: self.optimizer.step()
            else:
                self.optimizer.zero_grad()
                torch.cuda.empty_cache()  # delete gradient memory

            if hasattr(t_iter, 'set_postfix'):
                if self.is_oom_return(loss): t_iter.set_postfix(loss=0, version=self.version)
                else: t_iter.set_postfix(loss=loss.item(), version=self.version)
            self.global_step += 1
            # validate if frequency is defined by step
            if (self.config.val_freq_mode == 'step') and (self.global_step % self.config.val_freq == 0):
                print_log(f'validating ...') if self._is_main_proc() else 1
                self._valid_epoch(device)

            if self.sched_freq == 'step':
                if self.global_step % self.config.grad_interval == 0:
                    self.scheduler.step()
            
            # stop criterion might be steps
            if self._check_train_finished(): break

        if self.sched_freq == 'epoch':
            self.scheduler.step()
        self._train_epoch_end(device)

    def _train_epoch_strict(self, device):
        self._train_epoch_begin(device)
        t_iter = tqdm(self.train_loader, ascii=True) \
            if self._is_main_proc() else self.train_loader
        for batch in t_iter:
            if self._check_train_finished():
                raise RuntimeError(
                    'Frozen loader produced batches after max_step boundary')
            schedule_index = self.global_step
            source_audit = None
            if self.source_aware_session is not None:
                batch, source_audit = self.source_aware_session.prepare(
                    batch, self.global_step)
                scheduled_batch_id = source_audit['batch_id']
                scheduled_group_id = source_audit['checkpoint_segment_end']
                scheduled_pair_ids = [
                    entry['occurrence_id'] for entry in source_audit['entries']]
            else:
                scheduled_batch_id = self.train_loader.dataset.batch_ids[
                    schedule_index]
                scheduled_group_id = self.train_loader.dataset.batch_group_ids[
                    schedule_index]
                scheduled_pair_ids = self.train_loader.dataset.pair_ids[
                    schedule_index]
            batch = self.to_device(batch, device)
            self.optimizer.zero_grad(set_to_none=True)
            # A100 BF16 autocast is part of the frozen formal protocol. Keep
            # backward, clipping, AdamW, parameters, and optimizer state FP32.
            with torch.autocast(
                    device_type='cuda', dtype=torch.bfloat16,
                    enabled=self.config.enable_mixed_precision):
                loss = self.train_step(batch, self.global_step)
            if self.is_oom_return(loss):
                raise RuntimeError(
                    f'Forward OOM at successful-step index {self.global_step}')
            if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
                raise TypeError(
                    f'Train loss must be one tensor scalar, got {type(loss)} '
                    f'with shape {getattr(loss, "shape", None)}')
            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f'Non-finite train loss at successful-step index '
                    f'{self.global_step}: {loss.detach().cpu().item()}')

            loss.backward()
            trainable = [
                parameter for parameter in self.model.parameters()
                if parameter.requires_grad]
            if not any(parameter.grad is not None for parameter in trainable):
                raise RuntimeError(
                    f'No trainable gradients at step {self.global_step}')
            ori_grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, self.config.grad_clip, error_if_nonfinite=True)
            if not torch.isfinite(ori_grad_norm).item():
                raise FloatingPointError(
                    f'Non-finite gradient norm at step {self.global_step}')
            self.log('Grad Norm', ori_grad_norm.detach().cpu(), self.global_step)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            loss_value = loss.detach().cpu().item()
            if getattr(self.config, 'audit_state_hash_every_step', False):
                model = self.model.module \
                    if hasattr(self.model, 'module') else self.model
                self.determinism_trace.append(
                    {
                        'step': self.global_step + 1,
                        'batch_id': scheduled_batch_id,
                        'batch_group_id': scheduled_group_id,
                        'pair_ids': list(scheduled_pair_ids),
                        'loss_hex': float(loss_value).hex(),
                        'grad_norm_hex': float(
                            ori_grad_norm.detach().cpu().item()).hex(),
                        'model_state_sha256':
                            canonical_model_state_sha256(model),
                    }
                )
            if hasattr(t_iter, 'set_postfix'):
                t_iter.set_postfix(loss=loss_value, version=self.version)
            self.global_step += 1
            if self.source_aware_session is not None:
                # Commit only after optimizer.step completed successfully.
                self.source_aware_session.commit(source_audit, self.global_step)

            if self.source_aware_session is not None:
                for point_label in self.source_aware_session.validation_labels_now():
                    if self._is_main_proc():
                        print_log(f'validating at source-aware {point_label} ...')
                    self._valid_epoch_strict(device)
            elif self.global_step % self.config.val_freq == 0:
                    if self._is_main_proc():
                        print_log('validating ...')
                    self._valid_epoch_strict(device)
            if self._check_train_finished():
                break

        if self.global_step != self.config.max_step:
            raise RuntimeError(
                f'Frozen schedule ended at step {self.global_step}, expected '
                f'{self.config.max_step}')
        self._train_epoch_end(device)
    
    def _train_epoch_end(self, device):
        return

    def _aggregate_val_metric(self, metric_arr):
        return np.mean(metric_arr)

    def _valid_epoch_begin(self, device):
        return

    def _valid_epoch(self, device):
        if getattr(self.config, 'strict_formal', False):
            return self._valid_epoch_strict(device)
        metric_arr = []
        self.model.eval()
        self._valid_epoch_begin(device)
        with torch.no_grad():
            t_iter = tqdm(self.valid_loader, ascii=True) if self._is_main_proc() else self.valid_loader
            for batch in t_iter:
                batch = self.to_device(batch, device)
                # metric = self.valid_step(batch, self.valid_global_step)

                if self.config.enable_mixed_precision:
                    with torch.autocast(device_type='cuda', dtype=self.half_precision_type):
                        metric = self.valid_step(batch, self.valid_global_step)
                else:
                    metric = self.valid_step(batch, self.valid_global_step)
                m = metric.cpu().item()
                # 与训练循环一致:nan/inf 跳过,不参与聚合。
                # 训练侧在 abs_trainer 里已有 skip_step 处理,验证侧原本没有,
                # 一个坏 batch 会把整个 epoch 的 validation 变成 nan。
                if m == m and abs(m) != float('inf'):
                    metric_arr.append(m)
                else:
                    self._valid_skipped = getattr(self, '_valid_skipped', 0) + 1
                self.valid_global_step += 1
        
        # judge
        n_skip = getattr(self, '_valid_skipped', 0)
        self._valid_skipped = 0
        if len(metric_arr) == 0:
            # 全部跳过。返回 inf 而不是 nan —— inf 会被 _metric_better 正确判为
            # "更差",而 nan 参与任何比较都返回 False,会让 patience 和 topk 的
            # 语义整个失效。
            valid_metric = float('inf')
            print_log('Validation: 所有 batch 都是 nan/inf,本轮无有效指标',
                      level='WARN')
        else:
            valid_metric = self._aggregate_val_metric(metric_arr)
            if n_skip and self._is_main_proc():
                print_log(f'Validation: 跳过 {n_skip} 个 nan/inf batch,'
                          f'有效 {len(metric_arr)} 个', level='WARN')
        if self._is_main_proc():
            save_path, _ = self._save_states()
            self._maintain_topk_checkpoint(valid_metric, save_path)
            print_log(f'Validation: {valid_metric}, save path: {save_path}')
        if self._metric_better(valid_metric):
            self.patience = self.config.patience
        else:
            self.patience -= 1
        if self.sched_freq == 'val_epoch':
            self.scheduler.step(valid_metric)
        self.last_valid_metric = valid_metric
        # write valid_metric
        for name in self.writer_buffer:
            # 分项指标(X / H / total)同样可能含 nan,用 nanmean 而不是 mean,
            # 否则打印和 tensorboard 里全是 nan,看不出哪一项出的问题。
            value = np.nanmean(self.writer_buffer[name]) \
                if len(self.writer_buffer[name]) else float('nan')
            if self._is_main_proc():
                print_log(f'{name}: {value}')
            # writer is None => using wandb => using global step (avoid overwritting)
            self.log(name, value, self.global_step if self.writer is None else self.epoch)
        self.writer_buffer = {}
        self._valid_epoch_end(device)
        self.model.train()

    def _valid_epoch_strict(self, device):
        training_rng_state = self._capture_rng_state()
        training_modes = [
            (module, module.training) for module in self.model.modules()]
        metric_and_weight = []
        self.model.eval()
        try:
            self._seed_validation_rng()
            with torch.no_grad():
                t_iter = tqdm(self.valid_loader, ascii=True) \
                    if self._is_main_proc() else self.valid_loader
                for batch in t_iter:
                    batch = self.to_device(batch, device)
                    with torch.autocast(
                            device_type='cuda', dtype=torch.bfloat16,
                            enabled=self.config.enable_mixed_precision):
                        metric = self.valid_step(
                            batch, self.valid_global_step)
                    if self.is_oom_return(metric):
                        raise RuntimeError(
                            f'Validation OOM at validation batch '
                            f'{self.valid_global_step}')
                    if not isinstance(metric, torch.Tensor) or metric.numel() != 1:
                        raise TypeError(
                            f'Validation metric must be one tensor scalar, got '
                            f'{type(metric)} with shape '
                            f'{getattr(metric, "shape", None)}')
                    if not torch.isfinite(metric).item():
                        raise FloatingPointError(
                            f'Non-finite validation metric at batch '
                            f'{self.valid_global_step}: '
                            f'{metric.detach().cpu().item()}')
                    batch_weight = len(batch['lengths']) \
                        if isinstance(batch, dict) and 'lengths' in batch else 1
                    metric_and_weight.append((
                        metric.detach().cpu().item(), int(batch_weight)))
                    self.valid_global_step += 1

            if not metric_and_weight:
                raise RuntimeError('Strict validation loader produced no batches')
            total_weight = sum(weight for _, weight in metric_and_weight)
            valid_metric = sum(
                value * weight for value, weight in metric_and_weight
            ) / total_weight
            if not np.isfinite(valid_metric):
                raise FloatingPointError(
                    f'Aggregated validation metric is non-finite: {valid_metric}')

            self._assert_model_finite(
                f'validation at step {self.global_step}')
            self._assert_frozen_state_unchanged(
                f'validation at step {self.global_step}')
            validation_logs = {}
            for name in self.writer_buffer:
                values = np.asarray(self.writer_buffer[name], dtype=float)
                if values.size == 0 or not np.isfinite(values).all():
                    raise FloatingPointError(
                        f'Validation log {name!r} is empty or non-finite')
                validation_logs[name] = float(values.mean())
            for name, value in validation_logs.items():
                if self._is_main_proc():
                    print_log(f'{name}: {value}')
                self.log(name, value, self.global_step)
            self.writer_buffer = {}
            self.last_valid_metric = valid_metric
            if self._is_main_proc():
                # The .states file must contain the validation just completed.
                # No checkpoint is attempted until every metric/log above passed.
                save_path, _ = commit_completed_validation(
                    self,
                    lambda: self._save_states(rng_state=training_rng_state))
                self._maintain_topk_checkpoint(valid_metric, save_path)
                print_log(
                    f'Validation: {valid_metric}, save path: {save_path}')
            else:
                self.completed_validations += 1
        finally:
            self.writer_buffer = {}
            self._restore_rng_state(training_rng_state)
            for module, was_training in training_modes:
                module.training = was_training
        restored_rng_state = self._capture_rng_state()
        if not self._rng_states_equal(training_rng_state, restored_rng_state):
            raise RuntimeError('Validation failed to restore the complete RNG state')
    
    def _valid_epoch_end(self, device):
        return

    def _metric_better(self, new):
        old = self.last_valid_metric
        if old is None:
            return True
        if self.config.metric_min_better:
            return new < old
        else:
            return old < new

    def _maintain_topk_checkpoint(self, valid_metric, ckpt_path):
        topk = self.config.save_topk
        if getattr(self.config, 'strict_formal', False) and topk != -1:
            raise RuntimeError(
                'Strict formal checkpoint states are immutable; save_topk must be -1')
        if self.config.metric_min_better:
            better = lambda a, b: a < b
        else:
            better = lambda a, b: a > b
        insert_pos = len(self.topk_ckpt_map)
        for i, (metric, _) in enumerate(self.topk_ckpt_map):
            if better(valid_metric, metric):
                insert_pos = i
                break
        self.topk_ckpt_map.insert(insert_pos, (valid_metric, ckpt_path))

        # maintain topk
        if topk >= 0:
            worst_pos = -1
            while len(self.topk_ckpt_map) > topk + 1:
                last_ckpt_path = self.topk_ckpt_map[worst_pos][1]
                match = re.search(r'epoch(\d+)_step(\d+).ckpt$', last_ckpt_path)
                if match.group(1) == str(self.epoch) and match.group(2) == str(self.global_step):
                    # do not delete the current ckpt
                    worst_pos -= 1
                    if -worst_pos > len(self.topk_ckpt_map):
                        break
                    continue
                if os.path.exists(last_ckpt_path):
                    os.remove(last_ckpt_path)
                if os.path.exists(last_ckpt_path + '.states'):
                    os.remove(last_ckpt_path + '.states')
                self.topk_ckpt_map.pop(worst_pos)
            # update saved topk information
            if os.path.exists(ckpt_path):
                states = torch.load(ckpt_path + '.states', weights_only=False)
                states['attrs']['topk_ckpt_map'] = self.topk_ckpt_map
                torch.save(states, ckpt_path + '.states')

        # save map
        topk_map_path = os.path.join(self.model_dir, 'topk_map.txt')
        with open(topk_map_path, 'w') as fout:
            for metric, path in self.topk_ckpt_map:
                fout.write(f'{metric}: {path}\n')

    def _modify_writer(self):
        return

    def _check_train_finished(self):
        finish_flag = False
        if self.config.max_epoch is not None:
            finish_flag = finish_flag or (self.epoch >= self.config.max_epoch)
        if self.config.max_step is not None:
            finish_flag = finish_flag or (self.global_step >= self.config.max_step)
        return finish_flag

    def train(self, device_ids, local_rank):
        if getattr(self.config, 'strict_formal', False):
            if len(device_ids) != 1 or device_ids[0] < 0 or \
                    local_rank != -1 or not torch.cuda.is_available():
                raise ValueError(
                    'Strict formal runs require one process on exactly one '
                    'available CUDA GPU')
        # set local rank
        self.local_rank = local_rank
        # init writer
        if self._is_main_proc():
            if self.config.logger == 'tensorboard':
                print_log(f'Using tensorboard to record the training procedure')
                self.writer = SummaryWriter(self.config.save_dir) # using tensorboard
            elif self.config.logger == 'wandb':
                print_log(f'Using wandb to record the training procedure')
                assert hasattr(self.config, 'proj_name'), 'proj_name must be specified in trainer.config for using wandb'
                wandb.init(
                    entity=getattr(self.config, 'team', None),
                    project=self.config.proj_name,
                    group=self.config.save_dir.rstrip(os.path.sep).split(os.path.sep)[-2],
                    name=self.config.save_dir.rstrip(os.path.sep).split(os.path.sep)[-1],
                    config=self.save_config,
                )
                atexit.register(wandb.finish) # for wandb safe exit
                self.writer = None  # using wandb.log 
            self._modify_writer()
            if type(self.train_loader.dataset).__name__ == \
                    'SourceAwareFrozenBatchWrapper':
                if self._source_aware_loaded_attrs is not None:
                    raise ValueError(
                        'Formal source-aware resume state is forbidden')
                self.source_aware_session = SourceAwareTrainerSession(
                    self.train_loader.dataset,
                    os.path.join(
                        self.config.save_dir, 'successful_updates.jsonl'),
                    attempt_id=self.config.formal_attempt_id,
                    formal_launch_binding_sha256=(
                        self._formal_runtime_provenance[
                            'formal_launch_binding_sha256']),
                    runtime_provenance=self._formal_runtime_provenance,
                    tensorboard_writer=self.writer,
                    resume_checkpoint_attrs=None,
                    smoke_contract=getattr(
                        self.config, 'source_aware_smoke_contract', None),
                    validation_checkpoint_smoke_contract=getattr(
                        self.config,
                        'source_aware_validation_checkpoint_smoke_contract',
                        None),
                )
                if self.source_aware_session.next_batch_index != 0 or \
                        self.global_step != 0:
                    raise ValueError(
                        'Fresh source-aware attempt must start at step/batch zero')
                if self.version != 0:
                    raise ValueError(
                        'Fresh source-aware run must start in version_0')
            if not os.path.exists(self.model_dir):
                os.makedirs(self.model_dir)
            train_config_path = os.path.join(
                self.config.save_dir, 'train_config.yaml')
            if self.source_aware_session is not None:
                source_config_path = self._formal_runtime_provenance[
                    'training_config']['path']
                with open(source_config_path, 'rb') as fin, \
                        open(train_config_path, 'xb') as fout:
                    while True:
                        chunk = fin.read(1024 * 1024)
                        if not chunk:
                            break
                        fout.write(chunk)
                    fout.flush()
                    os.fsync(fout.fileno())
                expected_config_sha = self._formal_runtime_provenance[
                    'training_config']['sha256']
                if sha256_file(train_config_path) != expected_config_sha:
                    raise RuntimeError(
                        'Saved training config differs from A-bound YAML')
            else:
                with open(train_config_path, 'w') as fout:
                    yaml.safe_dump(self.save_config, fout)
            if self.config.enable_mixed_precision:
                print_log(f'Mixed precision enabled, with dtype = {self.half_precision_type}')
        # main device
        main_device_id = local_rank if local_rank != -1 else device_ids[0]
        device = torch.device('cpu' if main_device_id == -1 else f'cuda:{main_device_id}')
        # device = torch.device('cpu')
        self.model.to(device)
        move_optimizer_to_device(self.optimizer, device)
        if local_rank != -1:
            print_log(f'Using data parallel, local rank {local_rank}, all {device_ids}')
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[local_rank], output_device=local_rank,
                find_unused_parameters=self.config.find_unused_parameters
            )
        else:
            print_log(f'training on {device_ids}')
        while not self._check_train_finished():
            print_log(f'epoch{self.epoch} starts') if self._is_main_proc() else 1
            self._train_epoch(device)
            if (self.config.val_freq_mode == 'epoch') and ((self.epoch + 1) % self.config.val_freq == 0):
                print_log(f'validating ...') if self._is_main_proc() else 1
                self._valid_epoch(device)
            self.epoch += 1
            if not getattr(self.config, 'strict_formal', False) and \
                    self.patience <= 0:
                break
        if getattr(self.config, 'strict_formal', False):
            expected_validations = int(
                self.config.expected_validation_checkpoints)
            if self.global_step != self.config.max_step:
                raise RuntimeError(
                    f'Formal training stopped at step {self.global_step}, '
                    f'expected {self.config.max_step}')
            if self.completed_validations != expected_validations:
                raise RuntimeError(
                    f'Formal training completed {self.completed_validations} '
                    f'validations, expected {expected_validations}')
            if self.source_aware_session is not None:
                self.source_aware_session.verify_finished(
                    self.completed_validations)
            self._assert_model_finite('formal training completion')
            self._assert_frozen_state_unchanged('formal training completion')
            if getattr(self.config, 'audit_state_hash_every_step', False):
                if len(self.determinism_trace) != self.global_step:
                    raise RuntimeError(
                        f'Determinism trace has {len(self.determinism_trace)} '
                        f'rows for {self.global_step} steps')
                trace_path = os.path.join(
                    self.config.save_dir, 'determinism_trace.json')
                with open(trace_path, 'w', encoding='utf-8') as fout:
                    json.dump(
                        self.determinism_trace, fout, indent=2,
                        sort_keys=True)
                    fout.write('\n')
                with open(trace_path, 'rb') as fin:
                    trace_sha256 = hashlib.sha256(fin.read()).hexdigest()
                print_log(
                    f'Determinism trace: {trace_path}, '
                    f'sha256={trace_sha256}')

    def log(self, name, value, step, val=False, batch_size=1):
        if getattr(self.config, 'strict_formal', False):
            if isinstance(value, torch.Tensor):
                if value.numel() != 1 or not torch.isfinite(value).item():
                    raise FloatingPointError(
                        f'Formal log {name!r} must be a finite scalar tensor')
            elif isinstance(value, (int, float, np.number)):
                if not np.isfinite(value):
                    raise FloatingPointError(
                        f'Formal log {name!r} is non-finite: {value}')
            else:
                raise TypeError(
                    f'Formal log {name!r} has unsupported value type '
                    f'{type(value)}')
        if self._is_main_proc():
            if isinstance(value, torch.Tensor):
                value = value.cpu().item()
            if val:
                if name not in self.writer_buffer:
                    self.writer_buffer[name] = []
                self.writer_buffer[name].extend([value] * batch_size)
            else:
                if self.writer is None:
                    if self.config.logger == 'wandb': wandb.log({ name: value }, step=step)    # wandb
                    else: raise ValueError(f'Local writer is None but the logger name {self.config.logger} not recognized.')
                else: self.writer.add_scalar(name, value, step)         # tensorboard

    # define optimizer
    def get_optimizer(self):
        opt_cfg = deepcopy(self.config.optimizer)
        cls = getattr(torch.optim, opt_cfg.pop('class'))
        frozen_prefixes = tuple(
            getattr(self.config, 'frozen_parameter_prefixes', []))
        frozen_names = []
        trainable_parameters = []
        for name, parameter in self.model.named_parameters():
            if frozen_prefixes and name.startswith(frozen_prefixes):
                parameter.requires_grad_(False)
                frozen_names.append(name)
            elif parameter.requires_grad:
                trainable_parameters.append(parameter)
        if frozen_prefixes and not frozen_names:
            raise ValueError(
                f'No parameters matched frozen prefixes {frozen_prefixes}')
        if not trainable_parameters:
            raise ValueError('Optimizer would have no trainable parameters')
        if getattr(self.config, 'strict_formal', False) and frozen_prefixes:
            frozen_names_sha = hashlib.sha256(
                ''.join(f'{name}\n' for name in frozen_names).encode('utf-8')
            ).hexdigest()
            expected_sha = getattr(
                self.config, 'expected_frozen_parameter_names_sha256', None)
            if frozen_names_sha != expected_sha:
                raise ValueError(
                    f'Frozen parameter-name SHA mismatch: {frozen_names_sha} '
                    f'!= {expected_sha}')
        optimizer = cls(trainable_parameters, **opt_cfg)
        return optimizer

    # scheduler example: linear. Return None if no scheduler is needed.
    def get_scheduler(self, optimizer):
        if not hasattr(self.config, 'scheduler'):
            return None
        sched_cfg = deepcopy(self.config.scheduler)
        cls = getattr(torch.optim.lr_scheduler, sched_cfg.pop('class'))
        freq = sched_cfg.pop('frequency')
        return {
            'scheduler': cls(optimizer, **sched_cfg),
            'frequency': freq # batch/epoch/val_epoch
        }

    ########## Overload these functions below ##########
    # train step, note that batch should be dict/list/tuple/instance. Objects with .to(device) attribute will be automatically moved to the same device as the model
    def train_step(self, batch, batch_idx):
        loss = self.model(batch)
        self.log('Loss/train', loss, batch_idx)
        return loss

    # validation step
    def valid_step(self, batch, batch_idx):
        loss = self.model(batch)
        self.log('Loss/validation', loss, batch_idx, val=True)
        return loss
