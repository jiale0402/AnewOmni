# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

#!/usr/bin/python
# -*- coding:utf-8 -*-
import os
import argparse
import hashlib
import io
import json
import re
import stat
import sys

import yaml
import torch

from utils.logger import print_log
from utils.random_seed import setup_seed, SEED
from utils.config_utils import overwrite_values
from utils import register as R

########### Import your packages below ##########
from trainer import create_trainer
from data import create_dataset, create_dataloader
from utils.nn_utils import count_parameters
import models


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fin:
        while True:
            chunk = fin.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def canonical_config_sha256(value):
    encoded = json.dumps(
        value, allow_nan=False, ensure_ascii=False,
        separators=(',', ':'), sort_keys=True).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def regular_absolute_file_record(path, field):
    if not isinstance(path, str) or not os.path.isabs(path):
        raise ValueError(f'{field} must be an absolute path')
    if os.path.islink(path):
        raise ValueError(f'{field} must be a regular non-symlink file')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | \
        getattr(os, 'O_CLOEXEC', 0)
    descriptor = os.open(path, flags)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f'{field} must be a regular file')
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
        if (before.st_dev, before.st_ino, before.st_size,
                before.st_mtime_ns) != (after.st_dev, after.st_ino,
                                        after.st_size, after.st_mtime_ns):
            raise ValueError(f'{field} changed while being read')
    finally:
        os.close(descriptor)
    payload = b''.join(chunks)
    resolved = os.path.realpath(path)
    current = os.stat(path, follow_symlinks=False)
    if (current.st_dev, current.st_ino) != (after.st_dev, after.st_ino):
        raise ValueError(f'{field} path was replaced while being read')
    record = {
        'path': resolved,
        'bytes': len(payload),
        'sha256': hashlib.sha256(payload).hexdigest(),
    }
    return record, payload


def checkpoint_state_dict(path):
    checkpoint_record, checkpoint_bytes = regular_absolute_file_record(
        path, 'base checkpoint')
    checkpoint = torch.load(
        io.BytesIO(checkpoint_bytes), weights_only=False, map_location='cpu')
    if hasattr(checkpoint, 'state_dict'):
        state_dict = checkpoint.state_dict()
    elif isinstance(checkpoint, dict) and isinstance(checkpoint.get('state_dict'), dict):
        state_dict = checkpoint['state_dict']
    elif isinstance(checkpoint, dict) and all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in checkpoint.items()):
        state_dict = checkpoint
    else:
        raise TypeError(f'Unsupported checkpoint payload in {path}')
    return state_dict, checkpoint_record


def canonical_state_sha256(state_dict, prefixes=None):
    prefixes = tuple(prefixes or ())
    digest = hashlib.sha256()
    matched = 0
    for name in sorted(state_dict):
        if prefixes and not name.startswith(prefixes):
            continue
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode('utf-8') + b'\0')
        digest.update(str(tensor.dtype).encode('ascii') + b'\0')
        digest.update(','.join(str(dim) for dim in tensor.shape).encode('ascii') + b'\0')
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        matched += 1
    if prefixes and matched == 0:
        raise ValueError(f'No state keys matched prefixes {prefixes}')
    return digest.hexdigest()


def parse():
    parser = argparse.ArgumentParser(description='training')

    # device
    parser.add_argument('--gpus', type=int, nargs='+', required=True, help='gpu to use, -1 for cpu')
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank. Necessary for using the torch.distributed.launch utility.")
    
    # config
    parser.add_argument('--config', type=str, required=True, help='Path to the yaml configure')
    parser.add_argument('--seed', type=int, default=SEED, help='Random seed')
    parser.add_argument(
        '--formal-launch-binding', type=str, default=None,
        help='Absolute outer A path supplied by the immutable pod spec')
    parser.add_argument(
        '--expected-formal-launch-binding-sha256', type=str, default=None,
        help='Root-approved outer A SHA literal supplied by the pod spec')
    parser.add_argument(
        '--expected-formal-argv-sha256', type=str, default=None,
        help='Root-approved digest of exact argv excluding this flag')

    raw_argv = sys.argv[1:]
    for sensitive in (
            '--config', '--seed', '--formal-launch-binding',
            '--expected-formal-launch-binding-sha256',
            '--expected-formal-argv-sha256'):
        count = sum(
            value == sensitive or value.startswith(sensitive + '=')
            for value in raw_argv)
        if count > 1:
            raise ValueError(
                f'Duplicate sensitive formal flag is forbidden: {sensitive}')
    return parser.parse_known_args()


def main(args, opt_args):

    # load config
    config_path = os.path.realpath(args.config)
    if not os.path.isabs(args.config) or os.path.islink(args.config) or \
            not os.path.isfile(args.config):
        raise ValueError(
            'Training config must be an absolute regular non-symlink file')
    config_record, config_bytes = regular_absolute_file_record(
        args.config, 'training config')
    config_path = config_record['path']
    config = yaml.safe_load(config_bytes)
    if not isinstance(config, dict):
        raise ValueError('Training config root must be an object')
    original_config = config
    original_trainer = original_config.get('trainer', {})
    original_trainer_config = original_trainer.get('config', {}) \
        if isinstance(original_trainer, dict) else {}
    if isinstance(original_trainer_config, dict) and \
            original_trainer_config.get('strict_formal') is True and opt_args:
        raise ValueError(
            'Strict formal training forbids CLI config overrides; A binds '
            'the complete YAML')
    config = overwrite_values(config, opt_args)
    trainer_config = config['trainer']['config']
    if trainer_config.get('strict_formal', False):
        if any(name in trainer_config for name in (
                'formal_launch_binding_path',
                'expected_formal_launch_binding_sha256')):
            raise ValueError(
                'A path/SHA must come from immutable CLI/pod spec, not YAML')
        if not isinstance(args.formal_launch_binding, str) or \
                not os.path.isabs(args.formal_launch_binding):
            raise ValueError('--formal-launch-binding must be absolute')
        binding_record, _ = regular_absolute_file_record(
            args.formal_launch_binding, 'formal launch binding')
        expected_binding_sha = args.expected_formal_launch_binding_sha256
        if not isinstance(expected_binding_sha, str) or re.fullmatch(
                r'[0-9a-f]{64}', expected_binding_sha) is None:
            raise ValueError(
                '--expected-formal-launch-binding-sha256 must be a '
                'root-approved lowercase SHA256 literal')
        if binding_record['sha256'] != expected_binding_sha:
            raise ValueError(
                'Formal launch binding differs from root-approved SHA literal')
        raw_argv = sys.argv[1:]
        sensitive_counts = {
            flag: sum(
                value == flag or value.startswith(flag + '=')
                for value in raw_argv)
            for flag in (
                '--config', '--seed', '--formal-launch-binding',
                '--expected-formal-launch-binding-sha256',
                '--expected-formal-argv-sha256')
        }
        if any(count != 1 for count in sensitive_counts.values()):
            raise ValueError(
                'Formal sensitive flags must each occur exactly once: '
                f'{sensitive_counts}')
        argv_without_digest = list(raw_argv)
        digest_index = next(
            index for index, value in enumerate(argv_without_digest)
            if value == '--expected-formal-argv-sha256' or
            value.startswith('--expected-formal-argv-sha256='))
        if argv_without_digest[digest_index] == \
                '--expected-formal-argv-sha256':
            del argv_without_digest[digest_index:digest_index + 2]
        else:
            del argv_without_digest[digest_index]
        actual_argv_sha = canonical_config_sha256(argv_without_digest)
        if args.expected_formal_argv_sha256 != actual_argv_sha:
            raise ValueError(
                'Formal argv differs from root-approved pod argv digest')
        formal_seed = trainer_config.get('formal_seed')
        if formal_seed != 0 or isinstance(formal_seed, bool) or args.seed != 0:
            raise ValueError(
                f'CLI/formal seed must both be 0, got '
                f'{args.seed}/{formal_seed}')
        if os.environ.get('PYTHONHASHSEED') != '0':
            raise ValueError('PYTHONHASHSEED must be the literal 0')
        train_entrypoint, _ = regular_absolute_file_record(
            os.path.realpath(__file__), 'train entrypoint')
        python_interpreter, _ = regular_absolute_file_record(
            os.path.realpath(sys.executable), 'Python interpreter')
        config['_runtime_audit'] = {
            'formal_launch_binding_path': binding_record['path'],
            'expected_formal_launch_binding_sha256': expected_binding_sha,
            'training_config': {
                **config_record,
                'canonical_content_sha256': canonical_config_sha256(
                    original_config),
            },
            'cli_seed': args.seed,
            'pythonhashseed': os.environ.get('PYTHONHASHSEED'),
            'train_entrypoint_code': train_entrypoint,
            'python_interpreter': python_interpreter,
            'cli_overrides': [],
            'formal_process_argv': {
                'argv': raw_argv,
                'argv_without_digest_flag_canonical_sha256': actual_argv_sha,
                'sensitive_flag_occurrences': sensitive_counts,
            },
        }
        if not config.get('load_ckpt'):
            raise ValueError(
                'strict_formal continuation requires a non-empty load_ckpt')
        if config.get('model', {}).get('class') == 'LDMMolDesignClean' and \
                not config.get('model', {}).get('autoencoder_ckpt'):
            raise ValueError(
                'strict_formal LDM requires a non-empty autoencoder_ckpt')
        required_files = trainer_config.get('required_file_sha256')
        if not isinstance(required_files, list) or not required_files:
            raise ValueError('strict_formal requires non-empty required_file_sha256')
        verified_files = {}
        for entry in required_files:
            if not isinstance(entry, dict) or set(entry) != {'role', 'path', 'sha256'}:
                raise ValueError(
                    'Each required_file_sha256 entry must contain exactly '
                    'role, path, sha256')
            real_path = os.path.realpath(entry['path'])
            if real_path in verified_files:
                raise ValueError(f'Duplicate required file path: {real_path}')
            actual_sha = sha256_file(real_path)
            if actual_sha != entry['sha256']:
                raise ValueError(
                    f'Required file SHA mismatch for {entry["role"]}: '
                    f'{actual_sha} != {entry["sha256"]}')
            verified_files[real_path] = {
                'role': entry['role'], 'sha256': actual_sha}
        required_model_files = []
        if config.get('load_ckpt'):
            required_model_files.append(os.path.realpath(config['load_ckpt']))
        autoencoder_ckpt = config.get('model', {}).get('autoencoder_ckpt')
        if autoencoder_ckpt:
            required_model_files.append(os.path.realpath(autoencoder_ckpt))
        missing_required = [
            path for path in required_model_files if path not in verified_files]
        if missing_required:
            raise ValueError(
                f'Model checkpoint paths absent from required_file_sha256: '
                f'{missing_required}')
        config.setdefault('_runtime_audit', {})[
            'verified_required_files'] = verified_files

    ########## define your model #########
    model = R.construct(config['model'])
    if trainer_config.get('strict_formal', False):
        for path, audit in config['_runtime_audit'][
                'verified_required_files'].items():
            actual_sha = sha256_file(path)
            if actual_sha != audit['sha256']:
                raise RuntimeError(
                    f'Required file changed during model construction for '
                    f'{audit["role"]}: {actual_sha} != {audit["sha256"]}')
    if len(config.get('load_ckpt', '')):
        checkpoint_path = config['load_ckpt']
        state_dict, checkpoint_record = \
            checkpoint_state_dict(checkpoint_path)
        exclude_prefixes = tuple(config.get('load_ckpt_exclude_prefixes', []))
        checkpoint_bytes = checkpoint_record['bytes']
        checkpoint_sha = checkpoint_record['sha256']
        if trainer_config.get('strict_formal', False):
            frozen_required_sha = config['_runtime_audit'][
                'verified_required_files'][
                    os.path.realpath(checkpoint_path)]['sha256']
            if checkpoint_sha != frozen_required_sha:
                raise RuntimeError(
                    f'Checkpoint changed after preflight verification: '
                    f'{checkpoint_sha} != {frozen_required_sha}')
        runtime_audit = config.setdefault('_runtime_audit', {})
        checkpoint_role = (
            'vae_base_checkpoint'
            if config.get('model', {}).get('class') ==
            'CondIterAutoEncoderEdge'
            else 'ldm_base_checkpoint'
        )
        runtime_audit['load_checkpoint'] = {
            'role': checkpoint_role,
            'path': os.path.realpath(checkpoint_path),
            'bytes': checkpoint_bytes,
            'sha256': checkpoint_sha,
        }
        runtime_audit['load_checkpoint_path'] = os.path.realpath(checkpoint_path)
        runtime_audit['load_checkpoint_bytes'] = checkpoint_bytes
        runtime_audit['load_checkpoint_sha256'] = checkpoint_sha
        runtime_audit['load_checkpoint_exclude_prefixes'] = list(exclude_prefixes)
        if exclude_prefixes:
            model_state = model.state_dict()
            expected_missing = sorted(
                name for name in model_state if name.startswith(exclude_prefixes))
            if not expected_missing:
                raise ValueError(
                    f'No model keys match excluded prefixes {exclude_prefixes}')
            excluded_sha_before = canonical_state_sha256(
                model_state, exclude_prefixes)
            filtered_state = {
                name: tensor for name, tensor in state_dict.items()
                if not name.startswith(exclude_prefixes)
            }
            incompatible = model.load_state_dict(filtered_state, strict=False)
            actual_missing = sorted(incompatible.missing_keys)
            actual_unexpected = sorted(incompatible.unexpected_keys)
            if actual_missing != expected_missing or actual_unexpected:
                raise ValueError(
                    'Filtered checkpoint load mismatch: '
                    f'missing={actual_missing[:10]} (expected '
                    f'{expected_missing[:10]}), unexpected={actual_unexpected[:10]}')
            excluded_sha_after = canonical_state_sha256(
                model.state_dict(), exclude_prefixes)
            if excluded_sha_after != excluded_sha_before:
                raise RuntimeError(
                    'Excluded state changed while loading checkpoint: '
                    f'{excluded_sha_before} != {excluded_sha_after}')
            runtime_audit['excluded_state_sha256_before_load'] = excluded_sha_before
            runtime_audit['excluded_state_sha256_after_load'] = excluded_sha_after
        else:
            model.load_state_dict(state_dict, strict=True)
        runtime_audit['model_state_sha256_after_load'] = canonical_state_sha256(
            model.state_dict())
        print_log(
            f'Loaded weights from {checkpoint_path}, sha256={checkpoint_sha}')

    ########### load your train / valid set ###########
    train_set, valid_set, _ = create_dataset(config['dataset'])

    ########## define your trainer/trainconfig #########
    if len(args.gpus) > 1:
        args.local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(args.local_rank)
        # torch.distributed.init_process_group(backend='nccl', world_size=len(args.gpus))
        torch.distributed.init_process_group(backend='nccl', world_size=int(os.environ['WORLD_SIZE'])) # set by torchrun
    else:
        args.local_rank = -1

    if args.local_rank <= 0:
        print_log(f'Number of parameters: {count_parameters(model) / 1e6} M')
    
    train_loader = create_dataloader(train_set, config['dataloader'].get('train', config['dataloader']), len(args.gpus))
    valid_loader = create_dataloader(valid_set, config['dataloader'].get('valid', config['dataloader']))
    
    trainer = create_trainer(config, model, train_loader, valid_loader)
    trainer.train(args.gpus, args.local_rank)


if __name__ == '__main__':
    args, opt_args = parse()
    print_log(f'Overwritting args: {opt_args}')
    setup_seed(args.seed)
    # torch.autograd.set_detect_anomaly(True)
    main(args, opt_args)
