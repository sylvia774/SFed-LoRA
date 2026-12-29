#!/usr/bin/env python3
"""Portable, single-GPU LLM entry. No Slurm submission, retries or GPU release."""
import argparse
import copy
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'scripts/experiments'))
from experiment_config import (ALGORITHMS, CATALOG, VARIANTS, apply_parameters,
    load_catalog, load_template, render_experiment, validate_algorithm)
from experiment_runtime import atomic_json


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def validate_name(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or name in ('.', '..'):
        raise ValueError('Experiment name must be a simple directory name')


def check_resources(gpu):
    if not re.fullmatch(r'(\d+|GPU-[A-Za-z0-9-]+)', str(gpu)):
        raise ValueError('Select exactly one GPU index or UUID')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible and str(gpu) not in visible.split(',') and not str(gpu).startswith('GPU-'):
        raise ValueError('GPU is outside inherited CUDA_VISIBLE_DEVICES: ' + visible)
    host = socket.gethostname().split('.')[0]
    if host.startswith(('admin', 'login')):
        raise ValueError('Never train on the login node; join a GPU allocation first')
    if re.fullmatch(r'gpu\d+', host) and shutil.which('scontrol') and not os.environ.get('SLURM_JOB_ID', '').isdigit():
        raise ValueError('Cluster GPU nodes require a Slurm allocation')
    identity = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-gpu=uuid', '--format=csv,noheader,nounits'], text=True).strip()
    if not re.fullmatch(r'GPU-[A-Za-z0-9-]+', identity):
        raise ValueError('Cannot verify the selected GPU UUID')
    if visible and str(gpu) not in visible.split(','):
        allocated = subprocess.check_output(['nvidia-smi', '-i', visible,
            '--query-gpu=uuid', '--format=csv,noheader,nounits'], text=True).splitlines()
        if identity not in [value.strip() for value in allocated]:
            raise ValueError('GPU UUID is outside inherited CUDA_VISIBLE_DEVICES')
    apps = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    if apps.strip():
        raise ValueError('Selected GPU already has compute processes; nothing was stopped')
    return identity


def execute(config, output, checkpoint, gpu, online=False):
    """Run one owned child, retaining logs even on failure. Never overwrite a run."""
    output, checkpoint = Path(output).resolve(), Path(checkpoint).resolve()
    validate_name(output.name)
    identity = check_resources(gpu) or str(gpu)
    if output == checkpoint:
        raise ValueError('Output and checkpoint directories must be different')
    if output.exists() or checkpoint.exists():
        raise FileExistsError('Output/checkpoint directory already exists; choose a new name')
    lockdir = Path(tempfile.gettempdir()) / ('sfed-lora-gpu-locks-' + str(os.getuid()))
    if lockdir.is_symlink():
        raise ValueError('Refusing a symlink GPU lock directory')
    lockdir.mkdir(mode=0o700, exist_ok=True)
    if lockdir.stat().st_uid != os.getuid():
        raise ValueError('GPU lock directory belongs to another user')
    lockfd = os.open(lockdir / (identity + '.lock'), os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lockfd, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Another SFed launcher owns this GPU') from exc
        check_resources(gpu)
        output.mkdir(parents=True, exist_ok=False)
        checkpoint.mkdir(parents=True, exist_ok=False)
        (output / 'logs').mkdir()
        cfg = copy.deepcopy(config)
        cfg.update(outdir=str(output), expname='results', device=0, eval_device=0)
        cfg['federate']['save_to'] = str(checkpoint / 'best.ckpt')
        config_path = output / 'launch_config.yaml'
        with config_path.open('x') as stream:
            yaml.safe_dump(cfg, stream, sort_keys=False)
        command = [sys.executable, '-u', str(PROJECT / 'federatedscope/main.py'), '--cfg', str(config_path)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM='false',
                   PYTHONFAULTHANDLER='1', OMP_NUM_THREADS=os.getenv('OMP_NUM_THREADS', '4'),
                   TZ='Asia/Shanghai')
        if not online:
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        else:
            env.pop('HF_HUB_OFFLINE', None)
            env.pop('TRANSFORMERS_OFFLINE', None)
        state = dict(experiment=output.name, started_at=now(), hostname=socket.gethostname(),
                     job_id=os.getenv('SLURM_JOB_ID'), gpu=str(gpu), command=command,
                     config=str(config_path), checkpoint=str(checkpoint), exit_code=None)
        (output / 'run_goal.md').write_text('# Experiment\n\n```json\n' +
            json.dumps(state, ensure_ascii=False, indent=2) + '\n```\n')
        process = None
        code = 1
        old_term = None
        with (output / 'logs/train.log').open('x', buffering=1) as log:
            log.write('EXPERIMENT_ID=' + output.name + '\nSTART_TIME=' + now() + '\n')
            log.write('CONFIG=' + str(config_path) + '\nCOMMAND=' + json.dumps(command) + '\n')
            try:
                process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                state['pid'] = process.pid
                (output / 'python.pid').write_text(str(process.pid) + '\n')
                def interrupted(signum, frame):
                    raise KeyboardInterrupt
                old_term = signal.signal(signal.SIGTERM, interrupted)
                code = process.wait()
            except KeyboardInterrupt:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                code = 130
            except OSError as error:
                state['error'] = str(error)
                log.write('LAUNCH_ERROR=' + str(error) + '\n')
            finally:
                if old_term is not None:
                    signal.signal(signal.SIGTERM, old_term)
                log.write('EXIT_CODE=' + str(code) + '\nEND_TIME=' + now() + '\n')
                state.update(exit_code=code, ended_at=now())
                atomic_json(output / 'launch_status.json', state)
        return code


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    selector = p.add_mutually_exclusive_group()
    selector.add_argument('--algorithm', choices=ALGORITHMS)
    selector.add_argument('--experiment', help='Name from the experiment parameter catalog')
    p.add_argument('--catalog', type=Path, default=CATALOG)
    p.add_argument('--list', action='store_true', help='List profiles; no files or GPU access')
    p.add_argument('--variant', choices=VARIANTS)
    for flag in ('rank', 'clients', 'alpha', 'seed', 'rounds', 'local-steps', 'batch-size', 'warmup-steps'):
        p.add_argument('--' + flag, type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--clip', type=float)
    p.add_argument('--optimizer', choices=('SGD', 'AdamW'))
    p.add_argument('--name', help='Unique output directory name (existing runs are never overwritten)')
    p.add_argument('--gpu', help='Single GPU index/UUID from the current allocation')
    p.add_argument('--model-path', default=os.getenv('SFED_MODEL_PATH'))
    p.add_argument('--data-root', type=Path)
    p.add_argument('--output-root', type=Path,
                   help='Override the default exp/<algorithm> result directory')
    p.add_argument('--checkpoint-root', type=Path)
    p.add_argument('--online', action='store_true', help='Allow HF downloads; default is offline')
    p.add_argument('--dry-run', action='store_true', help='Print full configuration; no writes/training/GPU access')
    return p


def prepare(args):
    if args.experiment:
        catalog = load_catalog(args.catalog)
        if args.experiment not in catalog['experiments']:
            raise ValueError('Unknown experiment: ' + args.experiment)
        algorithm = catalog['experiments'][args.experiment]['algorithm']
        cfg = render_experiment(args.experiment, args.catalog)
    elif args.algorithm:
        algorithm = args.algorithm
        cfg = load_template(algorithm)
    else:
        raise ValueError('Specify --algorithm or --experiment')
    parameters = {name: getattr(args, name) for name in
        ('variant', 'rank', 'clients', 'alpha', 'seed', 'rounds', 'local_steps',
         'batch_size', 'lr', 'optimizer', 'clip') if getattr(args, name) is not None}
    apply_parameters(cfg, parameters)
    if args.clients is not None:
        cfg['federate'].update(sample_client_num=args.clients, sample_client_rate=1.0)
    elif cfg['federate'].get('sample_client_rate') == 1.0 or cfg['federate'].get('sample_client_num', -1) < 0:
        cfg['federate']['sample_client_num'] = cfg['federate']['client_num']
    if args.warmup_steps is not None:
        apply_parameters(cfg, {'warmup_steps': args.warmup_steps})
    elif (args.rounds is not None or args.local_steps is not None) and cfg['train'].get('scheduler', {}).get('type') == 'warmup_step':
        cfg['train']['scheduler']['total_steps'] = cfg['federate']['total_round_num'] * cfg['train']['local_update_steps']
    cfg.setdefault('seed', 0)
    validate_algorithm(cfg, algorithm)
    for value in (cfg['federate']['client_num'], cfg['federate']['total_round_num'], cfg['train']['local_update_steps'], cfg['dataloader']['batch_size']):
        if type(value) is not int or value <= 0:
            raise ValueError('clients, rounds, local_steps and batch_size must be positive integers')
    scheduler = cfg['train'].get('scheduler', {})
    if scheduler.get('type') == 'warmup_step' and not 0 <= scheduler['warmup_steps'] <= scheduler['total_steps']:
        raise ValueError('warmup_steps must not exceed total local optimizer steps')
    adapter = cfg['llm']['adapter']['args'][0]
    variant = next(k for k, v in VARIANTS.items() if v == (adapter.get('use_rslora', False), adapter.get('scale_alpha_by_client_num', False)))
    suffix = {'lora': '', 'rslora': '_rslora', 'sfed': '_sfed_lora'}[variant]
    clients = cfg['federate']['client_num']
    lr = format(float(cfg['train']['optimizer']['lr']), '.6g')
    date = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d')
    client_tag = '_client' + str(clients) if clients != 3 else ''
    warm = '_warmup' + str(scheduler['warmup_steps']) if scheduler.get('type') == 'warmup_step' else '_nowarmup'
    clip = cfg.get('grad', {}).get('grad_clip', -1.0)
    if not math.isfinite(clip):
        raise ValueError('Gradient clip must be finite')
    clip_tag = '_clip' + format(clip, 'g') if clip > 0 else '_noclip'
    dataset = cfg['data']['type'].split('@')[0]
    optimizer_tag = '' if cfg['train']['optimizer']['type'].lower() == 'sgd' else '_' + cfg['train']['optimizer']['type'].lower()
    # Match the existing experiment convention: 0.005 -> lr5e3.
    if float(lr) < 1:
        coefficient, exponent = format(float(lr), '.10e').split('e')
        lr = format(float(coefficient), 'g') + 'e' + str(abs(int(exponent)))
    name = args.name or (algorithm + '_' + dataset + suffix + client_tag + '_r' + str(adapter['r']) +
        '_alpha' + str(adapter['lora_alpha']) + optimizer_tag + '_lr' + lr + '_seed' + str(cfg['seed']) + warm + clip_tag + '_' + date)
    validate_name(name)
    output_root = args.output_root or PROJECT / 'exp' / algorithm
    output = output_root.expanduser().resolve() / name
    checkpoint_root = args.checkpoint_root or Path(tempfile.gettempdir()) / 'sfed-lora-checkpoints' / os.getenv('SLURM_JOB_ID', 'local')
    checkpoint = checkpoint_root.expanduser().resolve() / name
    cfg.update(outdir=str(output), expname='results', device=0, eval_device=0)
    cfg['federate']['save_to'] = str(checkpoint / 'best.ckpt')
    cfg['data']['root'] = str((args.data_root or PROJECT / 'data').expanduser().resolve())
    local_model = PROJECT.parent / 'models/Llama-2-7b-hf'
    model = args.model_path or (str(local_model) if local_model.is_dir() else None)
    if model:
        cfg['model']['type'] = model if model.endswith('@huggingface_llm') else model + '@huggingface_llm'
    return cfg, output, checkpoint


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.list:
            for name, entry in load_catalog(args.catalog)['experiments'].items():
                print(entry['algorithm'] + '\t' + name)
            return 0
        cfg, output, checkpoint = prepare(args)
        if args.dry_run:
            print(yaml.safe_dump(cfg, sort_keys=False), end='')
            return 0
        gpu = args.gpu or os.getenv('CUDA_VISIBLE_DEVICES', '')
        check_resources(gpu)
        # Configuration validation only; this does not load a model or dataset.
        sys.path.insert(0, str(PROJECT))
        from federatedscope.core.configs.config import global_cfg, CfgNode
        checked = global_cfg.clone()
        checked.merge_from_other_cfg(CfgNode(cfg))
        code = execute(cfg, output, checkpoint, gpu, args.online)
        if code != 0:
            return code if code > 0 else 128 - code
        from experiment_runtime import validate_completion
        try:
            result = validate_completion({'stages': [{'outdir': str(output),
                'config': str(output / 'launch_config.yaml'), 'checkpoint_dir': str(checkpoint)}]}, 0)
            status = 'SUCCESS_FULL100_ROUNDS' if cfg['federate']['total_round_num'] == 100 else 'SUCCESS_CONFIGURED_ROUNDS'
            result.update(status=status, training_exit_code=0, validated_at=now())
        except (OSError, ValueError) as error:
            result = dict(status='VALIDATION_FAILED', reason=str(error), training_exit_code=0, validated_at=now())
            atomic_json(output / 'completion.json', result)
            print('Training exited 0 but completion validation failed: ' + str(error), file=sys.stderr)
            return 2
        atomic_json(output / 'completion.json', result)
        print('Completed: ' + str(output))
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
