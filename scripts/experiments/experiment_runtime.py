"""Shared completion checks and atomic status output for the experiment entry.

This module never starts/stops training, retries experiments, polls GPUs or
releases Slurm jobs. Validation is read-only; only atomic_json writes files.
"""
import ast
import json
import math
import os
from pathlib import Path
import re
import tempfile

from experiment_config import read_configuration

GRAD_FIELDS = ('train_grad_mean_tensor_l2', 'train_grad_global_l2',
               'train_grad_rms_per_scalar')

ANSI = re.compile(r'\x1b\[[0-9;]*m')


class _Numbers(ast.NodeTransformer):
    def visit_Name(self, node):
        values = {'nan': float('nan'), 'inf': float('inf')}
        if node.id not in values:
            raise ValueError('unsupported literal name')
        return ast.copy_location(ast.Constant(values[node.id]), node)


def _payload(line):
    line = ANSI.sub('', line)
    start = line.find("{'Role':")
    if start < 0:
        return None
    try:
        tree = _Numbers().visit(ast.parse(line[start:].strip(), mode='eval'))
        value = ast.literal_eval(tree)
        return value if isinstance(value, dict) else None
    except (SyntaxError, ValueError, TypeError):
        return None


def parse_record(line):
    """Only actual round-level global validation records, not best summaries."""
    if 'Results_weighted_avg' not in line or 'val_ppl' not in line:
        return None
    value = _payload(line)
    if (value and str(value.get('Role', '')).startswith('Server')
            and type(value.get('Round')) is int
            and 'val_ppl' in value.get('Results_weighted_avg', {})):
        return value
    return None


def check_token_ppl(record):
    metrics = record['Results_weighted_avg']
    count = metrics['val_completion_token_count']
    nll = metrics['val_completion_nll_sum']
    ppl = metrics['val_ppl']
    if count <= 0 or not math.isfinite(nll) or not math.isfinite(ppl):
        raise ValueError('invalid token-weighted completion PPL statistics')
    if not math.isclose(math.log(ppl), nll / count, abs_tol=1e-5):
        raise ValueError('PPL does not equal exp(token NLL / token count)')


def validate_completion(entry, stage):
    s = entry['stages'][stage]
    out = Path(s['outdir'])
    cfg = read_configuration(s['config'])
    rounds = cfg['federate']['total_round_num']
    clients = cfg['federate']['client_num']
    log = (out / 'logs/train.log').read_text(errors='replace')
    for marker in ('Training is finished!', 'Final evaluation is finished!',
                   'EXIT_CODE=0'):
        if marker not in log:
            raise ValueError('missing completion marker: ' + marker)
    trained = set()
    for line in log.splitlines():
        if 'train_total' not in line or 'Results_raw' not in line:
            continue
        item = _payload(line)
        if not item:
            continue
        raw = item.get('Results_raw', {})
        if 'train_total' not in raw:
            continue
        client_match = re.fullmatch(r'Client #(\d+)', str(item.get('Role')))
        if not client_match:
            continue
        for field in GRAD_FIELDS:
            if not math.isfinite(raw.get(field, float('nan'))):
                raise ValueError('missing/nonfinite gradient field: ' + field)
        if raw['train_total'] != cfg.get('train', {}).get('local_update_steps', 10):
            raise ValueError('unexpected number of local training steps')
        trained.add((item['Round'], int(client_match.group(1))))
    expected = {(r, c) for r in range(rounds) for c in range(1, clients + 1)}
    if trained != expected:
        raise ValueError('not all clients completed all configured rounds')
    records = [r for line in (out / 'results/eval_results.log').read_text().splitlines()
               if (r := parse_record(line)) is not None]
    freq = cfg.get('eval', {}).get('freq', 2)
    expected_eval = set(range(freq - 1, rounds, freq)) | {rounds - 1}
    if {r['Round'] for r in records} != expected_eval:
        raise ValueError('missing expected global evaluation rounds')
    for r in records:
        check_token_ppl(r)
    final = [r for r in records if r['Round'] == rounds - 1][-1]
    for filename in ('config.yaml', 'eval_results.raw.gz'):
        if not (out / 'results' / filename).is_file():
            raise ValueError('missing output: ' + filename)
    ckpt = Path(s['checkpoint_dir'])
    names = ['best.ckpt', 'final_best.ckpt']
    if cfg.get('personalization', {}).get('local_param'):
        names.append('resume_final_best.ckpt')
    for filename in names:
        if not (ckpt / filename).is_file():
            raise ValueError('missing checkpoint: ' + filename)
    return {'final_round': rounds - 1,
            'final_ppl': final['Results_weighted_avg']['val_ppl'],
            'evaluation_count': len(records), 'client_round_count': len(trained)}


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
