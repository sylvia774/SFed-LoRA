"""Load the shipped algorithm templates and experiment parameters."""
import copy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]
TEMPLATES = PROJECT / 'federatedscope/llm/yamls'
CATALOG = Path(__file__).with_name('experiments.yaml')
ALGORITHMS = tuple(
    name for name in ('fedsa', 'fedex', 'flora', 'fedit', 'ffa')
    if (TEMPLATES / f'{name}-lora.yaml').is_file()
)
VARIANTS = {'lora': (False, False), 'rslora': (True, False), 'sfed': (True, True)}
PARAMETERS = {
    'rank': 'llm.adapter.args.0.r', 'alpha': 'llm.adapter.args.0.lora_alpha',
    'dropout': 'llm.adapter.args.0.lora_dropout',
    'target_modules': 'llm.adapter.args.0.target_modules',
    'clients': 'federate.client_num', 'sample_clients': 'federate.sample_client_num',
    'rounds': 'federate.total_round_num', 'seed': 'seed',
    'lr': 'train.optimizer.lr', 'optimizer': 'train.optimizer.type',
    'local_steps': 'train.local_update_steps', 'batch_size': 'dataloader.batch_size',
    'clip': 'grad.grad_clip', 'scheduler': 'train.scheduler',
}


def get_value(config, path):
    value = config
    for part in path.split('.'):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def set_value(config, path, value):
    parts = path.split('.')
    current = config
    for part, following in zip(parts[:-1], parts[1:]):
        if isinstance(current, list):
            current = current[int(part)]
        else:
            current = current.setdefault(part, [] if following.isdigit() else {})
    key = int(parts[-1]) if isinstance(current, list) else parts[-1]
    current[key] = copy.deepcopy(value)


def remove_value(config, path):
    parts = path.split('.')
    current = config
    for part in parts[:-1]:
        current = current[int(part)] if isinstance(current, list) else current[part]
    key = int(parts[-1]) if isinstance(current, list) else parts[-1]
    del current[key]


def portable(value, expand=False):
    """Make historical paths relocation-safe, without changing their meaning."""
    if isinstance(value, dict):
        return {key: portable(item, expand) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item, expand) for item in value]
    if isinstance(value, str):
        pairs = (('${PROJECT_DIR}', str(PROJECT)),
                 ('${PROJECT_PARENT}', str(PROJECT.parent)))
        if expand:
            for token, path in pairs:
                value = value.replace(token, path)
        else:
            for token, path in pairs:
                value = value.replace(path, token)
    return value


def fingerprint(config):
    return hashlib.sha256(json.dumps(portable(config), sort_keys=True,
        separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def load_template(algorithm):
    if algorithm not in ALGORITHMS:
        raise ValueError('Unknown algorithm: ' + str(algorithm))
    config = yaml.safe_load((TEMPLATES / (algorithm + '-lora.yaml')).read_text())
    validate_algorithm(config, algorithm)
    return config


def apply_parameters(config, parameters):
    for name, value in parameters.items():
        if name == 'variant':
            if value not in VARIANTS:
                raise ValueError('Unknown variant: ' + str(value))
            rs, scaling = VARIANTS[value]
            set_value(config, 'llm.adapter.args.0.use_rslora', rs)
            set_value(config, 'llm.adapter.args.0.scale_alpha_by_client_num', scaling)
        elif name == 'warmup_steps':
            continue  # Apply after rounds/local_steps, independent of YAML key order.
        elif name in PARAMETERS:
            set_value(config, PARAMETERS[name], value)
        else:
            raise ValueError('Unknown experiment parameter: ' + name)
    if 'warmup_steps' in parameters:
        value = parameters['warmup_steps']
        if type(value) is not int or value < 0:
            raise ValueError('warmup_steps must be a nonnegative integer')
        config['train']['scheduler'] = ({'type': 'warmup_step',
            'warmup_steps': value, 'total_steps': config['federate']['total_round_num'] *
            config['train']['local_update_steps']} if value else {'type': ''})
    return config


def validate_algorithm(config, algorithm):
    if algorithm not in ALGORITHMS:
        raise ValueError('Unknown algorithm: ' + str(algorithm))
    fed = config['federate']
    expected_method = {'fedex': 'fedex_lora', 'flora': 'flora'}.get(algorithm, 'FedAvg')
    if str(fed.get('method', 'FedAvg')).lower() != expected_method.lower():
        raise ValueError('Algorithm/method mismatch')
    if bool(fed.get('freeze_A', False)) != (algorithm == 'ffa'):
        raise ValueError('FFA freeze_A policy changed')
    if config['personalization']['local_param'] != (['lora_B'] if algorithm == 'fedsa' else []):
        raise ValueError('Algorithm/local B policy changed')
    adapter = config['llm']['adapter']['args'][0]
    if adapter.get('scale_alpha_by_client_num') and not adapter.get('use_rslora'):
        raise ValueError('client scaling requires RS-LoRA')
    lr = float(config['train']['optimizer']['lr'])
    if type(adapter['r']) is not int or adapter['r'] <= 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError('rank and learning rate must be positive')


@lru_cache(maxsize=8)
def _catalog(path, mtime, size):
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict) or value.get('schema_version', 1) != 1:
        raise ValueError('Unsupported experiment catalog')
    if not isinstance(value.get('experiments'), dict):
        raise ValueError('Catalog must contain an experiments mapping')
    return value


def load_catalog(path=CATALOG):
    path = Path(path)
    stat = path.stat()
    return copy.deepcopy(_catalog(str(path.resolve()), stat.st_mtime_ns, stat.st_size))


def render_experiment(name, catalog_path=CATALOG):
    catalog = load_catalog(catalog_path)
    if name not in catalog['experiments']:
        raise ValueError('Unknown experiment: ' + name)
    entry = catalog['experiments'][name]
    allowed = {'algorithm', 'parameters', 'overrides', 'remove', 'source_sha256', 'source_kind'}
    if set(entry) - allowed:
        raise ValueError('Unknown experiment fields: ' + str(set(entry) - allowed))
    config = load_template(entry['algorithm'])
    apply_parameters(config, catalog.get('defaults', {}))
    apply_parameters(config, entry.get('parameters', {}))
    for path, value in entry.get('overrides', {}).items():
        set_value(config, path, portable(value, expand=True))
    for path in entry.get('remove', []):
        remove_value(config, path)
    validate_algorithm(config, entry['algorithm'])
    return config


def read_configuration(path):
    """Load a YAML mapping or resolve an archived name from the catalog."""
    path = Path(path)
    if path.is_file():
        value = yaml.safe_load(path.read_text())
        if not isinstance(value, dict):
            raise ValueError('Configuration must be a mapping: ' + str(path))
        return value
    allowed_parent = (path.parts[-4:-1] == ('scripts', 'experiments', 'configs') or
                      path.parts[-4:-1] == ('federatedscope', 'llm', 'yamls'))
    if path.suffix != '.yaml' or not allowed_parent:
        raise ValueError('Missing configuration: ' + str(path))
    return render_experiment(path.stem)


def materialize_configuration(source, destination):
    """A legacy child still needs a real --cfg file; keep it in its own run."""
    source, destination = Path(source), Path(destination)
    if source.is_file():
        return source
    config = read_configuration(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if read_configuration(destination) != config:
            raise FileExistsError('Refusing a different existing launch configuration')
        return destination
    with destination.open('x') as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    return destination
