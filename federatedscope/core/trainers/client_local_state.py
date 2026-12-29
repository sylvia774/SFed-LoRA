import copy

import torch


def canonical_parameter_name(name):
    """Return a stable name across optional ``DataParallel`` wrapping."""
    while name.startswith('module.'):
        name = name[len('module.'):]
    return name


def _clone_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def _qualified_type(instance):
    if instance is None:
        return None
    cls = type(instance)
    return f'{cls.__module__}.{cls.__qualname__}'


class ClientLocalStateStore:
    """CPU-backed state for parameters declared client-local.

    The store deliberately keeps no reference to a model or optimizer. This
    allows all standalone clients to reuse one scratch model on the GPU.
    """

    def __init__(self, local_param_keywords, client_num):
        self.local_param_keywords = tuple(local_param_keywords)
        self.client_num = int(client_num)
        if not self.local_param_keywords:
            raise ValueError('ClientLocalStateStore requires local parameters')
        if self.client_num < 1:
            raise ValueError('client_num must be positive')
        self.client_local_model_states = {}
        self.client_local_optimizer_states = {}
        self.client_scheduler_states = {}

    def _validate_client_id(self, client_id):
        client_id = int(client_id)
        if client_id < 1 or client_id > self.client_num:
            raise ValueError(f'Invalid client ID {client_id}')
        return client_id

    def _is_local(self, name):
        name = canonical_parameter_name(name)
        return any(keyword in name for keyword in self.local_param_keywords)

    def _canonical_state(self, state_dict, local, clone_to_cpu=True):
        selected = {}
        for name, value in state_dict.items():
            canonical_name = canonical_parameter_name(name)
            if self._is_local(canonical_name) != local:
                continue
            if canonical_name in selected:
                raise ValueError(
                    f'Duplicate canonical model state name: {canonical_name}')
            selected[canonical_name] = \
                _clone_to_cpu(value) if clone_to_cpu else value
        return selected

    def local_model_state(self, state_dict):
        state = self._canonical_state(state_dict, local=True)
        if not state:
            raise ValueError(
                'personalization.local_param did not match any model state')
        return state

    def global_model_state(self, state_dict, clone_to_cpu=True):
        return self._canonical_state(state_dict,
                                     local=False,
                                     clone_to_cpu=clone_to_cpu)

    def bind_client(self, client_id, model):
        client_id = self._validate_client_id(client_id)
        current = self.local_model_state(model.state_dict())
        if client_id not in self.client_local_model_states:
            self.client_local_model_states[client_id] = current
        else:
            self._validate_model_state(current,
                                       self.client_local_model_states[client_id])

    @staticmethod
    def _validate_model_state(current, stored):
        if set(current) != set(stored):
            raise ValueError('Stored client-local parameter names do not match')
        for name, current_value in current.items():
            stored_value = stored[name]
            if current_value.shape != stored_value.shape:
                raise ValueError(
                    f'Shape mismatch for client-local parameter {name}')
            if current_value.dtype != stored_value.dtype:
                raise ValueError(
                    f'Dtype mismatch for client-local parameter {name}')

    def capture_model_state(self, client_id, model):
        client_id = self._validate_client_id(client_id)
        state = self.local_model_state(model.state_dict())
        if client_id in self.client_local_model_states:
            self._validate_model_state(self.client_local_model_states[client_id],
                                       state)
        self.client_local_model_states[client_id] = state

    def restore_model_state(self, client_id, model):
        client_id = self._validate_client_id(client_id)
        if client_id not in self.client_local_model_states:
            raise ValueError(f'No local model state for client {client_id}')
        current = self.local_model_state(model.state_dict())
        stored = self.client_local_model_states[client_id]
        self._validate_model_state(current, stored)
        state_by_name = {
            canonical_parameter_name(name): value
            for name, value in model.state_dict().items()
        }
        with torch.no_grad():
            for name, value in stored.items():
                target = state_by_name[name]
                target.copy_(value.to(device=target.device,
                                      dtype=target.dtype))

    @staticmethod
    def _optimizer_parameter_ids(model, optimizer):
        name_by_parameter = {
            parameter: canonical_parameter_name(name)
            for name, parameter in model.named_parameters()
        }
        optimizer_state = optimizer.state_dict()
        id_by_parameter = {}
        for live_group, serialized_group in zip(optimizer.param_groups,
                                                optimizer_state['param_groups']):
            if len(live_group['params']) != len(serialized_group['params']):
                raise ValueError('Optimizer parameter group is inconsistent')
            for parameter, parameter_id in zip(live_group['params'],
                                               serialized_group['params']):
                id_by_parameter[parameter] = parameter_id
        return name_by_parameter, id_by_parameter, optimizer_state

    def capture_training_state(self, client_id, model, optimizer, scheduler):
        client_id = self._validate_client_id(client_id)
        name_by_parameter, _, _ = self._optimizer_parameter_ids(
            model, optimizer)
        state_by_name = {}
        for parameter, parameter_state in optimizer.state.items():
            name = name_by_parameter.get(parameter)
            if name is not None and self._is_local(name):
                state_by_name[name] = _clone_to_cpu(parameter_state)
        self.client_local_optimizer_states[client_id] = {
            'optimizer_type': _qualified_type(optimizer),
            'state_by_name': state_by_name,
        }
        self.client_scheduler_states[client_id] = {
            'scheduler_type': _qualified_type(scheduler),
            'state_dict': None if scheduler is None else
            _clone_to_cpu(scheduler.state_dict()),
        }

    def restore_training_state(self, client_id, model, optimizer, scheduler):
        client_id = self._validate_client_id(client_id)
        stored_optimizer = self.client_local_optimizer_states.get(client_id)
        if stored_optimizer is not None:
            actual_type = _qualified_type(optimizer)
            if stored_optimizer['optimizer_type'] != actual_type:
                raise ValueError(
                    'Stored optimizer type does not match current optimizer '
                    f'type: {stored_optimizer["optimizer_type"]} != '
                    f'{actual_type}')
            name_by_parameter, id_by_parameter, optimizer_state = \
                self._optimizer_parameter_ids(model, optimizer)
            parameter_by_name = {
                name: parameter
                for parameter, name in name_by_parameter.items()
            }
            for name, parameter_state in stored_optimizer[
                    'state_by_name'].items():
                if name not in parameter_by_name:
                    raise ValueError(
                        f'Optimizer state parameter {name} is missing')
                parameter = parameter_by_name[name]
                if parameter not in id_by_parameter:
                    raise ValueError(
                        f'Optimizer does not contain local parameter {name}')
                optimizer_state['state'][id_by_parameter[parameter]] = \
                    _clone_to_cpu(parameter_state)
            optimizer.load_state_dict(optimizer_state)

        stored_scheduler = self.client_scheduler_states.get(client_id)
        if stored_scheduler is not None:
            actual_type = _qualified_type(scheduler)
            if stored_scheduler['scheduler_type'] != actual_type:
                raise ValueError(
                    'Stored scheduler type does not match current scheduler '
                    f'type: {stored_scheduler["scheduler_type"]} != '
                    f'{actual_type}')
            if scheduler is not None:
                scheduler.load_state_dict(
                    copy.deepcopy(stored_scheduler['state_dict']))
                last_lrs = scheduler.get_last_lr()
                if len(last_lrs) != len(optimizer.param_groups):
                    raise ValueError(
                        'Scheduler learning-rate groups do not match the '
                        'current optimizer')
                for parameter_group, learning_rate in zip(
                        optimizer.param_groups, last_lrs):
                    parameter_group['lr'] = learning_rate

    def checkpoint_state(self, include_training_state):
        expected_clients = set(range(1, self.client_num + 1))
        if set(self.client_local_model_states) != expected_clients:
            missing = sorted(expected_clients -
                             set(self.client_local_model_states))
            raise ValueError(
                f'Missing client-local model states for clients {missing}')
        state = {
            'local_state_schema_version': 1,
            'local_param_keywords': list(self.local_param_keywords),
            'local_state_client_num': self.client_num,
            'client_local_model_states':
                _clone_to_cpu(self.client_local_model_states),
        }
        if include_training_state:
            state['client_local_optimizer_states'] = _clone_to_cpu(
                self.client_local_optimizer_states)
            state['client_scheduler_states'] = _clone_to_cpu(
                self.client_scheduler_states)
        return state

    def load_checkpoint_state(self, checkpoint, require_training_state):
        if checkpoint.get('local_state_schema_version') != 1:
            raise ValueError('Unsupported client-local state schema version')
        if tuple(checkpoint.get('local_param_keywords', ())) != \
                self.local_param_keywords:
            raise ValueError(
                'Checkpoint local parameters do not match the current config')
        if checkpoint.get('local_state_client_num') != self.client_num:
            raise ValueError(
                'Checkpoint client count does not match the current config')
        if 'client_local_model_states' not in checkpoint:
            raise ValueError('Checkpoint has no client-local model states')
        expected_clients = set(range(1, self.client_num + 1))
        model_states = checkpoint['client_local_model_states']
        if set(model_states) != expected_clients:
            raise ValueError('Checkpoint client IDs do not match the config')
        if require_training_state and (
                'client_local_optimizer_states' not in checkpoint or
                'client_scheduler_states' not in checkpoint):
            raise ValueError(
                'A resume checkpoint with optimizer and scheduler state is '
                'required')
        self.client_local_model_states = _clone_to_cpu(model_states)
        self.client_local_optimizer_states = _clone_to_cpu(
            checkpoint.get('client_local_optimizer_states', {}))
        self.client_scheduler_states = _clone_to_cpu(
            checkpoint.get('client_scheduler_states', {}))


def build_client_local_state_store(config):
    local_param = list(config.personalization.local_param)
    if not local_param:
        return None
    if config.federate.mode != 'standalone' or \
            config.federate.process_num > 1:
        return None
    if config.llm.deepspeed.use:
        raise ValueError(
            'DeepSpeed is not supported with standalone client-local state')
    return ClientLocalStateStore(local_param, config.federate.client_num)
