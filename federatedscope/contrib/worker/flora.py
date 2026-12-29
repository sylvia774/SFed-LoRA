"""FederatedScope workers for the official synchronous FLoRA flow."""

import copy

from federatedscope.contrib.flora import (
    discard_local_lora,
    get_active_lora_scalings,
    make_client_lora_config,
    merge_stacked_lora,
    reset_client_lora,
    scale_lora_a_in_state,
    split_lora_state,
    stack_lora_updates,
)
from federatedscope.core.workers import Client, Server
from federatedscope.register import register_worker


def _validate_flora_config(cfg):
    if cfg.federate.mode != "standalone":
        raise ValueError("FLoRA currently requires standalone mode")
    if not cfg.federate.share_local_model:
        raise ValueError("FLoRA requires federate.share_local_model=True")
    if cfg.federate.online_aggr or cfg.asyn.use:
        raise ValueError("FLoRA requires synchronous offline aggregation")
    if cfg.federate.process_num != 1:
        raise ValueError("FLoRA shared-model execution requires process_num=1")
    if cfg.federate.use_ss:
        raise ValueError("FLoRA does not support secret sharing")
    if cfg.federate.sample_client_num != cfg.federate.client_num:
        raise ValueError("Official FLoRA requires full client participation")
    if cfg.model.model_num_per_trainer != 1:
        raise ValueError("FLoRA currently supports one model per trainer")
    if list(cfg.personalization.local_param):
        raise ValueError("FLoRA requires personalization.local_param=[]")
    if not cfg.llm.adapter.use:
        raise ValueError("FLoRA requires a PEFT LoRA adapter")
    adapter_args = dict(cfg.llm.adapter.args[0])
    if adapter_args.get("adapter_package", "peft") != "peft" or \
            adapter_args.get("adapter_method", "lora").lower() != "lora":
        raise ValueError("FLoRA requires the PEFT LoRA adapter")
    if cfg.quantization.method not in ["none", ""]:
        raise ValueError("FLoRA currently requires quantization.method=none")
    if cfg.federate.restore_from:
        raise ValueError("FLoRA restore_from is not supported yet")


class FloraClient(Client):
    """Reset a fresh local adapter and upload scale-absorbed LoRA factors."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._cfg is None:
            return
        base_cfg = getattr(self.model, "_flora_adapter_config", None)
        if base_cfg is None:
            raise ValueError("The FLoRA server did not expose a LoRA config")
        self._flora_adapter_config = make_client_lora_config(
            base_cfg,
            self._cfg.llm.adapter.args[0],
            self._cfg.federate.client_num,
        )

    def callback_funcs_for_model_para(self, message):
        # Restore the broadcast global classifier before PEFT wraps it in
        # modules_to_save; this prevents sequential leakage in shared mode.
        reset_client_lora(self.model, message.content,
                          self._flora_adapter_config,
                          adapter_dtype=self._cfg.llm.precision.adapter_dtype)

        original_get_model_para = self.trainer.get_model_para

        def get_scale_absorbed_model_para():
            state = original_get_model_para()
            scalings = get_active_lora_scalings(self.model)
            return scale_lora_a_in_state(state, scalings)

        self.trainer.get_model_para = get_scale_absorbed_model_para
        try:
            return super().callback_funcs_for_model_para(message)
        finally:
            self.trainer.get_model_para = original_get_model_para
            if not self._cfg.llm.deepspeed.use:
                # FLoRA replaces this adapter on the next client update. Fit-end
                # hooks already saved scheduler progress; do not retain obsolete
                # adapter parameters/gradients through the optimizer or scheduler.
                self.trainer.ctx.optimizer = None
                self.trainer.ctx.scheduler = None


class FloraServer(Server):
    """Stack client LoRA factors, merge their delta, and FedAvg the rest."""

    def __init__(self, *args, **kwargs):
        cfg = kwargs.get("config")
        if cfg is None and len(args) >= 3:
            cfg = args[2]
        if cfg is not None:
            _validate_flora_config(cfg)
        super().__init__(*args, **kwargs)
        if cfg is None:
            return

        peft_configs = getattr(self.model.model, "peft_config", {})
        if "default" not in peft_configs:
            raise ValueError("FLoRA requires an active default LoRA adapter")
        self._flora_adapter_config = copy.deepcopy(peft_configs["default"])
        self.model._flora_adapter_config = copy.deepcopy(
            self._flora_adapter_config)

        # The server keeps the canonical model as dense W0 between rounds.
        discard_local_lora(self.model)

        # AdapterModel.save_model persists the full merged W0, unlike its
        # trainable-only state_dict used for communication.
        for aggregator in self.aggregators:
            aggregator.save_model = self.model.save_model

    def _perform_federated_aggregation(self):
        train_msg_buffer = self.msg_buffer["train"][self.state]
        msg_list = list(train_msg_buffer.values())
        for state, client_id, content in self.staled_msg_buffer:
            del state, client_id
            msg_list.append(content)

        self._monitor.calc_model_metric(self.model.state_dict(),
                                        msg_list,
                                        rnd=self.state)

        # Clients already absorbed PEFT's alpha/r (or alpha/sqrt(r)) into A.
        unit_scalings = []
        for _, state_dict in msg_list:
            pairs, _ = split_lora_state(state_dict)
            unit_scalings.append({stem: 1.0 for stem in pairs})

        stacked_state, non_lora_feedback, total_rank = stack_lora_updates(
            msg_list,
            unit_scalings,
            ignore_weight=self._cfg.federate.ignore_weight,
        )

        agg_info = {
            "client_feedback": non_lora_feedback,
            "recover_fun": self.recover_fun,
            "staleness": [(client_id, 0) for client_id in train_msg_buffer],
        }
        averaged_non_lora = self.aggregator.aggregate(agg_info)
        self.model.load_state_dict(averaged_non_lora, strict=False)
        merge_stacked_lora(
            self.model,
            stacked_state,
            total_rank,
            self._flora_adapter_config,
        )
        return len(msg_list)


def call_flora_worker(method):
    if method == "flora":
        return {"client": FloraClient, "server": FloraServer}
    return None


register_worker("flora", call_flora_worker)
