"""FederatedScope workers for exact synchronous FedEx-LoRA."""

from federatedscope.contrib.fedex_lora import (
    aggregate_fedex_updates,
    apply_fedex_update,
)
from federatedscope.contrib.flora import get_active_lora_scalings
from federatedscope.core.workers import Client, Server
from federatedscope.register import register_worker


def _validate_fedex_lora_config(cfg):
    """Reject execution modes that cannot preserve FedEx-LoRA state exactly."""
    if cfg.federate.mode != "standalone":
        raise ValueError("FedEx-LoRA currently requires standalone mode")
    if not cfg.federate.share_local_model:
        raise ValueError(
            "FedEx-LoRA requires federate.share_local_model=True")
    if cfg.federate.online_aggr or cfg.asyn.use:
        raise ValueError(
            "FedEx-LoRA requires synchronous offline aggregation")
    if cfg.federate.process_num != 1:
        raise ValueError(
            "FedEx-LoRA shared-model execution requires process_num=1")
    if cfg.federate.use_ss:
        raise ValueError("FedEx-LoRA does not support secret sharing")
    if cfg.federate.sample_client_num != cfg.federate.client_num:
        raise ValueError("FedEx-LoRA v1 requires full client participation")
    if cfg.model.model_num_per_trainer != 1:
        raise ValueError("FedEx-LoRA currently supports one model per trainer")
    if list(cfg.personalization.local_param):
        raise ValueError(
            "FedEx-LoRA requires personalization.local_param=[]")
    if cfg.federate.freeze_A:
        raise ValueError("FedEx-LoRA requires trainable LoRA A and B")
    if not cfg.llm.adapter.use or not cfg.llm.adapter.args:
        raise ValueError("FedEx-LoRA requires a PEFT LoRA adapter")

    adapter_args = dict(cfg.llm.adapter.args[0])
    if adapter_args.get("adapter_package", "peft") != "peft" or \
            adapter_args.get("adapter_method", "lora").lower() != "lora":
        raise ValueError("FedEx-LoRA requires the PEFT LoRA adapter")
    if cfg.quantization.method not in ["none", ""]:
        raise ValueError(
            "FedEx-LoRA currently requires quantization.method=none")
    if cfg.federate.restore_from:
        raise ValueError("FedEx-LoRA restore_from is not supported yet")


class FedExLoraServer(Server):
    """Apply exact FedEx-LoRA residuals and FedAvg all non-LoRA parameters."""

    def __init__(self, *args, **kwargs):
        cfg = kwargs.get("config")
        if cfg is None and len(args) >= 3:
            cfg = args[2]
        if cfg is not None:
            _validate_fedex_lora_config(cfg)
        super().__init__(*args, **kwargs)
        if cfg is None:
            return

        # Validate that the model exposes an active PEFT LoRA adapter. Unlike
        # FLoRA, FedEx-LoRA keeps this exact adapter object for every round.
        get_active_lora_scalings(self.model)

        # AdapterModel.save_model writes the full underlying model state, so
        # checkpoints include residual W0, current A/B, and the classifier.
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

        averaged_lora, residuals, non_lora_feedback = \
            aggregate_fedex_updates(
                msg_list,
                get_active_lora_scalings(self.model),
                ignore_weight=self._cfg.federate.ignore_weight,
            )

        agg_info = {
            "client_feedback": non_lora_feedback,
            "recover_fun": self.recover_fun,
            "staleness": [(client_id, 0) for client_id in train_msg_buffer],
        }
        averaged_non_lora = self.aggregator.aggregate(agg_info)
        self.model.load_state_dict(averaged_non_lora, strict=False)
        apply_fedex_update(self.model, averaged_lora, residuals)
        return len(msg_list)


def call_fedex_lora_worker(method):
    if method == "fedex_lora":
        return {"client": Client, "server": FedExLoraServer}
    return None


register_worker("fedex_lora", call_fedex_lora_worker)
