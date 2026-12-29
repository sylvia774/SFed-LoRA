# Modified for SFed-LoRA from the FederatedScope implementation.
import torch
import logging
import math
from collections import defaultdict
try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
except:
    deepspeed = None
    DeepSpeedEngine = None
from federatedscope.register import register_trainer
from federatedscope.core.trainers import GeneralTorchTrainer
from federatedscope.core.trainers.context import CtxVar
from federatedscope.core.trainers.enums import MODE, LIFECYCLE
from federatedscope.core.monitors.monitor import Monitor
from federatedscope.core.auxiliaries.optimizer_builder import get_optimizer
from federatedscope.core.auxiliaries.scheduler_builder import get_scheduler
from federatedscope.llm.model.adapter_builder import AdapterModel
from federatedscope.llm.dataset.llm_dataset import DefaultToken   # added by me, for gsm8k evaluation
from federatedscope.llm.misc.fschat import FSChatBot_My   # added by me, for gsm8k evaluation
from federatedscope.llm.eval.eval_for_gsm8k.eval import *   # added by me, for gsm8k evaluation
from federatedscope.llm.dataset.llm_dataset import PROMPT_DICT   # added by me, for gsm8k evaluation
from federatedscope.llm.trainer.activation_collector import activation_collector
from federatedscope.llm.model.precision import (
    get_precision_name,
    resolve_precision_dtype,
)

logger = logging.getLogger(__name__)

GRADIENT_METRIC_NAMES = (
    'grad_mean_tensor_l2',
    'grad_global_l2',
    'grad_rms_per_scalar',
)


def compute_lora_gradient_metrics(named_parameters):
    """Compute three FP32 aggregate metrics over trainable LoRA gradients."""
    tensor_norms = []
    scalar_count = 0
    for name, parameter in named_parameters:
        if 'lora_' not in name or not parameter.requires_grad or \
                parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        tensor_norms.append(
            torch.linalg.vector_norm(gradient, ord=2, dtype=torch.float32))
        scalar_count += gradient.numel()

    if not tensor_norms:
        logger.warning('No trainable LoRA gradients were available for '
                       'gradient metric collection.')
        return {name: float('nan') for name in GRADIENT_METRIC_NAMES}

    norms = torch.stack(tensor_norms)
    global_l2 = torch.linalg.vector_norm(norms, ord=2)
    values = torch.stack((
        norms.mean(),
        global_l2,
        global_l2 / math.sqrt(scalar_count),
    )).detach().cpu().tolist()
    return dict(zip(GRADIENT_METRIC_NAMES, values))


def record_lora_gradient_metrics(ctx):
    adapter_dtype = get_precision_name(ctx.cfg, 'adapter_dtype')
    if adapter_dtype == 'fp32':
        invalid = [
            name for name, parameter in ctx.model.named_parameters()
            if 'lora_' in name and parameter.requires_grad
            and parameter.grad is not None
            and parameter.grad.dtype is not torch.float32
        ]
        if invalid:
            raise RuntimeError(
                "FP32 LoRA gradients were requested, but non-FP32 gradients "
                f"were found for: {invalid[:3]}")

    metrics = compute_lora_gradient_metrics(ctx.model.named_parameters())
    if not hasattr(ctx, 'grad_metric_history'):
        ctx.grad_metric_history = defaultdict(list)
    for name, value in metrics.items():
        ctx.grad_metric_history[name].append(value)

    client_id = ctx.monitor.monitored_object.ID \
        if hasattr(ctx.monitor, 'monitored_object') and \
        hasattr(ctx.monitor.monitored_object, 'ID') else 'unknown'
    current_epoch = ctx.cur_epoch_i if hasattr(ctx, 'cur_epoch_i') else 0
    current_batch = ctx.cur_batch_i if hasattr(ctx, 'cur_batch_i') else 0
    logger.info(
        f"Client #{client_id}, Epoch {current_epoch}, Batch {current_batch}, "
        f"LoRA gradient metrics: "
        f"grad_mean_tensor_l2={metrics['grad_mean_tensor_l2']:.6g}, "
        f"grad_global_l2={metrics['grad_global_l2']:.6g}, "
        f"grad_rms_per_scalar={metrics['grad_rms_per_scalar']:.6g}")
    return metrics


def is_gsm8k_dataset(cfg):
    dataset_name = cfg.data.type.split('@', 1)[0]
    return dataset_name.lower() == 'gsm8k'


def save_qa_results(qa_results, ctx, save_dir=None, round=None):
    """
    保存问答结果到JSON文件
    
    Args:
        qa_results: 问答结果列表
        ctx: 训练上下文
        save_dir: 保存目录，如果为None则使用实验输出目录
        round: 当前轮次（可选，优先使用）
    """
    import json
    import os
    # from datetime import datetime  # 不再需要时间戳

    # 优先使用 round 参数
    if round is not None:
        current_round = round
    else:
        # 优先用 monitored_object.state
        current_round = getattr(getattr(ctx.monitor, 'monitored_object', None), 'state', None)
        if current_round is None:
            if hasattr(ctx, 'monitor') and hasattr(ctx.monitor, 'round'):
                current_round = ctx.monitor.round
            elif hasattr(ctx, 'cur_round_i'):
                current_round = ctx.cur_round_i
            elif hasattr(ctx, 'round'):
                current_round = ctx.round
            elif hasattr(ctx, 'state'):
                current_round = ctx.state
            else:
                current_round = 0

    client_id = getattr(ctx.monitor.monitored_object, 'ID', 'unknown') if hasattr(ctx.monitor, 'monitored_object') else 'unknown'
    
    # 创建保存目录
    if save_dir is None:
        # 使用实验输出目录而不是模型保存目录
        save_dir = ctx.cfg.outdir if hasattr(ctx.cfg, 'outdir') else '.'
    qa_save_dir = os.path.join(save_dir, 'qa_results')
    os.makedirs(qa_save_dir, exist_ok=True)
    
    # 保存文件名（去除时间戳，只保留轮数和客户端id）
    qa_filename = f"qa_results_round_{current_round}_client_{client_id}.json"
    qa_filepath = os.path.join(qa_save_dir, qa_filename)
    
    # 保存详细结果
    qa_summary = {
        'round': current_round,
        'client_id': client_id,
        # 'timestamp': timestamp,  # 不再保存时间戳
        'total_questions': len(qa_results),
        'correct_answers': sum(1 for qa in qa_results if qa['is_correct']),
        'accuracy': float(sum(1 for qa in qa_results if qa['is_correct'])) / len(qa_results) if qa_results else 0.0,
        'qa_details': qa_results
    }
    
    with open(qa_filepath, 'w', encoding='utf-8') as f:
        json.dump(qa_summary, f, ensure_ascii=False, indent=2)
    
    logger.info(f"QA results saved to: {qa_filepath}")
    return qa_filepath


class LLMTrainer(GeneralTorchTrainer):
    def _hook_on_fit_start_numerical_precision(self, ctx):
        base_dtype_name = get_precision_name(self.cfg, 'base_dtype')
        if base_dtype_name == 'bf16' and self.cfg.use_gpu and \
                torch.cuda.is_available() and \
                not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "BF16 LLM precision was requested, but the CUDA device does "
                "not report BF16 support.")
        if base_dtype_name == 'auto' and self.cfg.train.is_enable_half:
            if not ctx.cfg.llm.deepspeed.use:
                ctx.model = ctx.model.half()

    def _hook_on_fit_start_init(self, ctx):
        if ctx.cfg.llm.deepspeed.use:
            # Enable deepspeed
            # TODO: save ctx.optimizer and ctx.scheduler
            # TODO: should clients share the same `ctx.model_engine`?
            assert deepspeed is not None, "Please install deepspeed."
            if not hasattr(ctx, 'model_engine'):
                ctx.model_engine, ctx.optimizer, _, ctx.scheduler = \
                    deepspeed.initialize(
                        config=ctx.cfg.llm.deepspeed.ds_config,
                        model=ctx.model,
                        model_parameters=filter(lambda p: p.requires_grad,
                                                ctx.model.parameters()),
                    )
            # Enable all cards from 0
            ctx.device = ctx.model_engine.local_rank
            if ctx.cfg.train.is_enable_half:
                ctx.fp16 = ctx.model_engine.fp16_enabled()
        else:
            # prepare model and optimizer
            ctx.model.to(ctx.device)
            if ctx.cur_mode in [MODE.TRAIN, MODE.FINETUNE]:
                # Initialize optimizer here to avoid the reuse of optimizers
                # across different routines
                ctx.optimizer = get_optimizer(
                    filter(lambda parameter: parameter.requires_grad,
                           ctx.model.parameters()),
                    **ctx.cfg[ctx.cur_mode].optimizer)
                ctx.scheduler = get_scheduler(
                    ctx.optimizer, **ctx.cfg[ctx.cur_mode].scheduler)

        # prepare statistics
        ctx.loss_batch_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.loss_regular_total = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.num_samples = CtxVar(0, LIFECYCLE.ROUTINE)
        ctx.completion_nll_sum = CtxVar(0., LIFECYCLE.ROUTINE)
        ctx.completion_token_count = CtxVar(0, LIFECYCLE.ROUTINE)
        ctx.ys_true = CtxVar([], LIFECYCLE.ROUTINE)
        ctx.ys_prob = CtxVar([], LIFECYCLE.ROUTINE)
        
        # added by me, for gsm8k evaluation
        if not hasattr(ctx, 'val_loader_copy'):
            ctx.val_loader_copy = ctx.val_loader
        
        ctx.grad_metric_history = defaultdict(list)

    def _hook_on_batch_forward(self, ctx):
        input_ids = ctx.data_batch['input_ids'].to(ctx.device)
        labels = ctx.data_batch['labels'].to(ctx.device)
        attention_mask = ctx.data_batch['attention_mask'].to(ctx.device)

        if ctx.cfg.llm.deepspeed.use:
            outputs = ctx.model_engine(input_ids=input_ids,
                                       labels=labels,
                                       attention_mask=attention_mask)
        else:
            base_dtype = resolve_precision_dtype(
                get_precision_name(ctx.cfg, 'base_dtype'))
            device = str(ctx.device)
            use_cuda_autocast = base_dtype in {
                torch.float16, torch.bfloat16
            } and torch.cuda.is_available() and device != 'cpu'
            with torch.autocast(device_type='cuda',
                                dtype=base_dtype or torch.float16,
                                enabled=use_cuda_autocast):
                outputs = ctx.model(input_ids=input_ids,
                                    labels=labels,
                                    attention_mask=attention_mask)

        logits = outputs.logits
        loss = outputs.loss
        # Hugging Face causal LM loss predicts labels[..., 1:] from the
        # preceding tokens. Only non-ignored shifted labels contribute to the
        # completion-token NLL and perplexity.
        ctx.completion_token_count_batch = int(
            labels[..., 1:].ne(DefaultToken.IGNORE_INDEX.value).sum().item())
        if ctx.completion_token_count_batch == 0:
            ctx.skip_this_batch = CtxVar(True, LIFECYCLE.BATCH)
            logger.warning('Skip the batch because it contains no valid '
                           'completion tokens after the causal shift.')
        elif torch.isnan(loss):
            ctx.skip_this_batch = CtxVar(True, LIFECYCLE.BATCH)
            logger.warning('Skip the batch due to the loss is NaN, '
                           'it may be caused by exceeding the precision or '
                           'invalid labels.')
        else:
            ctx.skip_this_batch = CtxVar(False, LIFECYCLE.BATCH)

        ctx.y_true = CtxVar(labels, LIFECYCLE.BATCH)
        ctx.y_prob = CtxVar(logits, LIFECYCLE.BATCH)

        ctx.loss_batch = CtxVar(loss, LIFECYCLE.BATCH)
        ctx.batch_size = CtxVar(len(labels), LIFECYCLE.BATCH)

    def _hook_on_batch_backward(self, ctx):
        if ctx.skip_this_batch:
            return

        if ctx.cfg.llm.deepspeed.use:
            ctx.model_engine.backward(ctx.loss_task)
            record_lora_gradient_metrics(ctx)
            ctx.model_engine.step()
        else:
            ctx.optimizer.zero_grad()
            ctx.loss_task.backward()
            record_lora_gradient_metrics(ctx)
            if ctx.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(ctx.model.parameters(),
                                               ctx.grad_clip)
            ctx.optimizer.step()
        if ctx.scheduler is not None:
            ctx.scheduler.step()

    def _hook_on_batch_end(self, ctx):
        if ctx.skip_this_batch:
            if ctx.cfg.llm.retry_on_nan_loss:
                # Retry with new data in train and finetune
                if ctx.cur_mode == MODE.TRAIN:
                    self._run_batch(self.hooks_in_train, run_step=1)
                elif ctx.cur_mode == MODE.FINETUNE:
                    self._run_batch(self.hooks_in_ft, run_step=1)
            return

        ctx.num_samples += ctx.batch_size
        ctx.loss_batch_total += ctx.loss_batch.item() * ctx.batch_size
        ctx.completion_nll_sum += (
            ctx.loss_batch.item() * ctx.completion_token_count_batch)
        ctx.completion_token_count += ctx.completion_token_count_batch
        ctx.loss_regular_total += float(ctx.get("loss_regular", 0.))

        # ====== activation统计 patch begin ======
        if len(activation_collector) > 0:
            act_mean, act_var = activation_collector[-1]
            client_id = ctx.monitor.monitored_object.ID if hasattr(ctx.monitor, 'monitored_object') and hasattr(ctx.monitor.monitored_object, 'ID') else 'unknown'
            current_epoch = ctx.cur_epoch_i if hasattr(ctx, 'cur_epoch_i') else 0
            current_batch = ctx.cur_batch_i if hasattr(ctx, 'cur_batch_i') else 0
            step_info = f"Epoch {current_epoch}, Batch {current_batch}"
            logger.info(f"Client #{client_id}, {step_info}, LoRA activation mean: {act_mean:.6f}, var: {act_var:.6f}")
        # ====== activation统计 patch end ======

    def _hook_on_fit_end(self, ctx):
        avg_loss = 0 if float(
            ctx.num_samples) == 0 else ctx.loss_batch_total / float(
                ctx.num_samples)
        eval_results = {
                f'{ctx.cur_split}_loss': ctx.loss_batch_total,
                f'{ctx.cur_split}_total': ctx.num_samples,
                f'{ctx.cur_split}_avg_loss': avg_loss,
        }
        completion_token_count = int(
            getattr(ctx, 'completion_token_count', 0))
        completion_nll_sum = float(getattr(ctx, 'completion_nll_sum', 0.0))
        if completion_token_count > 0:
            completion_avg_nll = (
                completion_nll_sum / completion_token_count)
            eval_results.update({
                f'{ctx.cur_split}_completion_nll_sum': completion_nll_sum,
                f'{ctx.cur_split}_completion_token_count':
                    completion_token_count,
                f'{ctx.cur_split}_completion_avg_nll': completion_avg_nll,
            })
        if ctx.cur_mode == MODE.TRAIN and \
                hasattr(ctx, 'grad_metric_history'):
            round_metrics = {}
            for name in GRADIENT_METRIC_NAMES:
                values = ctx.grad_metric_history.get(name, [])
                if values:
                    round_metrics[name] = sum(values) / len(values)
                    eval_results[f'{ctx.cur_split}_{name}'] = \
                        round_metrics[name]
            if 'grad_mean_tensor_l2' in round_metrics:
                eval_results[f'{ctx.cur_split}_grad_norm_mean'] = \
                    round_metrics['grad_mean_tensor_l2']
        # ====== activation统计 patch begin ======
        if ctx.cur_mode == MODE.TRAIN and len(activation_collector) > 0:
            batch_means = [x[0] for x in activation_collector]
            batch_vars = [x[1] for x in activation_collector]
            round_mean = sum(batch_means) / len(batch_means)
            round_var = sum(batch_vars) / len(batch_vars)
            client_id = ctx.monitor.monitored_object.ID if hasattr(ctx.monitor, 'monitored_object') and hasattr(ctx.monitor.monitored_object, 'ID') else 'unknown'
            current_round = getattr(ctx, 'cur_round_i', 0)
            logger.info(f"Client #{client_id}, Round {current_round}, train_activation_mean: {round_mean:.6f}, train_activation_var: {round_var:.6f}")
            # 不再写入eval_results.raw
            activation_collector.clear()
        # ====== activation统计 patch end ======
        
        # added by me, evaluating on GSM8K dataset
        if ctx.cur_mode == MODE.TEST and is_gsm8k_dataset(ctx.cfg):
            fschatbot = FSChatBot_My(ctx.model.cpu(), ctx.cfg)
            answers = []
            # 保存每次问答的详细结果
            qa_results = []
            
            for batch in ctx.val_loader_copy:
                for instruction, _, output in zip(batch['instruction'], batch['input'], batch['output']):
                    input_text = build_prompt(instruction, N_SHOT, COT_FLAG)
                    generate_kwargs = dict(max_new_tokens=256, top_p=0.95, temperature=0.8)
                    model_completion = fschatbot.generate(input_text, generate_kwargs)
                    model_answer = clean_answer(model_completion)
                    is_cor = is_correct(model_answer, output)
                    answers.append(is_cor)
                    
                    # 保存每次问答的详细结果
                    qa_detail = {
                        'question': instruction,
                        'expected_answer': extract_answer_from_output(output),
                        'model_answer': model_answer,
                        'model_completion': model_completion,
                        'is_correct': is_cor
                    }
                    qa_results.append(qa_detail)
                    
                    print(f'Question: {instruction}\n\n'
                          f'Answers: {extract_answer_from_output(output)}\n\n'
                          f'Model Answers: {model_answer}\n\n'
                          f'Model Completion: {model_completion}\n\n'
                          f'Is correct: {is_cor}\n\n')

                    print(f'Num of total question: {len(answers)}, '
                          f'correct num: {sum(answers)}, '
                          f'correct rate: {float(sum(answers))/len(answers)}.')
            
            # 保存问答结果到文件
            current_round = getattr(ctx, 'cur_round_i', None)
            save_qa_results(qa_results, ctx, round=current_round)
            
            eval_results[f'{ctx.cur_split}_acc'] = float(sum(answers))/len(answers)

        if ctx.cur_mode == MODE.TEST:
            import math
            metrics = getattr(ctx.cfg.eval, 'metrics', [])
            if 'ppl' in metrics or 'perplexity' in metrics:
                if completion_token_count <= 0:
                    raise ValueError(
                        f"Cannot compute {ctx.cur_split} completion PPL: the "
                        "split contains no valid completion tokens after the "
                        "causal shift.")
                eval_results[f'{ctx.cur_split}_ppl'] = math.exp(
                    completion_avg_nll)

        setattr(ctx, 'eval_metrics', eval_results)
                
        # TODO: make this as a hook function
        # Move trainable part to `cpu`, which can save memory but cost time
        if ctx.cfg.llm.adapter.mv_to_cpu:
            for p in ctx.model.parameters():
                if p.requires_grad:
                    p.data = p.to('cpu')
                    if p.grad is not None:
                        p.grad.data = p.grad.to('cpu')

    def _hook_on_batch_forward_flop_count(self, ctx):
        """
        The monitoring hook to calculate the flops during the fl course

        Note:
          For customized cases that the forward process is not only \
          based on ctx.model, please override this function (inheritance \
          case) or replace this hook (plug-in case)

          The modified attributes and according operations are shown below:
            ==================================  ===========================
            Attribute                           Operation
            ==================================  ===========================
            ``ctx.monitor``                     Track average flops
            ==================================  ===========================
        """

        # The process may occupy a large amount of video memory
        # if the garbage collection is not triggered in time
        # when there is plenty of video memory left. Set
        # `eval.count_flops = False` to avoid this.
        if not isinstance(ctx.monitor, Monitor):
            logger.warning(
                f"The trainer {type(self)} does contain a valid monitor, "
                f"this may be caused by initializing trainer subclasses "
                f"without passing a valid monitor instance."
                f"Please check whether this is you want.")
            return

        if self.cfg.eval.count_flops and ctx.monitor.flops_per_sample == 0:
            # calculate the flops_per_sample
            try:
                input_ids = ctx.data_batch['input_ids'].to(ctx.device)
                labels = ctx.data_batch['labels'].to(ctx.device)
                attention_mask = ctx.data_batch['attention_mask'].to(
                    ctx.device)
                from fvcore.nn import FlopCountAnalysis
                if isinstance(ctx.model, AdapterModel):
                    flops_one_batch = FlopCountAnalysis(
                        ctx.model.model,
                        inputs=(input_ids, attention_mask)).total()
                else:
                    flops_one_batch = FlopCountAnalysis(
                        ctx.model, inputs=(input_ids, attention_mask)).total()
                ctx.monitor.track_avg_flops(flops_one_batch, ctx.batch_size)
            except Exception as e:
                logger.warning("When using count flops functions, torch's "
                               "garbage collection mechanism may not be "
                               "timely resulting in OOM, please set "
                               "`cfg.eval.count_flops` to `False` "
                               "to avoid error or warning like this.")
                logger.error(e)
                # Raise warning at the first failure
                logger.warning(
                    "current flop count implementation is for general LLM "
                    "trainer case: "
                    "1) ctx.data_batch contains [input_ids, labels, "
                    "attn_mask]; and 2) the ctx.model takes first two "
                    "arguments should be and attention_mask. "
                    "If ctx.model is an adapter model, the model in 2) has "
                    "been replaced by ctx.model.model. "
                    "Please check the forward format or implement your own "
                    "flop_count function")
                ctx.monitor.flops_per_sample = -1

        # by default, we assume the data has the same input shape,
        # thus simply multiply the flops to avoid redundant forward
        ctx.monitor.total_flops += ctx.monitor.flops_per_sample * \
            ctx.batch_size


def call_llm_trainer(trainer_type):
    if trainer_type == 'llmtrainer':
        trainer_builder = LLMTrainer
        return trainer_builder


register_trainer('llmtrainer', call_llm_trainer)
