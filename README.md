# SFed-LoRA

Implementation of **SFed-LoRA: A Client-Size and Rank-Aware Scaling Law for the Stability of Linear Federated Low-Rank Adaptation** [Findings of AAMAS 2027].

Jiayu Huang, Xiaohu Wu, Guanyu Gao, Shen Wang, Tiantian He, and Qicheng Lao

## Installation

To set up SFed-LoRA with Python 3.10 and PyTorch 2.1.0, run the following commands from the repository root.

```bash
conda create -n sfed-lora python=3.10
conda activate sfed-lora
pip install torch==2.1.0
pip install -e '.[llm]'
```

## Training

### Training with a YAML configuration

```bash
python federatedscope/main.py --cfg federatedscope/llm/yamls/fedsa-lora.yaml
```

### Training with predefined experiments

```bash
# Compare different scaling methods under the same training settings.
for exp in fedsa-lora fedsa-rslora fedsa-sfed; do
    python scripts/run_experiment.py --experiment "$exp" --rank 8 --clients 10 --gpu 0 --online
done
```

## Acknowledgements

We thank the authors of [FedSA-LoRA](https://github.com/Pengxin-Guo/FedSA-LoRA) and [FederatedScope-LLM](https://github.com/alibaba/FederatedScope/tree/llm) for sharing their code, which we adapted for SFed-LoRA.
