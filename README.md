# ft-mpac

## Overview

QLoRA fine-tuning of [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) to answer physical activity behaviour change questions in line with the Multi-Process Action Control (M-PAC) framework.

**Model:** [ahals42/ft-mpac-qwen3.5-4b-qlora](https://huggingface.co/ahals42/ft-mpac-qwen3.5-4b-qlora)

## File structure

```
ft-mpac/
├── configs/
│   └── lora_config.yaml       # Model ID, LoRA layers, training settings, paths, Hub ID
├── data/
│   ├── train.jsonl            # 2,677 training conversations
│   ├── val.jsonl              # 300 validation conversations
│   ├── test.jsonl             # 500 held-out test conversations
│   └── categories.jsonl       # Labels for every row: category, process, construct, turns
├── src/
│   ├── train.py               # QLoRA training, pushes the adapter to the Hub
│   ├── plot_loss.py           # Training vs validation loss figure and log
│   ├── evaluation.py          # ROUGE and BERTScore on the test set
│   ├── stats.py               # 95% CIs and paired test, fine-tuned vs base
│   └── inference.py           # Load the base model + adapter and chat with it
├── tests/                     # Data format and code tests
├── requirements.txt           # Dependencies
└── pytest.ini                 # Lets tests import src/
```

## Train

On Google Colab, select a **T4 GPU** runtime and add `HF_TOKEN` (Hugging Face write token) and `GH_TOKEN` (GitHub read token) to Colab Secrets. Then run one line per cell:

```python
from google.colab import userdata
token = userdata.get("GH_TOKEN")
!git clone https://{token}@github.com/ahals42/ft-mpac.git
%cd ft-mpac
!pip install -r requirements.txt
!pytest                              # data and code checks
!python src/train.py --max_steps 5   # smoke test
!python src/train.py                 # train and push the adapter to the Hub
!python src/plot_loss.py             # loss figure and full training log
```

Settings are in `configs/lora_config.yaml`. `plot_loss.py` saves `outputs/loss_curve.png` (training vs validation loss) and `outputs/training_log.json` (every logged step); download `outputs/` before the session ends.

## Evaluate

```python
!python src/evaluation.py            # score the fine-tuned model on the test set
!python src/evaluation.py --base     # score the base model
!python src/stats.py                 # 95% CIs and paired test, fine-tuned vs base
```

Each run saves every test question with the gold reply, the model's reply and its scores (ROUGE-1, ROUGE-2, ROUGE-L, BERTScore F1) to `outputs/eval_<model>.jsonl`, and the averages to `outputs/eval_<model>_summary.json`. `stats.py` adds 95% bootstrap confidence intervals and a paired Wilcoxon test to `outputs/stats.json`.

## Run

```python
!python src/inference.py             # chat with the model (type quit to stop)
```

Loads the base model and the trained adapter from the Hub.
