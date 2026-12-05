# ft-mpac

## Overview

QLoRA fine-tuning of [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) to answer physical activity behaviour change questions in line with the Multi-Process Action Control (M-PAC) framework.

**Model:** [ahals42/ft-mpac-qwen3.5-4b-qlora](https://huggingface.co/ahals42/ft-mpac-qwen3.5-4b-qlora)

## File structure

```
ft-mpac/
├── configs/
│   ├── lora_config.yaml       # Model ID, LoRA layers, training settings, paths, Hub ID
│   └── base_system_prompt.txt # Full M-PAC, style and scope rules for the base model
├── data/
│   ├── train.jsonl            # 2,677 training conversations
│   ├── val.jsonl              # 300 validation conversations
│   ├── test.jsonl             # 500 held-out test conversations
│   └── categories.jsonl       # Labels for every row: category, process, construct, turns
├── src/
│   ├── train.py               # QLoRA training, pushes the adapter to the Hub
│   ├── evaluation.py          # ROUGE and BERTScore on the test set
│   ├── evaluate_frontier.py   # Same test and scoring for Claude Haiku 5.5 and GPT-6 Luna
│   ├── stats.py               # 95% CIs, paired test and BH correction, fine-tuned vs each model
│   └── inference.py           # Load the base model + adapter and chat with it
├── tests/                     # Data format and code tests
├── .env.example               # API key names for evaluate_frontier.py (copy to .env)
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
```

Settings are in `configs/lora_config.yaml`.

## Evaluate

```python
!python src/evaluation.py            # score the fine-tuned model on the test set
!python src/evaluation.py --base     # score the base model with the full system prompt
!python src/stats.py                 # fine-tuned vs every model evaluated so far
```

### Frontier models

`evaluate_frontier.py` scores Claude Haiku 5.5 and GPT-6 Luna on the same test set, with the same system prompt as the base model, a 200-token reply cap and thinking off. Add `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` to Colab Secrets, or copy `.env.example` to `.env` and fill them in when running locally. No GPU is needed.

```python
import os
os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
!python src/evaluate_frontier.py --model claude-haiku-5-5
!python src/evaluate_frontier.py --model gpt-6-luna
```

Each run saves every test question with the gold reply, the model's reply and its scores (ROUGE-1, ROUGE-2, ROUGE-L, BERTScore F1) to `outputs/eval_<model>.jsonl`, and the averages to `outputs/eval_<model>_summary.json`. `stats.py` compares the fine-tuned model with each other model: 95% bootstrap confidence intervals, a paired Wilcoxon test and Benjamini-Hochberg adjusted p-values (over all tests together), saved to `outputs/stats.json`, for all rows, in scope (coaching) vs out of scope, and each category in `data/categories.jsonl`.

The base model gets `configs/base_system_prompt.txt` as its system prompt: the M-PAC, style and scope rules the training data was written to, so it is told everything the fine-tuned model learned.

## Run

```python
!python src/inference.py             # chat with the model (type quit to stop)
```

Loads the base model and the trained adapter from the Hub.
