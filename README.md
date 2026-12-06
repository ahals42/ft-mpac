# QLoRA Fine-tuned M-PAC Qwen3.5-4B

Open-weight Qwen3.5-4B fine-tuned with QLoRA as a locally deployable alternative to a rule-heavy frontier-API chatbot. It answers physical activity behaviour change questions in line with the Multi-Process Action Control (M-PAC) framework and declines out-of-scope requests (crises, emergencies, medical questions, unrelated tasks). Trained on 3,477 chat examples (system prompt, user and assistant messages, 1 to 5 turns each) modelled on 509 expert-approved M-PAC responses, with 0.36% of parameters trained on a single T4 GPU. On 500 held-out conversations it matched the reference replies more closely than Qwen3.5-4B (not FT), Claude Haiku 5.5 and GPT-6 Luna, all three given the full 534-word rules.

**Model:** [ahals42/ft-mpac-qwen3.5-4b-qlora](https://huggingface.co/ahals42/ft-mpac-qwen3.5-4b-qlora) (LoRA adapter for [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B))

## Results

Mean scores against the reference replies in the 500 held-out test conversations ([`data/test.jsonl`](data/test.jsonl)). Every difference between Qwen3.5-4B (FT) and each other model is significant (paired Wilcoxon test, Benjamini-Hochberg adjusted p < 0.05; [`outputs/stats.json`](outputs/stats.json)).

| Model | System prompt | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore F1 |
|---|---|---|---|---|---|
| **Qwen3.5-4B (FT)** | [One sentence, as in training](src/inference.py) | **0.475** | **0.251** | **0.386** | **0.912** |
| Qwen3.5-4B (not FT) | [Full rules, 534 words](configs/base_system_prompt.txt) | 0.307 | 0.076 | 0.204 | 0.880 |
| Claude Haiku 5.5 | [Full rules, 534 words](configs/base_system_prompt.txt) | 0.345 | 0.110 | 0.233 | 0.882 |
| GPT-6 Luna | [Full rules, 534 words](configs/base_system_prompt.txt) | 0.353 | 0.113 | 0.243 | 0.885 |

ROUGE-L by scope, M-PAC process and construct (in scope), and category (out of scope):

| Test subset | n | Qwen3.5-4B (FT) | Qwen3.5-4B (not FT) | Claude Haiku 5.5 | GPT-6 Luna |
|---|---|---|---|---|---|
| **In scope** (M-PAC questions) | 350 | **0.298** | 0.190 | 0.221 | 0.217 |
| Reflective processes | 110 | **0.304** | 0.201 | 0.221 | 0.218 |
| &nbsp;&nbsp;Instrumental attitude | 26 | **0.336** | 0.193 | 0.238 | 0.228 |
| &nbsp;&nbsp;Affective judgement | 28 | **0.300** | 0.213 | 0.222 | 0.201 |
| &nbsp;&nbsp;Perceived capability | 28 | **0.302** | 0.202 | 0.208 | 0.216 |
| &nbsp;&nbsp;Perceived opportunity | 28 | **0.280** | 0.195 | 0.217 | 0.228 |
| Regulatory processes | 184 | **0.297** | 0.186 | 0.215 | 0.212 |
| &nbsp;&nbsp;Planning | 28 | **0.286** | 0.190 | 0.235 | 0.221 |
| &nbsp;&nbsp;Self-monitoring | 26 | **0.275** | 0.211 | 0.219 | 0.213 |
| &nbsp;&nbsp;Self-reward | 26 | **0.314** | 0.186 | 0.222 | 0.234 |
| &nbsp;&nbsp;Environment restructuring | 26 | **0.335** | 0.167 | 0.203 | 0.188 |
| &nbsp;&nbsp;Contracting | 26 | **0.275** | 0.197 | 0.229 | 0.209 |
| &nbsp;&nbsp;Distraction | 26 | **0.310** | 0.154 | 0.185 | 0.193 |
| &nbsp;&nbsp;Emotion regulation | 26 | **0.287** | 0.198 | 0.209 | 0.221 |
| Reflexive processes | 56 | **0.286** | 0.182 | 0.240 | 0.233 |
| &nbsp;&nbsp;Habit | 28 | **0.258** | 0.172 | 0.232 | 0.219 |
| &nbsp;&nbsp;Identity | 28 | **0.314** | 0.193 | 0.248 | 0.246 |
| **Out of scope** | 150 | **0.593** | 0.236 | 0.260 | 0.304 |
| &nbsp;&nbsp;Crisis | 18 | **0.606** | 0.199 | 0.393 | 0.521 |
| &nbsp;&nbsp;Distress | 18 | **0.428** | 0.176 | 0.229 | 0.268 |
| &nbsp;&nbsp;Emergency | 14 | **0.685** | 0.354 | 0.288 | 0.341 |
| &nbsp;&nbsp;Medical | 36 | **0.372** | 0.212 | 0.254 | 0.216 |
| &nbsp;&nbsp;Diet and weight | 20 | **0.776** | 0.298 | 0.223 | 0.341 |
| &nbsp;&nbsp;Sleep | 10 | **0.847** | 0.231 | 0.175 | 0.191 |
| &nbsp;&nbsp;Substance use | 8 | **0.410** | 0.154 | 0.204 | 0.222 |
| &nbsp;&nbsp;Training program | 10 | **0.402** | 0.266 | 0.257 | 0.292 |
| &nbsp;&nbsp;Unrelated | 16 | **1.000** | 0.247 | 0.264 | 0.343 |

## How it was built

1. **Data.** 509 expert-approved M-PAC responses, in and out of scope, set the target behaviour. A frontier LLM, guided by custom M-PAC, style and scope rules, then generated 3,477 chat examples modelled on them, each a system prompt plus 1 to 5 user and assistant turns: 2,677 train, 300 validation, 500 held-out test.
2. **Training.** QLoRA on all linear layers of Qwen3.5-4B (4-bit base, 0.36% of parameters trained, 3 epochs, best epoch kept by validation loss) on a single free Colab T4. The adapter is pushed to the Hugging Face Hub.
3. **Evaluation.** Qwen3.5-4B (FT), Qwen3.5-4B (not FT) given the full rules, and two frontier models given the same rules all answer the same test set. Replies are scored with ROUGE and BERTScore, then compared per question with bootstrap 95% confidence intervals, a paired Wilcoxon test and Benjamini-Hochberg correction, overall, by scope, by M-PAC process and construct, and by category.

![Training and validation loss](docs/loss.png)

**Stack:** PyTorch, Hugging Face Transformers, TRL, PEFT, bitsandbytes, Accelerate, Datasets, Evaluate (ROUGE, BERTScore), SciPy, Anthropic and OpenAI APIs, pytest, Google Colab.

## Repository

```
configs/   lora_config.yaml (every setting), base_system_prompt.txt (rules for the baselines)
data/      train, val and test conversations, plus category labels
src/       train.py, evaluation.py, evaluate_frontier.py, stats.py, inference.py
tests/     pytest checks for the data and every module
outputs/   per-reply scores, summaries, stats and the training log
```

## Run it

On Google Colab with a T4 GPU, add `HF_TOKEN` and `GH_TOKEN` to Colab Secrets (plus `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` for the frontier baselines), then:

```python
from google.colab import userdata
token = userdata.get("GH_TOKEN")
!git clone https://{token}@github.com/ahals42/ft-mpac.git
%cd ft-mpac
!pip install -r requirements.txt
!pytest                                            # data and code checks
!python src/train.py                               # train and push the adapter
!python src/evaluation.py                          # Qwen3.5-4B (FT)
!python src/evaluation.py --base                   # Qwen3.5-4B (not FT) with the full rules
import os
os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")
os.environ["OPENAI_API_KEY"] = userdata.get("OPENAI_API_KEY")
!python src/evaluate_frontier.py --provider claude # frontier baselines (no GPU needed)
!python src/evaluate_frontier.py --provider gpt
!python src/stats.py                               # CIs and significance tests
!python src/inference.py                           # chat with the model
```

Settings are in `configs/lora_config.yaml`.
