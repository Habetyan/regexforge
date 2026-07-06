# RegexForge

Fine-tuning a 1.5B model to write regular expressions from a natural-language
description and a few examples. Supervised fine-tuning followed by GRPO with a
reward computed by *running* the generated regexes. No reward model and no
LLM judge. Trained end to end on a single 8GB laptop GPU.

**Live demo:** [huggingface.co/spaces/artush-habetyan/regexforge](https://huggingface.co/spaces/artush-habetyan/regexforge)

![base model vs. fine-tuned model, checked live](assets/before_after.gif)

## Overview

Given a description ("lines that contain a 3-digit number") plus a few strings
that should and shouldn't match, the model outputs a Python regex. Training is
two stages:

1. **SFT** — QLoRA supervised fine-tuning on ~5k description→regex pairs to
   learn the task and output format.
2. **GRPO** — reinforcement learning against an execution-based reward:
   does the regex compile, what fraction of held-out test strings does it get
   right, and does it avoid catastrophic backtracking.

Data prep, both training stages, and evaluation all run on an RTX 4070 Mobile
(8GB): SFT ~24 min, GRPO (400 steps) ~46 min.

## Results

Functional accuracy is strict: the regex must pass *every* held-out test string
for that example. The base row is few-shot (the 3 positive / 3 negative
examples are in the prompt), so it is a fair control for "is prompting enough?"

| model | in-domain (test, n=259) | out-of-domain (KB13, n=568) |
| --- | --- | --- |
| base 1.5B, few-shot | 2.3% | 5.1% |
| + SFT | 71.0% | 22.2% |
| + SFT + GRPO | **71.4%** | **27.5%** |

Prompting the base model with examples gets 2%; fine-tuning gets 71%. In-domain,
GRPO barely improves on SFT; the SFT model already fits the training
distribution. Out-of-domain it adds +5.3 points, because optimizing for regexes
that actually pass tests transfers to a new corpus better than imitating the
training set's style.

### Against general and frontier models

Same prompt and same verifier, run against off-the-shelf instruct models through
OpenRouter (`python -m regexforge.openrouter_baseline --model <id> --split <split>`):

| model | size | in-domain | out-of-domain |
| --- | --- | --- | --- |
| RegexForge (this project) | 1.5B | **71.4%** | 27.5% |
| Claude Sonnet 4.5 | frontier | 21.2% | **67.4%** |
| Qwen2.5-7B-Instruct | 7B | 5.0% | 34.7% |
| Llama-3.1-8B-Instruct | 8B | 5.8% | 8.5% |
| Llama-3.2-3B-Instruct | 3B | 2.3% | 5.3% |

In-domain the fine-tuned 1.5B beats every general model, including Sonnet 4.5.
Most of that gap is that the general models don't know this dataset's exact
`re.fullmatch` convention, which is what fine-tuning teaches. Out-of-domain the
specialization flips into a liability: on a different corpus, Sonnet's general
capability wins 67% to 28%. Both directions matter, and both are in
`results/summary.md`.

### GRPO reward over training

![GRPO reward vs. step](assets/reward_curve.png)

The reward is split into a compile term and a functional-correctness term whose
sum equals the evaluation metric, so the training reward and the benchmark are
the same measurement rather than a proxy.

## Method

**Data.** [NL-RX-Turk](https://github.com/nicholaslocascio/deep-regex) (~10k
crowdsourced pairs) is split into train/val/test; [KB13](https://github.com/nicholaslocascio/deep-regex)
is held out as an out-of-domain set. About 39% of NL-RX-Turk uses DSL operators
(`&`, `~`) that silently parse as *literals* in Python, so those rows are
dropped rather than repaired. Splits are keyed on a hash of the gold regex (not the
description), so paraphrases of the same regex can't straddle train and test;
measured gold/description overlap between train and every eval split is zero.
Every kept row is self-verified (the gold must compile and produce sampleable
positive/negative probes). All drops are counted in `data/processed/build_stats.json`.

**Reward.** `0.2·compiles + 0.7·(class-balanced pass rate) + 0.1·brevity`, minus
0.5 if any match hits a 100ms timeout (catastrophic backtracking). Positives and
negatives are scored as separate rates, so a regex that matches nothing can't
score well on a negative-heavy suite. The model sees 3 positive / 3 negative
examples in the prompt; the reward is computed over a larger, shuffled,
held-out set, so a regex that just encodes the shown examples fails the hidden
majority. (An earlier version sampled positives in lexicographic order, which
let a prefix-literal regex score perfectly by memorizing the visible examples;
holding out and shuffling the probes fixed it. A regression test covers it.)

**Stack.** Qwen2.5-Coder-1.5B-Instruct, Unsloth + TRL, 4-bit QLoRA. Matching is
`re.fullmatch` (a regex must match the whole line), following the corpus
convention. Full pipeline in `scripts/run_gpu_pipeline.sh`.

## Setup

CPU only — build the dataset and run the tests (no GPU):

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m regexforge.data     # download, filter, self-verify, split
.venv/bin/python -m pytest              # 48 tests: verifier, prompts, data
```

GPU — SFT → GRPO → evaluation, writing `results/summary.md`:

```bash
bash scripts/run_gpu_pipeline.sh
```

Demo (reuses the training env, which has the model deps):

```bash
TUNED_ADAPTER=outputs/grpo/final .venv-train/bin/python app/app.py
```

## Repo layout

```text
src/regexforge/
  verifier.py            compile gate, timeout-guarded match, probe generation, reward
  prompts.py             one prompt format for SFT / GRPO / eval / demo
  data.py                download, filter, self-verify, split
  train_sft.py           QLoRA SFT
  train_grpo.py          GRPO with the execution reward
  evaluate.py            metrics + results/summary.md
  openrouter_baseline.py compare against any OpenRouter model
  api_baseline.py        compare against the Anthropic API
app/app.py               demo (base vs. fine-tuned, checked live)
scripts/                 setup_train_env.sh, run_gpu_pipeline.sh
tests/                   48 unit tests
```

## Notes and limitations

- The in-domain benchmark rewards matching NL-RX-Turk's gold regexes, which are
  often idiosyncratic; the softer mean-pass-fraction column in `results/summary.md`
  shows a smaller but consistent gap in the same direction.
- Crowdsourced descriptions sometimes disagree with their gold regex;
  correctness is scored against the gold's behavior, per the dataset convention.
- The hosted demo runs the example presets from saved outputs (no GPU on a free
  Space); custom input runs live when a GPU is available.

## License

MIT. Datasets from deep-regex (Locascio et al. 2016).
