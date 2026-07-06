---
title: RegexForge
emoji: 🔨
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
short_description: 1.5B model that writes regexes, before vs after tuning
---

# RegexForge

A **1.5-billion-parameter language model** ([Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)) that writes **regular expressions** from a plain-English description and a few examples.

You see the **same model twice**: before any training, and after fine-tuning it with supervised fine-tuning followed by GRPO (reinforcement learning against a reward that runs the regex) on a single 8GB laptop GPU. Both regexes are run against your examples live and marked right or wrong.

On the held-out test set the fine-tuned model gets **71% of descriptions fully correct, up from 2%**.

### About this hosted demo

This free CPU Space serves the example presets instantly from saved model outputs (no GPU needed). To try your own wording, clone the repo and run `app.py` on a machine with a GPU.

The training code, data pipeline, evaluation, and comparisons against general and frontier models are in the RegexForge project.
