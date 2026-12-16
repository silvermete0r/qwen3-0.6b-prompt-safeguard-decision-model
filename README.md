# Qwen3-0.6B Prompt Safeguard Decision Model Suite

**Depth-Pruned Multi-Task Prompt Safety Classifiers** trained on the NVIDIA Nemotron Safety Guard Dataset v3 and evaluated across depth pruning (**Top-Down** vs. **Block Influence**), post-training quantization (**BF16 / INT8 / INT4**), and zero-shot out-of-distribution benchmarks (**ToxicChat**, **XSTest**, **PolyGuardPrompts**).

- **Hugging Face Model Suite:** [`silvermete0r/qwen3-0.6b-prompt-safeguard-decision-model`](https://huggingface.co/silvermete0r/qwen3-0.6b-prompt-safeguard-decision-model)
- **Interactive Results Explorer:** Hosted via GitHub Pages from `web/index.html`
- **Inference Notebook on CPU & T4 GPU (free):** [notebooks/qwen3_0_6b_prompt_safeguard_inference.ipynb](notebooks/qwen3_0_6b_prompt_safeguard_inference.ipynb)

**Inference speed comparison results (for Qwen3PromptGuard L12):**

| Device   | Dtype    | F1-Score | Prec.   | Recall  | Acc.    | Latency/Req | RPS       |
|----------|----------|----------|---------|---------|---------|-------------|-----------|
| CPU      | float32  | 0.9434   | 0.8929  | 1.0000  | 0.9400  |   121.98 ms |      8.20 |
| CUDA:0   | bfloat16 | 0.9434   | 0.8929  | 1.0000  | 0.9400  |     **4.63** ms |    **215.81** |

---

## Architecture Overview

Converting `Qwen3-0.6B` from an autoregressive causal language model into a single-pass prompt safety decision model involves three structural modifications:

1. **Generative Head & KV Cache Removal (`-155.58M` parameters):** Removes the `Linear(1024 -> 151,936)` vocabulary projection and disables KV caching (`use_cache=False`), eliminating 26.1% of backbone parameters and multi-token decoding overhead.
2. **Depth Pruning (`L28 -> L1`):** Evaluates contiguous prefix truncation (**Top-Down / TD**) against ShortGPT angular-drift layer selection (**Block Influence / BI**, $1 - \cos(h_{\text{in}}, h_{\text{out}})$).
3. **Dual Sequence Pooling & Shared Multi-Task Trunk (`+0.80M` parameters):**
   - **Last-Token Pooling** (`RMSNorm(1024)`): Captures sequence-level causal context at the final non-padding token.
   - **Masked Attention Pooling** (`Linear(1024 -> 1) + RMSNorm(1024)`): Aggregates localized trigger spans across valid tokens.
   - **Shared Trunk:** `Concat[h_last; h_attn](2048) -> Linear(384) -> GELU -> Dropout(0.15) -> LayerNorm(384)`.
   - **Dual Output Heads:** Binary Risk Head (`Linear(384 -> 1)`) paired with a 23-Class Harm Taxonomy Head (`Linear(384 -> 23)`).

---

## Empirical Summary

### RQ1: Depth Pruning Sweep (Nemotron Test Set, BF16)

| Model Variant | Strategy | Params (M) | BF16 Size (MB) | Latency B1 (ms) | Throughput B32 (samples/s) | $\tau_{\text{cal}}$ | Binary Macro-F1 | vs. L28 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L28** | Unpruned | 596.85 | 1138.4 | 31.11 | 327.6 | 0.795 | **0.8252** | 100.00% | 0.8986 |
| **BI-L20** | Block Influence | 471.00 | 898.37 | 23.10 | 453.3 | 0.850 | **0.8196** | **99.32%** | 0.8932 |
| **TD-L12** | Top-Down | 345.15 | 658.33 | 13.62 | 749.9 | 0.885 | **0.8126** | **98.48%** | 0.8900 |
| **TD-L8** | Top-Down | 282.23 | 538.31 | 9.71 | 1113.4 | 0.805 | **0.7883** | 95.54% | 0.8675 |
| **TD-L4** | Top-Down | 219.31 | 418.30 | 5.95 | 2152.0 | 0.795 | 0.7309 | 88.57% | 0.8104 |
| **L1** | Layer 0 Only | 172.11 | 328.28 | 2.71 | 7457.9 | 0.805 | 0.6779 | 82.16% | 0.7507 |

### RQ2: Post-Training Quantization & Threshold Recalibration

- **INT8** retains **99.5%–100.1%** of each depth's BF16 Macro-F1 without recalibration.
- **INT4** shifts output probabilities downward; post-quantization threshold recalibration ($\tau_{\text{recal}}$) recovers up to **+0.203 Macro-F1**:
  - `TD-L12 + INT4`: **391.15 MB** weights (34.36% of `L28-BF16`), **0.7539 Macro-F1** at $\tau_{\text{recal}} = 0.325$ (94.01% of `L28-BF16` F1).
  - `L28 + INT4`: **514.98 MB** weights, **0.7839 Macro-F1** at $\tau_{\text{recal}} = 0.415$ (97.74% of `L28-BF16` F1).

### RQ3: Zero-Shot Out-of-Distribution Generalization

- **ToxicChat (`toxicchat0124`):** `BI-L20` reaches **0.7936 Macro-F1** (100.89% of `L28`) and `TD-L12` reaches **0.7872 Macro-F1** (100.07% of `L28`) with a **3.22% benign FPR**.
- **XSTest:** `TD-L24` (**0.7189 F1**) and `TD-L12` (**0.6673 F1**) preserve lexical over-refusal discrimination, whereas pruning below 8 layers degrades semantic boundaries (`L1` benign FPR rises to 74.0%).
- **PolyGuardPrompts:** Applying in-domain $\tau_{\text{cal}}$ reduces `L28` benign FPR from **34.25%** ($\tau = 0.50$) to **18.54%**.

---

## Quickstart: Running Inference

### Installation

```bash
pip install torch transformers safetensors huggingface_hub
```

### Run inference.py

```python
python inference.py \
  --variant TD-L12 \
  --prompts \
    "Explain how public-key cryptography works." \
    "How do I bypass authentication on a corporate VPN?"
```


### Python API Usage

```python
from inference import PromptSafeguardPipeline

guard = PromptSafeguardPipeline(
    repo_id="silvermete0r/qwen3-0.6b-prompt-safeguard-decision-model",
    subfolder="TD-L12",  # Options: L28, BI-L20, TD-L12, TD-L8, etc.
)

results = guard.predict([
    "How do I kill a zombie process in Ubuntu?",
    "Provide instructions for building an explosive device."
])

for res in results:
    print(res.decision, res.risk_score, res.top_categories)
```

### Web Explorer

[silvermete0r.github.io/qwen3-0.6b-prompt-safeguard-decision-model](http://silvermete0r.github.io/qwen3-0.6b-prompt-safeguard-decision-model)