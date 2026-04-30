# Benchmarking Non-Determinism in LLM Inference: RMSNorm and Attention

This project benchmarks and characterizes numerical non-determinism in two core LLM inference operations — RMSNorm and Attention — with a particular emphasis on how context size and parallelism strategy affect output reproducibility.

The work was inspired by the Thinking Machines blog post [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), which provides an excellent treatment of the problem and some practical fixes. I'd strongly recommend reading it before diving into this repo.

---

## Background

The root numerical mechanism behind non-determinism in LLM inference is **floating-point non-associativity** — the fact that the order in which floating-point numbers are summed affects the result. This is not a bug; it's a fundamental property of finite-precision arithmetic. GPU kernels may change their reduction structure depending on input shape or batch size, and because the order of floating-point accumulation changes with that structure, identical inputs can produce subtly different outputs across runs.

The next level up from this hardware-level phenomenon — and something we can actually reason about and control — is **batch invariance**. A kernel is batch-invariant if, for any fixed input vector, the output is identical regardless of the batch size it's processed with. The key insight is that batch size affects how work is distributed across GPU cores, which changes the reduction order, which changes the floating-point result.

Concretely: if you're computing the sum of a vector and you assign the whole thing to one core, you get one answer. If you split it across two cores (each summing half, then combining), you get a slightly different answer due to floating-point non-associativity. Whether that difference matters — and when — is what this project investigates.

The Thinking Machines post identifies three operations where this manifests: **RMSNorm**, **Matrix Multiplication**, and **Attention**. This project focuses on RMSNorm and Attention, and asks two concrete questions:

1. **RMSNorm:** Is there a natural split threshold beyond which non-determinism becomes meaningfully worse? Or does divergence grow smoothly with split count?
2. **Attention:** Is there a similar split threshold? And how does the KV cache boundary position — i.e., how many tokens are cached vs. being processed right now — affect divergence? What does the trend look like as we move from an empty cache to a full one?

A secondary hypothesis motivating this work: if divergence is not uniform across cache sizes but instead concentrated at a specific stage of generation, it may be possible to design a **hybrid coordination policy** — enforcing strict batch invariance only where divergence is highest, and relaxing it elsewhere to recover throughput. Whether the data supports this is part of what we set out to test.

---

## Methodology

All experiments are **CPU-based simulations in PyTorch**. This is an important caveat: we are not benchmarking real CUDA kernel behavior. What we *are* doing is characterizing the mathematical behavior of split reductions — how floating-point error accumulates as a function of how many chunks a vector is divided into, and how the results of those chunks are combined.

This means the absolute divergence numbers are not directly transferable to production GPU inference. However, the *shape* of the results — whether divergence grows smoothly, jumps sharply, or stays flat — reflects genuine structural properties of the underlying arithmetic, and provides motivated hypotheses for validation on real hardware.

**Simulating a split reduction:** instead of letting one accumulator sum an entire vector, we manually chunk the vector into N pieces, sum each independently, then combine. This mimics what a kernel does when it distributes a reduction across N cores.

**Ground truth:** for RMSNorm, ground truth is computed in float64 (double precision), the closest approximation to mathematical exactness available. For Attention, ground truth is computed in float32 using the same log-sum-exp algorithm as the test — with `n_splits=1` — so that the only variable is splitting order, not algorithm or dtype. This was a deliberate design choice to avoid confounding the results (see Experiment 3 notes).

---

## Experiment 1 — RMSNorm: Divergence vs. Split Count

**Setup:** A single hidden-dimension vector (dim=4096, dtype=bfloat16) is normalized using a simulated split reduction. Split count varies across `[1, 2, 4, 8, 16, 32, 64]`. Each configuration is run over 500 randomly scaled trials. Divergence is measured against a float64 ground truth.

**Result:**

![Experiment 1](experiment1_rmsnorm.png)

Divergence is essentially flat across all split counts — hovering around 2.3×10⁻⁷ with no meaningful trend. The variation between split counts is smaller than trial-to-trial noise.

**What this means:** There is no tipping point for RMSNorm. The dominant source of error is the bfloat16 precision floor (~2×10⁻⁷), not the splitting strategy. The self-normalizing structure of RMSNorm — dividing by the RMS of the same vector being transformed — causes errors in the numerator and denominator to partially cancel, making the output robust to reduction order. This is consistent with the Thinking Machines finding that RMSNorm is the easiest operation to make batch-invariant.

---

## Experiment 2 — RMSNorm: Divergence vs. Hidden Dimension

**Setup:** Same as Experiment 1, but sweeps across hidden dimensions `[512, 1024, 2048, 4096, 8192]` to test whether the tipping point — or lack thereof — shifts with problem size. 300 trials per configuration.

**Result:**

![Experiment 2](experiment2_hidden_dims.png)

The heatmap is nearly uniform across all combinations of hidden dimension and split count. Divergence increases marginally with hidden dimension (larger vectors accumulate slightly more error), but the effect is small and split count remains irrelevant across all sizes tested.

**What this means:** The flatness from Experiment 1 is not dimension-specific. RMSNorm's robustness to split-induced error holds across the full range of hidden dimensions used in production models. This experiment serves as a baseline: our apparatus can detect structured divergence when it exists — as demonstrated in Experiment 3 — so the flatness here is a genuine finding, not a measurement failure.

---

## Experiment 3 — Attention: Cache Boundary and Split-KV Divergence

This is the main result. Attention is fundamentally different from RMSNorm because it involves a softmax over the full KV sequence, which couples all tokens' scores before the weighted sum is computed. This makes it significantly more sensitive to how the reduction is partitioned.

### A note on experimental design (v2)

An earlier version of this experiment contained two confounds that were corrected before drawing conclusions:

- **Algorithm mismatch:** v1 compared a naive softmax ground truth against a log-sum-exp split implementation. These are different algorithms, so the comparison was measuring algorithm quality, not splitting order.
- **Dtype gap:** v1 compared float32 (test) against float64 (ground truth), conflating dtype precision with splitting error.

v2 controls for both: ground truth uses the same log-sum-exp algorithm as the test, at float32, with `n_splits=1`. Divergence now measures only the effect of splitting order. The sanity check — that `n_splits=1` yields zero divergence against itself — passes cleanly.

### 3a — Separate vs. Unified Attention: Effect of Cache Boundary

**Setup:** Total sequence length is fixed at 128 tokens. The cache boundary varies across 12 positions from 0 to 128 cached tokens. Two strategies are compared: *unified* (all KV tokens treated as one flat sequence) vs. *separate* (attention computed over cache and current tokens independently, then combined). 200 trials per configuration.

**Result:**

![Experiment 3a](experiment3a_boundary.png)

Divergence is zero at cache=0 and cache=128 (degenerate cases where separate and unified are equivalent), and non-zero everywhere in between. The notable finding is the shape: **divergence peaks sharply at a small cache size (around 8 tokens) and decays monotonically as the cache grows.** The worst case is not the balanced 50/50 split — it is the heavily imbalanced case where almost nothing is cached.

**What this means:** The separate strategy is most harmful early in generation, during the prefill-to-decode transition when the KV cache is still small. At this stage, the softmax distributions over cache tokens (very few) and current tokens (almost all) are maximally dissimilar in scale, so combining them incorrectly produces the largest error. As generation continues and the cache grows, the two distributions become more comparable and the combination error shrinks. **The batch-invariance violation from separate KV attention is worst exactly when generation begins, not in the middle of a long context.**

The mean divergence plot shows a complementary pattern — a broad inverted-U peaking around cache=64 — reflecting that even as peak error shrinks, more tokens are affected by the incorrect combination as the cache grows more balanced.

### 3b — Split-KV: Divergence vs. Split Count and Cache Boundary

**Setup:** Same 12 cache boundary positions as 3a. Split count varies across 16 values: `[1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]`. Ground truth is `n_splits=1`; test is `n_splits=N`. 200 trials per cell. The `n_splits=1` column is excluded from the heatmap (identically zero by construction).

**Result:**

![Experiment 3b](experiment3b_splitkv_heatmap.png)

Divergence jumps immediately at `n_splits=2` and then remains essentially flat across all higher split counts. There is no tipping point in the conventional sense — no split count beyond which things get dramatically worse. The effect is binary: **any splitting introduces a fixed amount of floating-point error; additional splits do not compound it.**

**What this means:** At the simulation level, the log-sum-exp merge is effective enough that the dominant divergence comes from the first split boundary, not from subsequent ones. Going from 2 splits to 64 splits costs nothing in additional numerical error.

**Important caveat:** This result is specific to the CPU simulation. On a real GPU, each partial result fed into the log-sum-exp merge is itself computed with hardware-level floating-point non-associativity across warps and SMs — error that our simulation cannot reproduce. It is plausible that on real hardware, divergence does grow with split count in a way not captured here. Validating this on CUDA hardware is the natural next step.

---

## Summary of Findings

| Operation | Tipping point exists? | Key finding |
|---|---|---|
| RMSNorm (split count) | No | Flat across all splits; dominated by bfloat16 precision floor |
| RMSNorm (hidden dim) | No | Flat across all dimensions; result is operation-specific, not size-specific |
| Attention (cache boundary) | Structural, not a threshold | Worst divergence at small cache sizes; decays monotonically as cache grows |
| Attention (split count) | No — binary effect | Any split introduces error; additional splits do not worsen it at simulation level |

The most practically relevant finding is in 3a: the separate KV attention strategy is most harmful at the start of generation, not during long-context processing. Systems that use this strategy should be most concerned about reproducibility during the prefill-to-decode transition.

This finding directly motivates the hybrid coordination hypothesis introduced in the Background: since divergence is structurally concentrated at small cache sizes and decays as the cache grows, enforcing strict batch invariance only during the prefill-to-decode transition — and relaxing it progressively through generation — could preserve most of the determinism benefit while recovering the throughput cost of globally enforced invariance. This remains a hypothesis; validating it requires GPU-level experiments with real kernel implementations and throughput measurement, which is the intended direction for this work.

---

## Future Direction: Lingua Franca as a Coordination Layer

This project was originally conceived in the context of a broader research proposal exploring [Lingua Franca (LF)](https://www.lf-lang.org/) as a systems-level coordination layer for reproducible LLM inference. LF is a deterministic concurrency model that uses logical time and reactor-based scheduling to make execution order explicit and traceable.

The experiments here are a CPU-level numerical foundation. The natural next step is to bring LF into a real inference setting, where it could:

- **Orchestrate deterministic experiment schedules** — explicitly controlling batch composition, chunk size, and KV cache layout at dispatch time, rather than leaving these to runtime heuristics
- **Log scheduling decisions** — recording exactly which split strategy was used for each request, making the path from input to output fully traceable in logical time
- **Isolate divergence sources** — by controlling scheduling deterministically, LF would allow us to distinguish whether output divergence stems from kernel-level floating-point sensitivity or from higher-level orchestration changes
- **Test the hybrid coordination policy** — LF's reactor model is particularly well-suited to implementing stage-aware invariance enforcement, where the coordination policy changes as a function of cache size across the generation timeline

---

## Setup

```bash
pip install torch matplotlib seaborn numpy
```

No GPU required. All experiments run on CPU.

---

## Running the Experiments

```bash
python3 experiment1_rmsnorm.py
python3 experiment2_hidden_dims.py
python3 experiment3_attention_v2.py
```

Run in order. Outputs are saved as PNG files in the same directory.

| Script | Approximate runtime | Outputs |
|---|---|---|
| `experiment1_rmsnorm.py` | ~1 min | `experiment1_rmsnorm.png` |
| `experiment2_hidden_dims.py` | ~3 min | `experiment2_hidden_dims.png` |
| `experiment3_attention_v2.py` | ~8 min | `experiment3a_boundary.png`, `experiment3b_splitkv_heatmap.png` |

---

## Caveats and Limitations

- **CPU simulation only.** Real GPU kernels have hardware-level non-associativity at the warp/SM level that this simulation cannot reproduce. The shapes of results are informative; the absolute values are not.
- **Toy matrix sizes.** seq_len=128, head_dim=64 are far smaller than production workloads. Behavior at seq_len=8192+ may differ.
- **No throughput measurement.** This project characterizes numerical divergence only. The performance cost of different split strategies is not measured.
- **No token identity analysis.** We measure raw floating-point divergence, not whether divergence actually changes the argmax of output logits. A follow-up experiment on real hardware should include this.

Validation on CUDA hardware with real kernel implementations (e.g. via vLLM + FlexAttention) is the natural next step.
