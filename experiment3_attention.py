"""
Experiment 3: Attention KV Cache Boundary × Split-KV Divergence
---------------------------------------------------------------------
RIGOROUS VERSION — controls for all confounds in v1:

Confound 1 — Algorithm mismatch:
    v1 compared naive softmax (ground truth) vs log-sum-exp rescaling (split).
    Fix: ground truth uses the SAME log-sum-exp algorithm as the split version,
    just with n_splits=1. We isolate splitting order, not algorithm differences.

Confound 2 — dtype gap:
    v1 compared float32 (split) vs float64 (ground truth), conflating dtype
    precision with splitting error.
    Fix: everything runs in float32. Ground truth is float32, n_splits=1.
    Divergence now measures ONLY the effect of splitting order.

Confound 3 — separate vs unified ground truth:
    3a now uses float32 unified log-sum-exp as ground truth, not float64 naive.

With these controls:
    - splits=1 should produce near-zero divergence (identical to ground truth)
    - Any divergence at splits>1 is purely from changed reduction order
    - A tipping point would appear as divergence jumping at some split count
"""

import matplotlib
matplotlib.use('Agg')
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ── config ────────────────────────────────────────────────────────────────
SEQ_LEN      = 128
HEAD_DIM     = 64
NUM_HEADS    = 8
NUM_TRIALS   = 200
DTYPE        = torch.float32   # everything in float32 — no dtype gap

CACHE_SIZES  = [0, 8, 16, 24, 32, 48, 64, 80, 96, 112, 120, 128]
SPLIT_COUNTS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 64]

# ── core attention function ───────────────────────────────────────────────

def attention_logsumexp(Q, K, V, n_splits):
    """
    Scaled dot-product attention computed via log-sum-exp chunk merging.
    This is the SAME algorithm for both ground truth (n_splits=1) and
    test (n_splits=N). The only thing that changes is how many chunks
    we split KV into.

    Q: [heads, q_len, head_dim]
    K: [heads, kv_len, head_dim]
    V: [heads, kv_len, head_dim]
    Returns: [heads, q_len, head_dim]
    """
    kv_len   = K.shape[1]
    scale    = HEAD_DIM ** -0.5

    # clamp splits to kv_len so we never have empty chunks
    n_splits = min(n_splits, kv_len)
    chunk_sz = max(1, kv_len // n_splits)

    partial_outputs = []
    partial_maxes   = []
    partial_sums    = []

    for start in range(0, kv_len, chunk_sz):
        end = min(start + chunk_sz, kv_len)
        K_c = K[:, start:end, :]
        V_c = V[:, start:end, :]

        scores  = torch.bmm(Q, K_c.transpose(1, 2)) * scale  # [h, q, chunk]
        max_s   = scores.max(dim=-1, keepdim=True).values     # [h, q, 1]
        exp_s   = torch.exp(scores - max_s)                   # [h, q, chunk]
        sum_exp = exp_s.sum(dim=-1, keepdim=True)             # [h, q, 1]
        weights = exp_s / sum_exp                              # [h, q, chunk]

        partial_outputs.append(torch.bmm(weights, V_c))       # [h, q, d]
        partial_maxes.append(max_s.squeeze(-1))               # [h, q]
        partial_sums.append(sum_exp.squeeze(-1))              # [h, q]

    if len(partial_outputs) == 1:
        return partial_outputs[0]

    # merge chunks via log-sum-exp rescaling
    # identical merge logic regardless of n_splits
    partial_outputs = torch.stack(partial_outputs, dim=0)     # [s, h, q, d]
    partial_maxes   = torch.stack(partial_maxes,   dim=0)     # [s, h, q]
    partial_sums    = torch.stack(partial_sums,    dim=0)     # [s, h, q]

    global_max   = partial_maxes.max(dim=0).values            # [h, q]
    rescaled     = partial_sums * torch.exp(
                       partial_maxes - global_max.unsqueeze(0)
                   )                                          # [s, h, q]
    total_sum    = rescaled.sum(dim=0)                        # [h, q]

    weight_per_split = rescaled / (total_sum.unsqueeze(0) + 1e-8)  # [s, h, q]
    weight_per_split = weight_per_split.unsqueeze(-1)              # [s, h, q, 1]

    return (partial_outputs * weight_per_split).sum(dim=0)    # [h, q, d]


def attention_separate_controlled(Q, K_cache, V_cache, K_current, V_current, n_splits):
    """
    Separate strategy for 3a: compute attention over cache and current
    independently using the same log-sum-exp algorithm, then merge.
    Ground truth for 3a is attention_logsumexp over the full unified KV.
    """
    if K_cache is None:
        return attention_logsumexp(Q, K_current, V_current, n_splits)

    # compute partial results for each segment independently
    kv_cache_len   = K_cache.shape[1]
    kv_current_len = K_current.shape[1]
    scale          = HEAD_DIM ** -0.5

    def partial_attention(Q, K, V):
        scores  = torch.bmm(Q, K.transpose(1, 2)) * scale
        max_s   = scores.max(dim=-1, keepdim=True).values
        exp_s   = torch.exp(scores - max_s)
        sum_exp = exp_s.sum(dim=-1, keepdim=True)
        weights = exp_s / sum_exp
        out     = torch.bmm(weights, V)
        return out, max_s.squeeze(-1), sum_exp.squeeze(-1)

    out_cache,   max_cache,   sum_cache   = partial_attention(Q, K_cache,   V_cache)
    out_current, max_current, sum_current = partial_attention(Q, K_current, V_current)

    # merge the two segments via log-sum-exp
    partial_outputs = torch.stack([out_cache,   out_current],  dim=0)  # [2, h, q, d]
    partial_maxes   = torch.stack([max_cache,   max_current],  dim=0)  # [2, h, q]
    partial_sums    = torch.stack([sum_cache,   sum_current],  dim=0)  # [2, h, q]

    global_max   = partial_maxes.max(dim=0).values
    rescaled     = partial_sums * torch.exp(partial_maxes - global_max.unsqueeze(0))
    total_sum    = rescaled.sum(dim=0)
    weight_per_split = (rescaled / (total_sum.unsqueeze(0) + 1e-8)).unsqueeze(-1)

    return (partial_outputs * weight_per_split).sum(dim=0)


# ── experiment 3a: separate vs unified, controlled ────────────────────────

print("Running Experiment 3a (controlled): Separate vs Unified")
print(f"  Ground truth: float32, log-sum-exp, n_splits=1")
print(f"  seq_len={SEQ_LEN}, heads={NUM_HEADS}, head_dim={HEAD_DIM}, trials={NUM_TRIALS}\n")

boundary_max_divs  = []
boundary_mean_divs = []

for cache_size in CACHE_SIZES:
    current_size = SEQ_LEN - cache_size
    if current_size == 0:
        boundary_max_divs.append(0.0)
        boundary_mean_divs.append(0.0)
        continue

    max_divs  = []
    mean_divs = []

    for trial in range(NUM_TRIALS):
        K_all = torch.randn(NUM_HEADS, SEQ_LEN,      HEAD_DIM, dtype=DTYPE)
        V_all = torch.randn(NUM_HEADS, SEQ_LEN,      HEAD_DIM, dtype=DTYPE)
        Q     = torch.randn(NUM_HEADS, current_size, HEAD_DIM, dtype=DTYPE)

        K_cache   = K_all[:, :cache_size, :]  if cache_size > 0 else None
        V_cache   = V_all[:, :cache_size, :]  if cache_size > 0 else None
        K_current = K_all[:, cache_size:,  :]
        V_current = V_all[:, cache_size:,  :]

        # ground truth: unified log-sum-exp, n_splits=1, float32
        gt  = attention_logsumexp(Q, K_all, V_all, n_splits=1)
        out = attention_separate_controlled(
                  Q, K_cache, V_cache, K_current, V_current, n_splits=1
              )

        diff = (out - gt).abs()
        max_divs.append(diff.max().item())
        mean_divs.append(diff.mean().item())

    boundary_max_divs.append(np.mean(max_divs))
    boundary_mean_divs.append(np.mean(mean_divs))
    print(f"  cache={cache_size:<4} current={current_size:<4} "
          f"avg_max_div={boundary_max_divs[-1]:.4e}")


# ── experiment 3b: split-kv heatmap, controlled ───────────────────────────

print("\nRunning Experiment 3b (controlled): Split-KV Heatmap")
print(f"  Ground truth: float32, log-sum-exp, n_splits=1 (SAME algorithm)")
print(f"  Test:         float32, log-sum-exp, n_splits=N")
print(f"  Divergence = purely splitting order effect\n")

splitkv_max_grid  = np.zeros((len(CACHE_SIZES), len(SPLIT_COUNTS)))
splitkv_mean_grid = np.zeros((len(CACHE_SIZES), len(SPLIT_COUNTS)))

for i, cache_size in enumerate(CACHE_SIZES):
    current_size = SEQ_LEN - cache_size
    if current_size == 0:
        continue

    for j, n_splits in enumerate(SPLIT_COUNTS):
        max_divs  = []
        mean_divs = []

        for trial in range(NUM_TRIALS):
            K_all = torch.randn(NUM_HEADS, SEQ_LEN,      HEAD_DIM, dtype=DTYPE)
            V_all = torch.randn(NUM_HEADS, SEQ_LEN,      HEAD_DIM, dtype=DTYPE)
            Q     = torch.randn(NUM_HEADS, current_size, HEAD_DIM, dtype=DTYPE)

            # ground truth: same algorithm, same dtype, n_splits=1
            gt  = attention_logsumexp(Q, K_all, V_all, n_splits=1)
            # test: same algorithm, same dtype, n_splits=N
            out = attention_logsumexp(Q, K_all, V_all, n_splits=n_splits)

            diff = (out - gt).abs()
            max_divs.append(diff.max().item())
            mean_divs.append(diff.mean().item())

        splitkv_max_grid[i, j]  = np.mean(max_divs)
        splitkv_mean_grid[i, j] = np.mean(mean_divs)

    print(f"  cache={cache_size:<4} done")

# ── sanity check: splits=1 column should be near zero ────────────────────
splits1_col = splitkv_max_grid[:, 0]
print(f"\nSanity check — splits=1 max divergence (should be ~0): "
      f"max={splits1_col.max():.2e}, mean={splits1_col.mean():.2e}")

# ── global style ──────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})

ACCENT1 = "#C0392B"   # deep red
ACCENT2 = "#2471A3"   # steel blue
GRAY    = "#555555"

# ── plots ─────────────────────────────────────────────────────────────────

# ── 3a line plot ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    "Numerical Divergence of Separate vs. Unified KV-Attention\n"
    "as a Function of Cache Boundary Position",
    fontsize=14, fontweight="bold", y=1.02
)

for ax, data, color, label in [
    (axes[0], boundary_max_divs,  ACCENT1, "Avg. Max $|\\Delta|$"),
    (axes[1], boundary_mean_divs, ACCENT2, "Avg. Mean $|\\Delta|$"),
]:
    ax.plot(CACHE_SIZES, data,
            marker='o', markersize=6, linewidth=2,
            color=color, markerfacecolor='white',
            markeredgewidth=2, zorder=3)
    ax.fill_between(CACHE_SIZES, data, alpha=0.08, color=color)
    ax.set_xlabel("Cached Tokens  (out of 128 total)", labelpad=8)
    ax.set_ylabel(label, labelpad=8)
    ax.set_xlim(-2, 130)
    ax.set_xticks(CACHE_SIZES)
    ax.tick_params(axis='x', rotation=45)

axes[0].set_title("Peak Divergence per Trial")
axes[1].set_title("Mean Divergence per Trial")

note = (f"seq_len={SEQ_LEN}  ·  {NUM_HEADS} heads  ·  head_dim={HEAD_DIM}  ·  "
        f"{NUM_TRIALS} trials  ·  float32  ·  log-sum-exp merge")
fig.text(0.5, -0.04, note, ha='center', fontsize=9, color=GRAY, style='italic')

plt.tight_layout()
plt.savefig("experiment3a_boundary.png")
print("\nSaved: experiment3a_boundary.png")

# ── 3b heatmaps ───────────────────────────────────────────────────────────
row_labels = [str(c) for c in CACHE_SIZES]
col_labels = [str(n) for n in SPLIT_COUNTS]

# exclude the splits=1 column (all zeros) — it compresses the colormap
# and conveys no information beyond the sanity check
max_grid_display  = splitkv_max_grid[:,  1:]
mean_grid_display = splitkv_mean_grid[:, 1:]
col_labels_display = [str(n) for n in SPLIT_COUNTS[1:]]

fig, axes = plt.subplots(1, 2, figsize=(32, 8))
fig.suptitle(
    "Floating-Point Divergence vs. KV Split Count and Cache Boundary Position\n"
    "Split-KV Attention  ·  Controlled: same algorithm, same dtype, n\u2081=1 baseline",
    fontsize=14, fontweight="bold", y=1.01
)

heatmap_kwargs = dict(
    xticklabels=col_labels_display,
    yticklabels=row_labels,
    annot=True,
    fmt=".1e",
    annot_kws={"size": 7.5},
    linewidths=0.5,
    linecolor="#dddddd",
    cmap="rocket_r",
)

sns.heatmap(
    max_grid_display,
    ax=axes[0],
    cbar_kws={"label": "Avg. Max $|\\Delta|$", "shrink": 0.8},
    **heatmap_kwargs
)
axes[0].set_title("Peak Divergence  (max over output elements)", pad=10)
axes[0].set_xlabel("Number of KV Splits", labelpad=8)
axes[0].set_ylabel("Cached Tokens  (cache boundary position)", labelpad=8)
axes[0].tick_params(axis='x', rotation=45)
axes[0].tick_params(axis='y', rotation=0)

sns.heatmap(
    mean_grid_display,
    ax=axes[1],
    cbar_kws={"label": "Avg. Mean $|\\Delta|$", "shrink": 0.8},
    **heatmap_kwargs
)
axes[1].set_title("Mean Divergence  (mean over output elements)", pad=10)
axes[1].set_xlabel("Number of KV Splits", labelpad=8)
axes[1].set_ylabel("Cached Tokens  (cache boundary position)", labelpad=8)
axes[1].tick_params(axis='x', rotation=45)
axes[1].tick_params(axis='y', rotation=0)

note = (f"seq_len={SEQ_LEN}  ·  {NUM_HEADS} heads  ·  head_dim={HEAD_DIM}  ·  "
        f"{NUM_TRIALS} trials  ·  float32  ·  n_splits=1 column excluded (zero baseline)")
fig.text(0.5, -0.02, note, ha='center', fontsize=9, color=GRAY, style='italic')

plt.tight_layout()
plt.savefig("experiment3b_splitkv_heatmap.png")
print("Saved: experiment3b_splitkv_heatmap.png")