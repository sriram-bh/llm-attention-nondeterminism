"""
Experiment 2: RMSNorm Divergence Across Hidden Dimensions
----------------------------------------------------------
Goal: determine whether the tipping point found in Experiment 1
shifts depending on the size of the hidden dimension. Intuition:
longer vectors mean more accumulation within each chunk, which
could amplify or dampen divergence in non-obvious ways.

Output: a heatmap of divergence with hidden_dim on one axis
and split count on the other.
"""

import matplotlib
matplotlib.use('Agg')
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ── config ────────────────────────────────────────────────────────────────
HIDDEN_DIMS  = [512, 1024, 2048, 4096, 8192]
SPLIT_COUNTS = [1, 2, 4, 8, 16, 32, 64]
NUM_TRIALS   = 300
DTYPE        = torch.bfloat16

# ── helpers ───────────────────────────────────────────────────────────────

def rms_norm_ground_truth(x, weight):
    x64 = x.double()
    w64 = weight.double()
    rms = torch.sqrt(torch.mean(x64 ** 2))
    return (x64 / rms) * w64


def rms_norm_split(x, weight, n_splits):
    # clamp splits so we never ask for more splits than elements
    n_splits = min(n_splits, x.numel())
    chunks = x.chunk(n_splits)
    partial_sum_sq = torch.stack([
        chunk.to(torch.float32).pow(2).sum()
        for chunk in chunks
    ])
    total_sum_sq = partial_sum_sq.sum()
    rms = torch.sqrt(total_sum_sq / x.numel())
    return (x.to(torch.float32) / rms) * weight.to(torch.float32)


# ── run experiment ────────────────────────────────────────────────────────

# store avg max divergence in a 2D array: rows=hidden_dims, cols=split_counts
max_div_grid  = np.zeros((len(HIDDEN_DIMS), len(SPLIT_COUNTS)))
mean_div_grid = np.zeros((len(HIDDEN_DIMS), len(SPLIT_COUNTS)))

print(f"Running Experiment 2: RMSNorm across hidden dims | trials={NUM_TRIALS}")

for i, hidden_dim in enumerate(HIDDEN_DIMS):
    print(f"\n  hidden_dim={hidden_dim}")
    for j, n_splits in enumerate(SPLIT_COUNTS):
        max_divs  = []
        mean_divs = []

        for trial in range(NUM_TRIALS):
            scale  = torch.randint(1, 100, (1,)).item()
            x      = torch.randn(hidden_dim, dtype=DTYPE) * scale
            weight = torch.ones(hidden_dim, dtype=DTYPE)

            gt  = rms_norm_ground_truth(x, weight).float()
            out = rms_norm_split(x, weight, n_splits)

            diff = (out - gt).abs()
            max_divs.append(diff.max().item())
            mean_divs.append(diff.mean().item())

        max_div_grid[i, j]  = np.mean(max_divs)
        mean_div_grid[i, j] = np.mean(mean_divs)
        print(f"    splits={n_splits:<4} avg_max_div={max_div_grid[i,j]:.4e}")

# ── plot: two heatmaps side by side ──────────────────────────────────────

plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})

GRAY = "#555555"

row_labels = [str(d) for d in HIDDEN_DIMS]
col_labels = [str(n) for n in SPLIT_COUNTS]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle(
    "RMSNorm Divergence vs. Hidden Dimension and Split Count",
    fontsize=14, fontweight="bold", y=1.02
)

heatmap_kwargs = dict(
    xticklabels=col_labels,
    yticklabels=row_labels,
    annot=True,
    fmt=".2e",
    annot_kws={"size": 9},
    linewidths=0.5,
    linecolor="#dddddd",
    cmap="rocket_r",
)

sns.heatmap(
    max_div_grid,
    ax=axes[0],
    cbar_kws={"label": "Avg. Max $|\\Delta|$", "shrink": 0.8},
    **heatmap_kwargs
)
axes[0].set_title("Peak Divergence per Trial")
axes[0].set_xlabel("Number of Splits", labelpad=8)
axes[0].set_ylabel("Hidden Dimension", labelpad=8)
axes[0].tick_params(axis='x', rotation=45)
axes[0].tick_params(axis='y', rotation=0)

sns.heatmap(
    mean_div_grid,
    ax=axes[1],
    cbar_kws={"label": "Avg. Mean $|\\Delta|$", "shrink": 0.8},
    **heatmap_kwargs
)
axes[1].set_title("Mean Divergence per Trial")
axes[1].set_xlabel("Number of Splits", labelpad=8)
axes[1].set_ylabel("Hidden Dimension", labelpad=8)
axes[1].tick_params(axis='x', rotation=45)
axes[1].tick_params(axis='y', rotation=0)

note = (f"{NUM_TRIALS} trials  ·  dtype=bfloat16  ·  ground truth=float64")
fig.text(0.5, -0.04, note, ha='center', fontsize=9, color=GRAY, style='italic')

plt.tight_layout()
plt.savefig("experiment2_hidden_dims.png")
print("\nSaved: experiment2_hidden_dims.png")
print("\nSaved: experiment2_hidden_dims.png")