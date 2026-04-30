"""
Experiment 1: RMSNorm Split Reduction Divergence
-------------------------------------------------
Goal: measure how numerical divergence from ground truth grows
as we split the RMSNorm reduction across more "cores" (simulated
by chunking the hidden dimension and summing chunks independently).

We are looking for a tipping point — a split count below which
divergence is negligible, and above which it becomes meaningful.
"""

import matplotlib
matplotlib.use('Agg')
import torch
import matplotlib.pyplot as plt
import numpy as np

# ── config ───────────────────────────────────────────────────────────────
HIDDEN_DIM  = 4096
NUM_TRIALS  = 500
SPLIT_COUNTS = [1, 2, 4, 8, 16, 32, 64]
DTYPE       = torch.bfloat16

# ── helpers ──────────────────────────────────────────────────────────────

def rms_norm_ground_truth(x, weight):
    """Float64 reference — as close to 'mathematically correct' as we can get."""
    x64 = x.double()
    w64 = weight.double()
    rms = torch.sqrt(torch.mean(x64 ** 2))
    return (x64 / rms) * w64


def rms_norm_split(x, weight, n_splits):
    """
    Simulate splitting the reduction across n_splits cores.
    Each chunk computes its own partial sum-of-squares independently,
    then we combine — mimicking what a Split-Reduction kernel does.
    """
    chunks = x.chunk(n_splits)

    # each "core" independently accumulates its partial sum of squares
    partial_sum_sq = torch.stack([
        chunk.to(torch.float32).pow(2).sum()
        for chunk in chunks
    ])

    # combine partial results — order of this sum affects floating point
    total_sum_sq = partial_sum_sq.sum()
    rms = torch.sqrt(total_sum_sq / x.numel())

    return (x.to(torch.float32) / rms) * weight.to(torch.float32)


# ── run experiment ────────────────────────────────────────────────────────

results = {n: {"max_div": [], "mean_div": []} for n in SPLIT_COUNTS}

print(f"Running Experiment 1: RMSNorm | hidden_dim={HIDDEN_DIM} | trials={NUM_TRIALS}")

for trial in range(NUM_TRIALS):
    if trial % 100 == 0:
        print(f"  trial {trial}/{NUM_TRIALS}...")

    # mixed magnitudes stress floating-point arithmetic more than unit normals
    scale = torch.randint(1, 100, (1,)).item()
    x      = torch.randn(HIDDEN_DIM, dtype=DTYPE) * scale
    weight = torch.ones(HIDDEN_DIM, dtype=DTYPE)

    gt = rms_norm_ground_truth(x, weight).float()

    for n_splits in SPLIT_COUNTS:
        out  = rms_norm_split(x, weight, n_splits)
        diff = (out - gt).abs()
        results[n_splits]["max_div"].append(diff.max().item())
        results[n_splits]["mean_div"].append(diff.mean().item())

# ── aggregate ─────────────────────────────────────────────────────────────

avg_max  = [np.mean(results[n]["max_div"])  for n in SPLIT_COUNTS]
avg_mean = [np.mean(results[n]["mean_div"]) for n in SPLIT_COUNTS]

print("\nResults:")
print(f"{'Splits':<10} {'Avg Max Div':<20} {'Avg Mean Div':<20}")
for i, n in enumerate(SPLIT_COUNTS):
    print(f"{n:<10} {avg_max[i]:<20.6e} {avg_mean[i]:<20.6e}")

# ── plot ──────────────────────────────────────────────────────────────────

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
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})

ACCENT1 = "#C0392B"
ACCENT2 = "#2471A3"
GRAY    = "#555555"

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(
    "RMSNorm Split Reduction: Numerical Divergence vs. Split Count",
    fontsize=14, fontweight="bold", y=1.02
)

for ax, data, color, ylabel, title in [
    (axes[0], avg_max,  ACCENT1, "Avg. Max $|\\Delta|$",  "Peak Divergence per Trial"),
    (axes[1], avg_mean, ACCENT2, "Avg. Mean $|\\Delta|$", "Mean Divergence per Trial"),
]:
    ax.plot(SPLIT_COUNTS, data,
            marker='o', markersize=6, linewidth=2,
            color=color, markerfacecolor='white',
            markeredgewidth=2, zorder=3)
    ax.fill_between(SPLIT_COUNTS, data, alpha=0.08, color=color)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SPLIT_COUNTS)
    ax.set_xticklabels([str(s) for s in SPLIT_COUNTS])
    ax.set_xlabel("Number of Splits  (log\u2082 scale)", labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.set_title(title)

note = (f"hidden_dim={HIDDEN_DIM}  ·  {NUM_TRIALS} trials  ·  "
        f"dtype=bfloat16  ·  ground truth=float64")
fig.text(0.5, -0.04, note, ha='center', fontsize=9, color=GRAY, style='italic')

plt.tight_layout()
plt.savefig("experiment1_rmsnorm.png")
print("\nSaved: experiment1_rmsnorm.png")