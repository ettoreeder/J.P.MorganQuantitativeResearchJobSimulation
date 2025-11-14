import numpy as np
import matplotlib.pyplot as plt
import numpy as np

### Task 3
# Helper function for log-safe calculations
def safeLog(x: float) -> float:
    eps = 1e-12
    x = min(max(x, eps), 1 - eps)
    return np.log(x)

# Calculate log-likelihood for an interval
def logLikelihood(n1: int, n: int) -> float:
    if n == 0:
        return 0.0
    p = n1 / n
    return n1 * safeLog(p) + (n - n1) * safeLog(1 - p)

# Ensures monotone default rate: worse score → higher PD.
def pavMonotoneBlocks(x_sorted, y_sorted):
    """
    Pool-Adjacent-Violators (PAV) without pandas.
    Ensures monotone default rate: worse score → higher PD.
    """
    # Group by unique x
    uniq_scores, inverse = np.unique(x_sorted, return_inverse=True)
    n = np.bincount(inverse)
    n1 = np.bincount(inverse, weights=y_sorted)

    # Sort scores descending
    order = np.argsort(uniq_scores)[::-1]
    uniq_scores, n, n1 = uniq_scores[order], n[order], n1[order]

    # Initialize blocks
    blocks = [{"n": int(n[i]), "n1": int(n1[i]),
               "xmin": float(uniq_scores[i]), "xmax": float(uniq_scores[i])}
              for i in range(len(uniq_scores))]
    rates = [b["n1"]/b["n"] if b["n"]>0 else 0.0 for b in blocks]

    # PAV: enforce ascending PD moving to worse fico scores
    i = 0
    while i < len(blocks) - 1:
        if rates[i] <= rates[i+1]:
            i += 1
            continue
        # Merge blocks if PD is not ascending
        merged = {"n": blocks[i]["n"] + blocks[i+1]["n"],
                  "n1": blocks[i]["n1"] + blocks[i+1]["n1"],
                  "xmin": max(blocks[i]["xmin"], blocks[i+1]["xmin"]),
                  "xmax": min(blocks[i]["xmax"], blocks[i+1]["xmax"])}
        blocks[i] = merged
        rates[i] = merged["n1"]/merged["n"] if merged["n"]>0 else 0.0
        del blocks[i+1], rates[i+1]
        if i > 0:
            i -= 1

    return blocks

def mergeToKBlocks(blocks, k: int):
    """Greedy adjacent merge to reduce number of blocks to k by minimizing log-likelihood loss."""

    def blockLogLikelihoodLoss(b): return logLikelihood(b["n1"], b["n"])
    B = [dict(b) for b in blocks] # copy

    # Calculates log-likelihood loss for merging two blocks
    def mergeLoss(i):
        b1, b2 = B[i], B[i+1]
        before = blockLogLikelihoodLoss(b1) + blockLogLikelihoodLoss(b2)
        merged = {"n": b1["n"] + b2["n"], "n1": b1["n1"] + b2["n1"],
                  "xmin": b1["xmin"], "xmax": b2["xmax"]}
        after = blockLogLikelihoodLoss(merged)
        return before - after

    # Merge blocks until k blocks left
    while len(B) > k and len(B) > 1:
        losses = [mergeLoss(i) for i in range(len(B)-1)]
        idx = int(np.argmin(losses)) # always merge blocks causing the smallest loss in log-likelihood
        b1, b2 = B[idx], B[idx+1]
        merged = {"n": b1["n"] + b2["n"], "n1": b1["n1"] + b2["n1"],
                  "xmin": b1["xmin"], "xmax": b2["xmax"]}
        B[idx] = merged
        del B[idx+1]
    return B

# Execute the fitting process
def fitLLQuantizer(scores: np.ndarray, defaults: np.ndarray, k: int):
    """Return boundaries, PDs, counts, LL, AIC, BIC without pandas."""
    scores = np.asarray(scores).astype(float)
    defaults = np.asarray(defaults).astype(int)

    order = np.argsort(scores)
    x_sorted, y_sorted = scores[order], defaults[order]

    pav_blocks = pavMonotoneBlocks(x_sorted, y_sorted)
    buckets = mergeToKBlocks(pav_blocks, k)

    boundaries = [(b["xmax"], b["xmin"]) for b in buckets] # Extract all boundaries for the blocks
    PDs = [b["n1"]/b["n"] if b["n"]>0 else 0.0 for b in buckets] # Extract all PDs for the blocks
    counts = [b["n"] for b in buckets] # Extract all counts for the blocks

    return {
        "boundaries": boundaries,
        "pd_per_bucket": PDs,
        "counts": counts,
    }

def plot_quantization_with_curve(scores, defaults, result):
    window=50
    nBins = len(result["boundaries"])

    scores = np.asarray(scores)
    defaults = np.asarray(defaults)

    # Sort by score
    order = np.argsort(scores)
    x_sorted, y_sorted = scores[order], defaults[order]

    # Moving average empirical default rate
    empirical_pd = np.convolve(y_sorted, np.ones(window)/window, mode="valid")
    x_mid = x_sorted[window//2 : -(window//2)]  # align with convolution
    
    plt.figure(figsize=(12,6))

    # Plot empirical curve
    plt.plot(x_mid, empirical_pd[:-1], color="blue", linewidth=2, label="Empirical PD (smoothed)")

    # Plot quantized buckets
    for (low, high), pd in zip(result["boundaries"], result["pd_per_bucket"]):
        plt.hlines(pd, low, high, colors="red", linewidth=3, label="Quantized PD" if low==result["boundaries"][0][0] else "")
        plt.vlines([low, high], 0, 1, colors="gray", linestyle="--", alpha=0.4)

    plt.xlabel("FICO Score")
    plt.ylabel("Default Probability")
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.grid(alpha=0.3)
    # plt.savefig(f'JPMorganTest/Task4/plots/quantizationBins{nBins}.svg')
    plt.show()

# --- Example usage ---
if __name__ == "__main__":
    import numpy as np

    data = np.genfromtxt('JPMorganTest/Task4/data.txt',
                         delimiter=',', dtype=str)[1:, :].T
    (customer_id, credit_lines_outstanding, loan_amt_outstanding,
     total_debt_outstanding, income, years_employed,
     fico_score, default) = data

    fico_score = fico_score.astype(float)
    default = default.astype(int)

    result = fitLLQuantizer(fico_score, default, k=5)

    print("Boundaries (low, high):", result["boundaries"])
    print("Default rates:", result["pd_per_bucket"])
    print("Counts:", result["counts"])

    plot_quantization_with_curve(fico_score, default, result)
