import numpy as np

def topsis_cost(matrix, weights):
    """TOPSIS where all columns are cost criteria (smaller is better)."""
    X = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)
    denom = np.sqrt((X**2).sum(axis=0))
    denom[denom == 0] = 1.0
    V = (X/denom)*w
    ideal_best = V.min(axis=0)
    ideal_worst = V.max(axis=0)
    d_best = np.sqrt(((V-ideal_best)**2).sum(axis=1))
    d_worst = np.sqrt(((V-ideal_worst)**2).sum(axis=1))
    score = np.divide(d_worst, d_best+d_worst,
                     out=np.zeros_like(d_worst), where=(d_best+d_worst)>0)
    return score
import numpy as np


def topsis_cost(matrix, weights):
    """
    TOPSIS ranking for cost criteria.

    Rows = alternatives
    Columns = criteria
    Smaller criterion values are better.

    Returns:
        score: TOPSIS closeness coefficient for each alternative.
               Higher score means a better alternative.
    """

    # 1. Convert inputs to NumPy arrays
    X = np.asarray(matrix, dtype=float)
    w = np.asarray(weights, dtype=float)

    # 2. Validate decision matrix
    if X.ndim != 2:
        raise ValueError("Decision matrix must be 2-dimensional.")

    if X.shape[0] < 2:
        raise ValueError("At least two alternatives are required.")

    if X.shape[1] < 1:
        raise ValueError("At least one criterion is required.")

    if not np.all(np.isfinite(X)):
        raise ValueError(
            "Decision matrix contains NaN or infinite values."
        )

    # 3. Validate weights
    if w.ndim != 1:
        raise ValueError("Weights must be a 1D array.")

    if len(w) != X.shape[1]:
        raise ValueError(
            "Number of weights must match number of criteria."
        )

    if not np.all(np.isfinite(w)):
        raise ValueError("Weights contain NaN or infinite values.")

    if np.any(w < 0):
        raise ValueError("Weights cannot be negative.")

    if np.sum(w) <= 1e-12:
        raise ValueError("Sum of weights must be positive.")

    # 4. Normalize weights
    w = w / np.sum(w)

    # 5. Vector normalization
    denom = np.sqrt(np.sum(X ** 2, axis=0))

    # Avoid division by zero for zero-valued columns
    denom[denom <= 1e-12] = 1.0

    R = X / denom

    # 6. Calculate weighted normalized matrix
    V = R * w

    # 7. Determine positive and negative ideal solutions
    # All criteria are cost criteria:
    # Minimum = positive ideal
    # Maximum = negative ideal

    ideal_best = np.min(V, axis=0)
    ideal_worst = np.max(V, axis=0)

    # 8. Calculate distances from ideal solutions
    d_best = np.sqrt(
        np.sum((V - ideal_best) ** 2, axis=1)
    )

    d_worst = np.sqrt(
        np.sum((V - ideal_worst) ** 2, axis=1)
    )

    # 9. Calculate TOPSIS closeness coefficient
    denominator = d_best + d_worst

    score = np.full(X.shape[0], 0.5, dtype=float)

    valid = denominator > 1e-12

    score[valid] = (
        d_worst[valid] / denominator[valid]
    )

    return score