import numpy as np


def entropy_weights(cost_matrix):
    """
    Calculate Entropy weights for cost criteria.

    Rows = alternatives
    Columns = criteria
    Lower cost = better alternative
    """

    X = np.asarray(cost_matrix, dtype=float)

    # 1. Validate input matrix
    if X.ndim != 2:
        raise ValueError("Cost matrix must be 2-dimensional.")

    if X.shape[0] < 2:
        raise ValueError("At least two alternatives are required.")

    if X.shape[1] < 1:
        raise ValueError("At least one criterion is required.")

    if not np.all(np.isfinite(X)):
        raise ValueError("Cost matrix contains NaN or infinite values.")

    m, n = X.shape

    # 2. Find minimum and maximum of each criterion
    lo = np.min(X, axis=0)
    hi = np.max(X, axis=0)

    span = hi - lo

    # 3. Normalize cost criteria
    # Lower cost receives higher desirability
    Z = np.zeros_like(X, dtype=float)

    varying = span > 1e-12

    Z[:, varying] = (
        hi[varying] - X[:, varying]
    ) / span[varying]

    # 4. Calculate proportions
    P = np.zeros_like(Z)

    for j in range(n):

        total = np.sum(Z[:, j])

        if total > 1e-12:
            P[:, j] = Z[:, j] / total
        else:
            # Equal distribution for constant criteria
            P[:, j] = 1.0 / m

    # 5. Calculate Entropy
    E = np.zeros(n)

    for j in range(n):

        positive = P[:, j] > 0

        E[j] = -np.sum(
            P[positive, j] * np.log(P[positive, j])
        ) / np.log(m)

    # 6. Calculate information divergence
    D = np.maximum(1 - E, 0)

    # 7. Calculate final Entropy weights
    if np.sum(D) <= 1e-12:
        return np.zeros(n)

    W = D / np.sum(D)

    return W


def blend_weights(cost_matrix, user_weights, lam=0.7):
    """
    Combine Entropy weights and user preference weights.

    lam = 0.7:
    70% Entropy weights
    30% User preference weights
    """

    # 1. Calculate Entropy weights
    we = entropy_weights(cost_matrix)

    # 2. Convert user weights to NumPy array
    wu = np.asarray(user_weights, dtype=float)

    # 3. Validate user weights
    if wu.ndim != 1:
        raise ValueError("User weights must be a 1D array.")

    if len(wu) != len(we):
        raise ValueError(
            "Number of user weights must match criteria."
        )

    if not np.all(np.isfinite(wu)):
        raise ValueError("User weights contain invalid values.")

    if np.any(wu < 0):
        raise ValueError("User weights cannot be negative.")

    if np.sum(wu) <= 1e-12:
        raise ValueError(
            "Sum of user weights must be positive."
        )

    if not 0 <= lam <= 1:
        raise ValueError(
            "Lambda must be between 0 and 1."
        )

    # 4. Normalize user weights
    wu = wu / np.sum(wu)

    # 5. If all Entropy weights are zero,
    # use user weights directly
    if np.sum(we) <= 1e-12:
        return wu

    # 6. Combine Entropy and user weights
    final_weights = (
        lam * we +
        (1 - lam) * wu
    )

    return final_weights