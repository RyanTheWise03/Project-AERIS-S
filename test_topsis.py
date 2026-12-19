import numpy as np

from topsis import topsis_cost
from entropy import blend_weights


# Four scheduling alternatives:
# Criteria:
# 1. Electricity cost
# 2. User delay
# 3. Peak load

cost_matrix = np.array([
    [10, 3, 800],
    [20, 2, 600],
    [30, 1, 400],
    [15, 4, 700]
])

# Synthetic user preferences
user_weights = [0.5, 0.3, 0.2]

# Calculate combined Entropy and user weights
weights = blend_weights(
    cost_matrix,
    user_weights,
    lam=0.7
)

# Calculate TOPSIS scores
scores = topsis_cost(cost_matrix, weights)

print("Combined Weights:")
print(weights)

print("\nTOPSIS Scores:")
print(scores)

# Rank alternatives
ranking = np.argsort(scores)[::-1]

print("\nAlternative Ranking:")
for rank, index in enumerate(ranking, start=1):
    print(
        f"Rank {rank}: Alternative {index + 1} "
        f"(Score = {scores[index]:.4f})"
    )

# Basic tests
assert len(scores) == cost_matrix.shape[0]
assert np.all(np.isfinite(scores))
assert np.all(scores >= 0)
assert np.all(scores <= 1)

print("\nBasic TOPSIS tests passed!")


# EDGE CASE TESTS

print("\nEDGE CASE TESTS")
print("----------------")


# Test 1: Constant criterion
matrix_1 = np.array([
    [10, 5, 100],
    [20, 5, 200],
    [30, 5, 300]
])

weights_1 = [0.4, 0.2, 0.4]

scores_1 = topsis_cost(matrix_1, weights_1)

print("Test 1 - Constant criterion:")
print(scores_1)

assert np.all(np.isfinite(scores_1))
assert np.all((scores_1 >= 0) & (scores_1 <= 1))


# Test 2: All alternatives are identical
matrix_2 = np.array([
    [10, 5, 100],
    [10, 5, 100],
    [10, 5, 100]
])

weights_2 = [0.5, 0.3, 0.2]

scores_2 = topsis_cost(matrix_2, weights_2)

print("\nTest 2 - Identical alternatives:")
print(scores_2)

assert np.allclose(scores_2, [0.5, 0.5, 0.5])


# Test 3: One zero-valued criterion
matrix_3 = np.array([
    [10, 0, 100],
    [20, 0, 200],
    [30, 0, 300]
])

scores_3 = topsis_cost(
    matrix_3,
    [0.4, 0.2, 0.4]
)

print("\nTest 3 - Zero-valued criterion:")
print(scores_3)

assert np.all(np.isfinite(scores_3))


# Test 4: Weight scale invariance
scores_4a = topsis_cost(
    cost_matrix,
    [0.5, 0.3, 0.2]
)

scores_4b = topsis_cost(
    cost_matrix,
    [5, 3, 2]
)

print("\nTest 4 - Weight scale invariance:")
print("Normalized weights:", scores_4a)
print("Scaled weights:", scores_4b)

assert np.allclose(scores_4a, scores_4b)


print("\nAll TOPSIS edge case tests passed!")