import numpy as np

from entropy import entropy_weights, blend_weights


# Four alternatives and three cost criteria:
# Cost, User Delay, Peak Load

cost_matrix = np.array([
    [10, 3, 800],
    [20, 2, 600],
    [30, 1, 400],
    [15, 4, 700]
])

# Synthetic user preference weights
user_weights = [0.5, 0.3, 0.2]

# Calculate Entropy weights
entropy = entropy_weights(cost_matrix)

# Combine Entropy and user weights
final_weights = blend_weights(
    cost_matrix,
    user_weights,
    lam=0.7
)

print("Entropy Weights:")
print(entropy)

print("\nFinal Combined Weights:")
print(final_weights)

print("\nSum of Entropy Weights:", np.sum(entropy))
print("Sum of Final Weights:", np.sum(final_weights))

assert np.all(entropy >= 0)
assert np.all(final_weights >= 0)

assert np.isclose(np.sum(final_weights), 1.0)

print("\nAll tests passed successfully!")

print("\nEDGE CASE TESTS")
print("----------------")

# Test 1: One constant criterion
matrix_1 = np.array([
    [10, 5, 100],
    [20, 5, 200],
    [30, 5, 300]
])

weights_1 = entropy_weights(matrix_1)

print("Test 1 - Constant criterion:")
print(weights_1)

assert np.isclose(weights_1[1], 0.0)


# Test 2: All criteria are constant
matrix_2 = np.array([
    [10, 5, 100],
    [10, 5, 100],
    [10, 5, 100]
])

user_weights_2 = [0.5, 0.3, 0.2]

weights_2 = blend_weights(
    matrix_2,
    user_weights_2,
    lam=0.7
)

print("\nTest 2 - All criteria constant:")
print(weights_2)

assert np.allclose(weights_2, user_weights_2)


# Test 3: Lambda = 1
weights_3 = blend_weights(
    cost_matrix,
    user_weights,
    lam=1
)

print("\nTest 3 - Lambda = 1:")
print(weights_3)

assert np.allclose(weights_3, entropy_weights(cost_matrix))


# Test 4: Lambda = 0
weights_4 = blend_weights(
    cost_matrix,
    user_weights,
    lam=0
)

print("\nTest 4 - Lambda = 0:")
print(weights_4)

assert np.allclose(
    weights_4,
    np.array(user_weights) / np.sum(user_weights)
)

print("\nAll edge case tests passed!")