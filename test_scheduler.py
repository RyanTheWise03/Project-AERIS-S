import numpy as np
from scheduler import schedule

appliances = [
    {
        "name": "Washing Machine",
        "earliest": 8,
        "latest": 20,
        "duration_h": 2,
        "power_w": 500,
        "preferred_start": 10,
        "preference_weight": 1.0
    },
    {
        "name": "Dishwasher",
        "earliest": 12,
        "latest": 23,
        "duration_h": 2,
        "power_w": 700,
        "preferred_start": 18,
        "preference_weight": 1.0
    },
    {
        "name": "Tumble Dryer",
        "earliest": 14,
        "latest": 24,
        "duration_h": 2,
        "power_w": 1200,
        "preferred_start": 21,
        "preference_weight": 1.0
    }
]

base_load = np.full(24, 400.0)

print("TEST 1: Initial scheduling")
print("--------------------------")

result1, load1, detail1 = schedule(
    base_load,
    appliances
)

print(result1)
print(detail1)

previous = {
    row["Appliance"]: int(row["Start_hour"])
    for _, row in result1.iterrows()
}

print("\nPrevious schedule:")
print(previous)

print("\nTEST 2: Stability-aware rescheduling")
print("------------------------------------")

result2, load2, detail2 = schedule(
    base_load,
    appliances,
    previous_starts=previous,
    improvement_epsilon=0.02,
    max_rsc=0.25
)

print(result2)
print(detail2)

assert len(result2) == len(appliances)
assert np.max(load2) <= 5000
assert detail2["RSC"] <= 0.25 + 1e-9

print("\nAll scheduler tests passed!")

print("\nTEST 3: Rescheduling from a poor previous schedule")
print("----------------------------------------------------")

poor_previous = {
    "Washing Machine": 8,
    "Dishwasher": 12,
    "Tumble Dryer": 14
}

result3, load3, detail3 = schedule(
    base_load,
    appliances,
    previous_starts=poor_previous,
    improvement_epsilon=0.0,
    max_rsc=0.25
)

print("Previous schedule:")
print(poor_previous)

print("\nNew schedule:")
print(result3)

print("\nNew metrics:")
print(detail3)

print("\nRescheduled appliances:")
print(detail3["changed_appliances"])

assert len(result3) == len(appliances)
assert np.max(load3) <= 5000

print("\nTest 3 completed successfully!")


print("\nTEST 4: Small rescheduling under stability constraint")
print("-----------------------------------------------------")

small_change_previous = {
    "Washing Machine": 17,
    "Dishwasher": 20,
    "Tumble Dryer": 22
}

result4, load4, detail4 = schedule(
    base_load,
    appliances,
    previous_starts=small_change_previous,
    improvement_epsilon=0.0,
    max_rsc=0.25
)

print("Previous schedule:")
print(small_change_previous)

print("\nNew schedule:")
print(result4)

print("\nMetrics:")
print(detail4)