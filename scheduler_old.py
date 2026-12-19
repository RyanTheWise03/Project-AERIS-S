import itertools
import numpy as np
import pandas as pd
from entropy import blend_weights
from topsis import topsis_cost

def build_tariff():
    return np.array([0.12]*7 + [0.20]*6 + [0.32]*5 + [0.20]*4 + [0.12]*2)

def load_profile(base_load_w, starts, appliances, horizon=24):
    load = np.asarray(base_load_w, dtype=float).copy()
    for app, start in zip(appliances, starts):
        for k in range(app["duration_h"]):
            t = start+k
            if 0 <= t < horizon:
                load[t] += app["power_w"]
    return load

def metrics(load, tariff, appliances, starts, previous_starts=None):
    energy_kwh = load/1000.0  # hourly mean W -> kWh for one-hour slots
    cost = float(np.sum(energy_kwh*tariff))
    mean_load = float(np.mean(load))
    par = float(np.max(load)/mean_load) if mean_load > 0 else 0.0
    ramp = float(np.mean(np.abs(np.diff(load)))) if len(load)>1 else 0.0
    pref = float(sum(a["preference_weight"]*abs(s-a["preferred_start"])
                     for a, s in zip(appliances, starts)))
    rsc = 0.0
    if previous_starts is not None:
        rsc = float(sum(abs(s-old)/max(a["latest"]-a["earliest"], 1)
                        for a, s, old in zip(appliances, starts, previous_starts)))
    return np.array([cost, par, pref, ramp, rsc]), {
        "cost": cost, "PAR": par, "ramp_W": ramp,
        "preference_deviation_h": pref, "RSC": rsc
    }

def schedule(base_load_w, appliances, tariff=None, max_power_w=5000,
             user_weights=(.4,.3,.2,.1,.1), previous_starts=None):
    """Greedy, least-flexible-first candidate scheduler. Not globally optimal."""
    tariff = build_tariff() if tariff is None else np.asarray(tariff, dtype=float)
    order = sorted(appliances, key=lambda a: (a["latest"]-a["earliest"], -a["power_w"]))
    placed, starts = [], []
    for app in order:
        alternatives = []
        for start in range(app["earliest"], app["latest"]-app["duration_h"]+1):
            trial_apps = placed+[app]
            trial_starts = starts+[start]
            load = load_profile(base_load_w, trial_starts, trial_apps)
            if np.max(load) > max_power_w:
                continue
            old = previous_starts[len(starts)] if previous_starts and len(previous_starts)>len(starts) else None
            # Evaluate all currently placed appliances. For first placement criteria remain provisional.
            prev = None
            mat, _ = metrics(load, tariff, trial_apps, trial_starts, prev)
            alternatives.append((start, mat))
        if not alternatives:
            raise RuntimeError(f"No feasible start time for {app['name']}")
        M = np.vstack([x[1] for x in alternatives])
        # Include incumbent schedule if supplied and legal for this device.
        user_w = np.asarray(user_weights, dtype=float)
        weights = blend_weights(M, user_w, lam=.7)
        scores = topsis_cost(M, weights)
        best_idx = int(np.argmax(scores))
        chosen = alternatives[best_idx][0]
        placed.append(app)
        starts.append(chosen)
    final_load = load_profile(base_load_w, starts, placed)
    final_metrics, detail = metrics(final_load, tariff, placed, starts)
    result = pd.DataFrame({
        "Appliance": [a["name"] for a in placed],
        "Start_hour": starts,
        "Duration_h": [a["duration_h"] for a in placed],
        "Power_W": [a["power_w"] for a in placed],
    })
    return result, final_load, detail
