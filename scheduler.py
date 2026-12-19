
import numpy as np
import pandas as pd

from entropy import blend_weights
from topsis import topsis_cost


def build_tariff():
    """Synthetic 24-hour tariff."""
    return np.array(
        [0.12]*7 + [0.20]*6 + [0.32]*5 + [0.20]*4 + [0.12]*2,
        dtype=float
    )


def _hour(x):
    return isinstance(x, (int, np.integer)) or (
        isinstance(x, (float, np.floating))
        and np.isfinite(x)
        and float(x).is_integer()
    )


def validate_appliances(appliances, horizon=24):
    required = (
        "name", "earliest", "latest", "duration_h",
        "power_w", "preferred_start", "preference_weight"
    )

    names = set()

    for a in appliances:
        missing = [k for k in required if k not in a]
        if missing:
            raise ValueError(f"Missing fields: {missing}")

        name = a["name"]

        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"Invalid or duplicate appliance name: {name}")

        names.add(name)

        for k in ("earliest", "latest", "duration_h", "preferred_start"):
            if not _hour(a[k]):
                raise ValueError(f"{k} for {name} must be an integer.")

        e, l, d, p = map(
            int,
            (a["earliest"], a["latest"], a["duration_h"], a["preferred_start"])
        )

        if d <= 0 or not (0 <= e < l <= horizon) or e + d > l:
            raise ValueError(f"Infeasible time window for {name}.")

        if not e <= p <= l - d:
            raise ValueError(f"Invalid preferred_start for {name}.")

        power = float(a["power_w"])
        weight = float(a["preference_weight"])

        if not np.isfinite(power) or power < 0:
            raise ValueError(f"Invalid power for {name}.")

        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid preference weight for {name}.")


def normalize_previous_starts(appliances, previous_starts):
    if previous_starts is None:
        return {}

    names = {a["name"] for a in appliances}

    if isinstance(previous_starts, dict):
        unknown = set(previous_starts) - names
        if unknown:
            raise ValueError(f"Unknown appliance names: {sorted(unknown)}")
        result = dict(previous_starts)

    elif isinstance(previous_starts, (list, tuple)):
        if len(previous_starts) != len(appliances):
            raise ValueError("previous_starts length must match appliances.")

        result = {
            a["name"]: s
            for a, s in zip(appliances, previous_starts)
            if s is not None
        }

    else:
        raise TypeError("previous_starts must be dict, list, tuple, or None.")

    for name, start in result.items():
        if not _hour(start):
            raise ValueError(f"Invalid previous start for {name}.")
        result[name] = int(start)

    return result


def load_profile(base_load_w, starts, appliances, horizon=None):
    load = np.asarray(base_load_w, dtype=float).copy()

    horizon = len(load) if horizon is None else horizon

    if load.ndim != 1 or len(load) != horizon:
        raise ValueError("Base load length must equal horizon.")

    for a, start in zip(appliances, starts):
        for t in range(int(start), min(int(start) + int(a["duration_h"]), horizon)):
            if t >= 0:
                load[t] += float(a["power_w"])

    return load


def metrics(load, tariff, appliances, starts, previous_starts=None):
    load = np.asarray(load, dtype=float)
    tariff = np.asarray(tariff, dtype=float)
    starts = list(starts)

    if load.ndim != 1 or tariff.ndim != 1 or len(load) != len(tariff):
        raise ValueError("Invalid load or tariff.")

    if len(starts) != len(appliances):
        raise ValueError("starts length must match appliances.")

    cost = float(np.sum((load / 1000.0) * tariff))

    mean_load = float(np.mean(load))
    par = float(np.max(load) / mean_load) if mean_load > 0 else 0.0

    ramp = (
        float(np.mean(np.abs(np.diff(load))))
        if len(load) > 1 else 0.0
    )

    preference = float(sum(
        float(a["preference_weight"]) *
        abs(int(s) - int(a["preferred_start"]))
        for a, s in zip(appliances, starts)
    ))

    deviations = []

    if previous_starts is not None:
        for a, s, old in zip(appliances, starts, previous_starts):
            if old is not None:
                flexibility = max(
                    int(a["latest"]) -
                    int(a["duration_h"]) -
                    int(a["earliest"]),
                    1
                )

                deviations.append(abs(int(s) - int(old)) / flexibility)

    rsc = float(np.mean(deviations)) if deviations else 0.0

    return np.array([cost, par, preference, ramp, rsc]), {
        "cost": cost,
        "PAR": par,
        "ramp_W": ramp,
        "preference_deviation_h": preference,
        "RSC": rsc
    }


def schedule(
    base_load_w,
    appliances,
    tariff=None,
    max_power_w=None,
    user_weights=(0.4, 0.3, 0.2, 0.1, 0.1),
    previous_starts=None,
    improvement_epsilon=0.02,
    max_rsc=0.25
):
    base = np.asarray(base_load_w, dtype=float)

    if (
        base.ndim != 1 or len(base) < 1
        or not np.all(np.isfinite(base))
        or np.any(base < 0)
    ):
        raise ValueError("Invalid base_load_w.")

    H = len(base)
    validate_appliances(appliances, H)

    if tariff is None:
        if H != 24:
            raise ValueError("Supply tariff for non-24-hour horizon.")
        tariff = build_tariff()

    tariff = np.asarray(tariff, dtype=float)

    if (
        tariff.ndim != 1 or len(tariff) != H
        or not np.all(np.isfinite(tariff))
        or np.any(tariff < 0)
    ):
        raise ValueError("Invalid tariff.")

    uw = np.asarray(user_weights, dtype=float)

    if (
        uw.shape != (5,) or not np.all(np.isfinite(uw))
        or np.any(uw < 0) or uw.sum() <= 1e-12
    ):
        raise ValueError("Invalid user_weights.")

    if not np.isfinite(improvement_epsilon) or improvement_epsilon < 0:
        raise ValueError("Invalid improvement_epsilon.")

    if max_rsc is not None and (
        not np.isfinite(max_rsc) or max_rsc < 0
    ):
        raise ValueError("Invalid max_rsc.")

    if max_power_w is not None and (
        not np.isfinite(max_power_w) or max_power_w <= 0
    ):
        raise ValueError("Invalid max_power_w.")

    prev = normalize_previous_starts(appliances, previous_starts)

    placed = sorted(
        appliances,
        key=lambda a: int(a["latest"]) -
        int(a["duration_h"]) - int(a["earliest"])
    )

    prev_complete = len(prev) == len(placed)

    prev_feasible = False
    prev_load = None
    prev_criteria = None
    prev_detail = {}

    if prev_complete:
        old = [prev[a["name"]] for a in placed]

        prev_feasible = all(
            int(a["earliest"]) <= s <=
            int(a["latest"]) - int(a["duration_h"])
            for a, s in zip(placed, old)
        )

        if prev_feasible:
            prev_load = load_profile(base, old, placed, H)

            if max_power_w is not None and np.max(prev_load) > max_power_w:
                prev_feasible = False
                prev_load = None
            else:
                prev_criteria, prev_detail = metrics(
                    prev_load, tariff, placed, old, old
                )

    chosen = {}
    stability_limit_exceeded = False

    for app in placed:
        e = int(app["earliest"])
        last = int(app["latest"]) - int(app["duration_h"])

        alternatives = []

        for start in range(e, last + 1):
            trial = [
                chosen[a["name"]] if a["name"] in chosen
                else start if a["name"] == app["name"]
                else int(a["preferred_start"])
                for a in placed
            ]

            trial_load = load_profile(base, trial, placed, H)

            if max_power_w is not None and np.max(trial_load) > max_power_w:
                continue

            old_list = [prev.get(a["name"]) for a in placed]

            crit, _ = metrics(
                trial_load, tariff, placed, trial, old_list
            )

            alternatives.append((start, crit))

        if not alternatives:
            raise RuntimeError(
                f"No feasible candidate start for {app['name']}."
            )

        matrix = np.asarray(
            [x[1] for x in alternatives], dtype=float
        )

        weights = blend_weights(matrix, uw, lam=0.7)
        scores = topsis_cost(matrix, weights)

        best = int(np.argmax(scores))

        if prev_feasible and app["name"] in prev and max_rsc is not None:
            old_start = prev[app["name"]]
            flex = max(last - e, 1)

            stable = [
                i for i, (s, _) in enumerate(alternatives)
                if abs(s - old_start) / flex <= max_rsc
            ]

            if stable:
                best = max(stable, key=lambda i: scores[i])
            else:
                stability_limit_exceeded = True

        selected = alternatives[best][0]

        if prev_feasible and app["name"] in prev:
            old_indices = [
                i for i, (s, _) in enumerate(alternatives)
                if s == prev[app["name"]]
            ]

            if old_indices:
                local_gain = scores[best] - scores[old_indices[0]]

                if local_gain <= improvement_epsilon:
                    selected = prev[app["name"]]

        chosen[app["name"]] = int(selected)

    cand_starts = [chosen[a["name"]] for a in placed]
    cand_load = load_profile(base, cand_starts, placed, H)

    cand_prev = [prev.get(a["name"]) for a in placed]

    cand_criteria, candidate_detail = metrics(
        cand_load, tariff, placed, cand_starts, cand_prev
    )

    if max_power_w is not None and np.max(cand_load) > max_power_w:
        raise RuntimeError("Candidate violates max_power_w.")

    # Preserve candidate metrics before deciding whether to accept.
    candidate_detail = candidate_detail.copy()

    accepted = True
    reason = "No complete feasible previous schedule."
    global_improvement = None
    improvement_by_criterion = {}

    if prev_feasible:
        if max_rsc is not None and candidate_detail["RSC"] > max_rsc:
            accepted = False
            reason = "Rejected: global RSC exceeds max_rsc."

        else:
            gw = uw[:4]

            if gw.sum() <= 1e-12:
                raise ValueError("At least one of first four weights must be positive.")

            gw = gw / gw.sum()

            scale = np.maximum(
                np.maximum(
                    np.abs(prev_criteria[:4]),
                    np.abs(cand_criteria[:4])
                ),
                1e-9
            )

            improvement = (
                prev_criteria[:4] - cand_criteria[:4]
            ) / scale

            improvement_by_criterion = {
                "cost_improvement": float(improvement[0]),
                "PAR_improvement": float(improvement[1]),
                "preference_improvement": float(improvement[2]),
                "ramp_improvement": float(improvement[3])
            }

            global_improvement = float(np.sum(gw * improvement))

            accepted = global_improvement > improvement_epsilon

            reason = (
                "Accepted: global improvement exceeds epsilon."
                if accepted else
                "Rejected: global improvement is insufficient."
            )

    if accepted:
        final_load = cand_load.copy()
        final_starts = cand_starts.copy()
        final_detail = candidate_detail.copy()

    else:
        final_load = prev_load.copy()
        final_starts = [prev[a["name"]] for a in placed]

        _, final_detail = metrics(
            final_load, tariff, placed, final_starts, final_starts
        )

    changed = [
        a["name"]
        for a, s in zip(placed, final_starts)
        if a["name"] in prev and s != prev[a["name"]]
    ]

    result = pd.DataFrame({
        "Appliance": [a["name"] for a in placed],
        "Start_hour": final_starts,
        "Duration_h": [int(a["duration_h"]) for a in placed],
        "Power_W": [float(a["power_w"]) for a in placed]
    })

    final_detail.update({
        "candidate_RSC": candidate_detail["RSC"],
        "final_RSC": final_detail["RSC"],
        "candidate_cost": candidate_detail["cost"],
        "candidate_PAR": candidate_detail["PAR"],
        "candidate_ramp_W": candidate_detail["ramp_W"],
        "candidate_preference_deviation_h": candidate_detail["preference_deviation_h"],
        "previous_cost": prev_detail.get("cost", np.nan),
        "previous_PAR": prev_detail.get("PAR", np.nan),
        "previous_ramp_W": prev_detail.get("ramp_W", np.nan),
        "previous_preference_deviation_h": prev_detail.get("preference_deviation_h", np.nan),
        "improvement_by_criterion": improvement_by_criterion,
        "reschedule_count": len(changed),
        "changed_appliances": changed,
        "stability_limit_exceeded": stability_limit_exceeded,
        "accepted_new_schedule": accepted,
        "decision_reason": reason,
        "global_improvement": global_improvement
    })

    return result, final_load, final_detail
