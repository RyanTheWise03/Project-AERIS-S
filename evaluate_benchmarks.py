import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

HOUSES = [1, 2, 3, 4, 5, 11]
ALPHA = 0.9

TOU_TARIFF = np.array([
    0.08, 0.08, 0.08, 0.08, 0.08, 0.08,
    0.12, 0.12, 0.15, 0.15, 0.15, 0.15,
    0.15, 0.15, 0.15, 0.15, 0.15, 0.28,
    0.28, 0.28, 0.28, 0.28, 0.12, 0.08
], dtype=float)

USER_PROFILES = {
    "Cost-Oriented":    np.array([0.45, 0.20, 0.10, 0.10, 0.15]),
    "Comfort-Oriented": np.array([0.10, 0.10, 0.45, 0.10, 0.25]),
    "Balanced":         np.array([0.25, 0.20, 0.25, 0.15, 0.15]),
}

HOUSE_APPLIANCES = {
    1:  [("WasherDryer", 1800, 2, 7, 22, 18), ("WashingMachine", 1200, 2, 8, 22, 17), ("Dishwasher", 1500, 2, 9, 23, 20)],
    2:  [("WashingMachine", 1200, 2, 8, 22, 18), ("Dishwasher", 1500, 2, 9, 23, 20)],
    3:  [("Dryer", 2000, 2, 8, 22, 19), ("Dishwasher", 1500, 2, 9, 23, 20), ("WashingMachine", 1200, 2, 7, 22, 17)],
    4:  [("WashingMachine1", 1200, 2, 8, 22, 17), ("WashingMachine2", 1200, 2, 9, 23, 19)],
    5:  [("Dryer", 2000, 2, 8, 22, 19), ("WashingMachine", 1200, 2, 7, 22, 17), ("Dishwasher", 1500, 2, 9, 23, 20)],
    11: [("WashingMachine", 1200, 2, 8, 22, 18), ("Dishwasher", 1500, 2, 9, 23, 20)],
}

_DF_ALL_CACHE = None


def load_house_baseload(h_id: int) -> np.ndarray:
    global _DF_ALL_CACHE
    single_path = os.path.join(DATA_DIR, f"hourly_House{h_id}.csv")
    if os.path.exists(single_path):
        df = pd.read_csv(single_path)
    else:
        if _DF_ALL_CACHE is None:
            merged_path = os.path.join(DATA_DIR, "all_houses_clean.csv")
            if not os.path.exists(merged_path):
                merged_path = os.path.join(DATA_DIR, "all_houses_merged.csv")
            _DF_ALL_CACHE = pd.read_csv(merged_path)

        df_all = _DF_ALL_CACHE
        house_col = [c for c in df_all.columns if "house" in c.lower()][0]
        col_norm = (
            df_all[house_col]
            .astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
        )
        valid_tags = {str(h_id), f"house {h_id}", f"house_{h_id}", f"house{h_id}"}
        df = df_all[col_norm.isin(valid_tags)].copy()

    time_cols = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()]
    if time_cols:
        df = df.sort_values(time_cols[0])

    if "BaseLoad_W" in df.columns:
        return df["BaseLoad_W"].dropna().to_numpy(dtype=float)
    return (df["Aggregate"] - df["Shiftable_Total_W"]).dropna().to_numpy(dtype=float)


def ema_one_step_forecast(series: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    preds = np.zeros_like(series, dtype=float)
    preds[0] = series[0]
    for t in range(1, len(series)):
        preds[t] = alpha * series[t - 1] + (1.0 - alpha) * preds[t - 1]
    return preds


def compute_metrics_single(total_load_w: np.ndarray, starts: list, apps: list):
    cost = float(np.sum((total_load_w / 1000.0) * TOU_TARIFF))
    mean_load = float(np.mean(total_load_w))
    par = float(np.max(total_load_w) / mean_load) if mean_load > 0 else 0.0
    ramp = float(np.mean(np.abs(np.diff(total_load_w))))
    dev = float(sum(abs(s - app[5]) for s, app in zip(starts, apps)))
    return cost, par, dev, ramp


def entropy_topsis_select(candidates: list, base_load: np.ndarray, apps: list, w_user: np.ndarray,
                          lam: float = 0.5, prev_starts: list = None):
    cand_arr = np.array(candidates, dtype=int)
    m = cand_arr.shape[0]
    loads = np.tile(base_load, (m, 1))
    row_idx = np.arange(m)

    for idx, (_, power, dur, _, _, _) in enumerate(apps):
        starts_i = cand_arr[:, idx]
        for offset in range(dur):
            loads[row_idx, starts_i + offset] += power

    cost = (loads / 1000.0) @ TOU_TARIFF
    mean_load = loads.mean(axis=1)
    par = np.where(mean_load > 0, loads.max(axis=1) / mean_load, 0.0)
    r_arr = np.array([app[5] for app in apps], dtype=float)
    dev = np.abs(cand_arr - r_arr).sum(axis=1)
    ramp = np.abs(np.diff(loads, axis=1)).mean(axis=1)

    if prev_starts is None:
        rsc = np.zeros(m, dtype=float)
    else:
        prev_arr = np.array(prev_starts, dtype=float)
        w_arr = np.array([max(1, app[4] - app[2] - app[3]) for app in apps], dtype=float)
        rsc = (np.abs(cand_arr - prev_arr) / w_arr).sum(axis=1)

    X = np.column_stack([cost, par, dev, ramp, rsc])
    if m == 1:
        return candidates[0], 1.0, X[0]

    col_sums = X.sum(axis=0)
    P = np.where(col_sums > 0, X / np.where(col_sums > 0, col_sums, 1.0), 1.0 / m)
    P_safe = np.where(P > 0, P, 1.0)
    E = -np.sum(P * np.log(P_safe), axis=0) / np.log(m)
    d = 1.0 - E
    w_ent = d / d.sum() if d.sum() > 0 else w_user
    w = lam * w_ent + (1.0 - lam) * w_user

    norms = np.linalg.norm(X, axis=0)
    R = np.where(norms > 0, X / np.where(norms > 0, norms, 1.0), 0.0)
    V = R * w
    d_pos = np.linalg.norm(V - V.min(axis=0), axis=1)
    d_neg = np.linalg.norm(V - V.max(axis=0), axis=1)
    denom = d_pos + d_neg
    C = np.where(denom > 0, d_neg / denom, 1.0)
    best_idx = int(np.argmax(C))
    return candidates[best_idx], float(C[best_idx]), X[best_idx]


def generate_candidates(apps: list, fixed_starts: dict = None, current_hour: int = 0):
    fixed_starts = fixed_starts or {}
    domains = []
    for idx, (_, _, dur, a_i, b_i, _) in enumerate(apps):
        if idx in fixed_starts:
            domains.append([fixed_starts[idx]])
        else:
            earliest = max(a_i, current_hour)
            latest = b_i - dur
            domains.append([a_i] if earliest > latest else list(range(earliest, latest + 1)))
    cands = [[]]
    for dom in domains:
        cands = [c + [val] for c in cands for val in dom]
    return cands


def solve_milp_reference(base_load: np.ndarray, apps: list):
    n_apps = len(apps)
    var_offsets = []
    total_vars = 0
    for _, _, dur, a_i, b_i, _ in apps:
        var_offsets.append((total_vars, a_i, b_i - dur))
        total_vars += (b_i - dur - a_i + 1)
    p_peak_idx = total_vars
    total_vars += 1

    c = np.zeros(total_vars)
    integrality = np.ones(total_vars)
    integrality[p_peak_idx] = 0
    lb = np.zeros(total_vars)
    ub = np.ones(total_vars)
    ub[p_peak_idx] = np.inf

    for i, (_, power, dur, _, _, r_i) in enumerate(apps):
        offset, s_min, s_max = var_offsets[i]
        for k, s in enumerate(range(s_min, s_max + 1)):
            c[offset + k] = np.sum((power / 1000.0) * TOU_TARIFF[s:s + dur]) + 0.02 * abs(s - r_i)
    c[p_peak_idx] = 0.0005

    rows, rhs_l, rhs_u = [], [], []
    for i in range(n_apps):
        offset, s_min, s_max = var_offsets[i]
        row = np.zeros(total_vars)
        row[offset:offset + (s_max - s_min + 1)] = 1.0
        rows.append(row)
        rhs_l.append(1.0)
        rhs_u.append(1.0)

    for t in range(24):
        row = np.zeros(total_vars)
        row[p_peak_idx] = -1.0
        for i, (_, power, dur, _, _, _) in enumerate(apps):
            offset, s_min, s_max = var_offsets[i]
            for k, s in enumerate(range(s_min, s_max + 1)):
                if s <= t < s + dur:
                    row[offset + k] = power
        rows.append(row)
        rhs_l.append(-np.inf)
        rhs_u.append(-base_load[t])

    res = milp(c=c, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(np.array(rows), rhs_l, rhs_u))
    starts = []
    for i, (_, _, _, _, _, r_i) in enumerate(apps):
        offset, s_min, s_max = var_offsets[i]
        seg = res.x[offset:offset + (s_max - s_min + 1)] if res.success else []
        starts.append(s_min + int(np.argmax(seg)) if (len(seg) > 0 and np.max(seg) > 0.5) else r_i)
    return starts


def simulate_day(actual_base: np.ndarray, pred_base: np.ndarray, apps: list, strategy: str,
                 w_user: np.ndarray, lam: float = 0.5, delta: float = 0.10,
                 eps: float = 0.02, rsc_max: float = 0.25):
    t0 = time.perf_counter()
    cands = generate_candidates(apps)

    if strategy == "No-Schedule":
        starts = [app[5] for app in apps]
        resched_count = 0
    elif strategy == "Cheapest-Slot":
        starts = [
            min(range(a_i, b_i - dur + 1), key=lambda s: np.sum(TOU_TARIFF[s:s + dur]))
            for _, _, dur, a_i, b_i, _ in apps
        ]
        resched_count = 0
    elif strategy == "Static-TOPSIS":
        starts, _, _ = entropy_topsis_select(cands, pred_base, apps, w_user, lam)
        resched_count = 0
    elif strategy == "MILP":
        starts = solve_milp_reference(pred_base, apps)
        resched_count = 0
    else:
        starts, c_old, _ = entropy_topsis_select(cands, pred_base, apps, w_user, lam)
        resched_count = 0
        for h in range(1, 24):
            rel_err = abs(actual_base[h - 1] - pred_base[h - 1]) / max(1.0, actual_base[h - 1])
            if strategy == "AERIS-S" and rel_err <= delta:
                continue
            fixed = {idx: s for idx, s in enumerate(starts) if s < h}
            if len(fixed) == len(apps):
                continue
            hybrid_base = np.concatenate([actual_base[:h], pred_base[h:]])
            new_cands = generate_candidates(apps, fixed_starts=fixed, current_hour=h)
            cand_starts, c_new, m_cand = entropy_topsis_select(
                new_cands, hybrid_base, apps, w_user, lam, prev_starts=starts
            )
            if strategy == "Rolling-No-Stability":
                if cand_starts != starts:
                    starts = cand_starts
                    resched_count += 1
            else:
                if (c_new - c_old) > eps and m_cand[4] <= rsc_max and cand_starts != starts:
                    starts = cand_starts
                    c_old = c_new
                    resched_count += 1

    final_load = actual_base.copy()
    for s, (_, power, dur, _, _, _) in zip(starts, apps):
        final_load[s:s + dur] += power
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cost, par, dev, ramp = compute_metrics_single(final_load, starts, apps)
    return {
        "Cost": cost, "PAR": par, "Deviation_h": dev,
        "Ramp_W": ramp, "Reschedules": resched_count, "Time_ms": elapsed_ms
    }


def main():
    t_start = time.perf_counter()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    strategies = ["No-Schedule", "Cheapest-Slot", "Static-TOPSIS", "Rolling-No-Stability", "AERIS-S", "MILP"]
    bench_rows, profile_rows, sens_rows = [], [], []

    for h_id in HOUSES:
        t_h = time.perf_counter()
        base = load_house_baseload(h_id)
        preds = ema_one_step_forecast(base, alpha=ALPHA)

        test_start = int(0.8 * len(base))
        test_base = base[test_start:]
        test_preds = preds[test_start:]
        n_days = len(test_base) // 24
        apps = HOUSE_APPLIANCES[h_id]

        for st in strategies:
            day_res = [
                simulate_day(test_base[d*24:(d+1)*24], test_preds[d*24:(d+1)*24], apps, st, USER_PROFILES["Balanced"])
                for d in range(n_days)
            ]
            avg = pd.DataFrame(day_res).mean().to_dict()
            avg["House"] = f"House {h_id}"
            avg["Strategy"] = st
            bench_rows.append(avg)

        for p_name, w_u in USER_PROFILES.items():
            day_res = [
                simulate_day(test_base[d*24:(d+1)*24], test_preds[d*24:(d+1)*24], apps, "AERIS-S", w_u)
                for d in range(n_days)
            ]
            avg = pd.DataFrame(day_res).mean().to_dict()
            avg["House"] = f"House {h_id}"
            avg["Profile"] = p_name
            profile_rows.append(avg)

        for delta_v in [0.05, 0.10, 0.15, 0.20]:
            day_res = [
                simulate_day(test_base[d*24:(d+1)*24], test_preds[d*24:(d+1)*24], apps, "AERIS-S",
                             USER_PROFILES["Balanced"], delta=delta_v)
                for d in range(n_days)
            ]
            avg = pd.DataFrame(day_res).mean().to_dict()
            avg["House"] = f"House {h_id}"
            avg["Parameter"] = f"delta={delta_v}"
            sens_rows.append(avg)

        print(f"House {h_id} done ({n_days} test days) in {time.perf_counter() - t_h:.2f}s")

    pd.DataFrame(bench_rows).to_csv(os.path.join(RESULTS_DIR, "benchmark_comparison_summary.csv"), index=False)
    pd.DataFrame(profile_rows).to_csv(os.path.join(RESULTS_DIR, "user_profiles_comparison.csv"), index=False)
    pd.DataFrame(sens_rows).to_csv(os.path.join(RESULTS_DIR, "sensitivity_analysis.csv"), index=False)
    print(f"All completed in {time.perf_counter() - t_start:.2f}s. CSV files saved in results/.")


if __name__ == "__main__":
    main()