"""Unit tests for Task C MILP optimizer."""
import numpy as np
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimizer import solve_station_day, solve_station_day_greedy
from simulator import simulate_station_day


def test_optimizer_respects_critical_and_avoids_pickup_overload():
    # 3 feeders: F0 critical (4 MW), F1 residential (5 MW, w=1), F2 commercial (5 MW, w=2)
    # Available = 10 MW in hour 5 (total demand = 14 MW -> must shed at least 4 MW)
    # Available = 14.5 MW in hour 6: if F1 (5 MW) is shed at hour 5, at hour 6 it returns with
    # 5 * 1.12 = 5.6 MW -> total = 4 + 5.6 + 5 = 14.6 > 14.5!
    # An optimizer that models pickup surge will either shed F1 at hour 6 too OR keep headroom!
    demand = np.zeros((3, 24))
    demand[0, :] = 4.0
    demand[1, :] = 5.0
    demand[2, :] = 5.0
    avail = np.full(24, 20.0)
    avail[5] = 10.0
    avail[6] = 14.5

    weights = np.array([10.0, 1.0, 2.0])
    crit = np.array([1, 0, 0])

    plan = solve_station_day(demand, demand, avail, weights, crit, safety_margin=0.0, p90_blend=0.0)
    assert np.all(plan[0, :] == 0)  # Never shed critical

    res = simulate_station_day(demand, avail, plan, weights, crit)
    assert res.overload_hours == 0
    assert res.critical_penalty == 0.0
    assert res.daily_limit_penalty == 0.0
    assert res.consec_limit_penalty == 0.0


def test_optimizer_beats_greedy_on_multi_hour_pickup():
    rng = np.random.default_rng(7)
    demand = rng.uniform(2.0, 6.0, size=(6, 24))
    weights = np.array([10.0, 1.0, 1.0, 1.5, 2.0, 3.0])
    crit = np.array([1, 0, 0, 0, 0, 0])
    # Realistic peak-hour shortage (hours 10..21 tight at 82%, rest sufficient)
    avail = demand.sum(axis=0) * 1.15
    avail[10:22] = demand[:, 10:22].sum(axis=0) * 0.80

    plan_milp = solve_station_day(demand, demand, avail, weights, crit, safety_margin=0.0, p90_blend=0.0)
    plan_greedy = solve_station_day_greedy(demand, avail, weights, crit)

    res_milp = simulate_station_day(demand, avail, plan_milp, weights, crit)
    res_greedy = simulate_station_day(demand, avail, plan_greedy, weights, crit)
    assert res_milp.total_cost <= res_greedy.total_cost
    assert res_milp.overload_hours == 0
