"""Unit tests for all 6 replay rules in feeder24/simulator.py."""
import numpy as np
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulator import simulate_station_day


def _zeros_plan(n_feeders: int) -> np.ndarray:
    return np.zeros((n_feeders, 24), dtype=np.int32)


def test_rule1_unserved_load_cost():
    demand = np.full((2, 24), 2.0)
    avail = np.full(24, 10.0)
    plan = _zeros_plan(2)
    plan[0, 5] = 1
    res = simulate_station_day(
        demand, avail, plan,
        priority_weight=np.array([1.5, 3.0]),
        critical=np.array([0, 0]),
    )
    assert res.unserved_cost == pytest.approx(2.0 * 1.5)
    assert res.overload_hours == 0
    assert res.total_cost == pytest.approx(3.0)


def test_rule2_overload_kills_entire_station_including_critical():
    # Feeder 0 is critical (weight 10), Feeder 1 is non-critical (weight 1)
    demand = np.full((2, 24), 5.0)
    avail = np.full(24, 12.0)
    avail[10] = 9.0  # 5 + 5 = 10 > 9 -> overload at hour 10
    plan = _zeros_plan(2)
    res = simulate_station_day(
        demand, avail, plan,
        priority_weight=np.array([10.0, 1.0]),
        critical=np.array([1, 0]),
    )
    assert res.overload_hours == 1
    assert res.overload_cost == pytest.approx(5.0 * 10.0 + 5.0 * 1.0)
    assert res.total_cost == pytest.approx(55.0)


def test_rule3_pickup_surge_capped_at_3_and_triggers_overload():
    # Feeder 0 shed for 4 hours (0..3), returns at hour 4 with k=3 (1 + 0.12*3 = 1.36)
    # Note: 4 consecutive shed hours also pays Rule 6 penalty (4-2)*15 = 30
    demand = np.zeros((2, 24))
    demand[0, :] = 5.0
    demand[1, :] = 5.0
    avail = np.full(24, 20.0)
    # Normal sum at h=4 is 10.0, with pickup 5*1.36 + 5 = 11.8
    avail[4] = 11.5  # Tight enough to overload ONLY because of pickup!
    plan = _zeros_plan(2)
    plan[0, 0:4] = 1
    res = simulate_station_day(
        demand, avail, plan,
        priority_weight=np.array([1.0, 2.0]),
        critical=np.array([0, 0]),
    )
    assert res.overload_hours == 1  # hour 4 overloaded due to 1.36x pickup
    assert res.unserved_cost == pytest.approx(4 * 5.0 * 1.0)
    assert res.overload_cost == pytest.approx(5.0 * 1.0 + 5.0 * 2.0)
    assert res.consec_limit_penalty == pytest.approx(30.0)


def test_rule3_overload_does_not_increment_k():
    # Hour 0 overloads (not shed), hour 1 has normal demand (no pickup)
    demand = np.full((2, 24), 5.0)
    avail = np.full(24, 10.5)
    avail[0] = 8.0  # Hour 0 overloads
    plan = _zeros_plan(2)
    res = simulate_station_day(
        demand, avail, plan,
        priority_weight=np.array([1.0, 1.0]),
        critical=np.array([0, 0]),
    )
    # If hour 0 overload had counted towards k, hour 1 draw would be 10*(1.12)=11.2 > 10.5
    assert res.overload_hours == 1


def test_rule4_critical_shed_ignored_and_penalized_30():
    demand = np.full((2, 24), 2.0)
    avail = np.full(24, 10.0)
    plan = _zeros_plan(2)
    plan[0, 3] = 1  # Shedding critical feeder
    res = simulate_station_day(
        demand, avail, plan,
        priority_weight=np.array([10.0, 1.0]),
        critical=np.array([1, 0]),
    )
    assert res.critical_penalty == pytest.approx(30.0)
    assert res.effective_shed_hours == 0
    assert res.unserved_cost == pytest.approx(0.0)
    assert res.total_cost == pytest.approx(30.0)


def test_rule5_and_rule6_daily_and_consecutive_penalties():
    # Shed feeder 0 for 7 hours: hours 0,1,2 (3 consec -> +15), 5,6 (2 consec), 10,11 (2 consec)
    # Total 7 hours -> 1 extra daily hour -> +15
    demand = np.full((1, 24), 1.0)
    avail = np.full(24, 10.0)
    plan = _zeros_plan(1)
    for h in [0, 1, 2, 5, 6, 10, 11]:
        plan[0, h] = 1
    res = simulate_station_day(
        demand, avail, plan,
        priority_weight=np.array([1.0]),
        critical=np.array([0]),
    )
    assert res.unserved_cost == pytest.approx(7.0)
    assert res.daily_limit_penalty == pytest.approx(15.0)
    assert res.consec_limit_penalty == pytest.approx(15.0)
    assert res.total_cost == pytest.approx(37.0)
