"""run_trajectory() + TelluriumTrajectoryStep: a full SBML trajectory, reusable
as a function and as a composable process-bigraph Step (so an engine run can
execute inside a Composite)."""
import numpy as np
import pytest
import tellurium as te

from viva_tellurium import run_trajectory, TelluriumTrajectoryStep

ANT = """model m
  S1 = 10
  S2 = 0
  k1 = 0.3
  J1: S1 -> S2; k1*S1
end"""
SBML = te.antimonyToSBML(ANT)


def test_run_trajectory_reports_concentrations_and_decay():
    results, wall = run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1", "S2"])
    assert len(results["time"]) == 11 and results["time"][0] == 0.0
    assert abs(results["S1"][-1] - 10 * np.exp(-3)) < 0.02   # 0.498
    assert abs(results["S2"][-1] - (10 - 10 * np.exp(-3))) < 0.02
    assert wall >= 0.0


def test_run_trajectory_parameter_override():
    base, _ = run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1"])
    faster, _ = run_trajectory(SBML, duration=10.0, n_points=11, observables=["S1"],
                               parameters={"k1": 0.6})
    assert faster["S1"][-1] < base["S1"][-1]   # faster decay leaves less S1


def test_run_trajectory_unknown_observable_is_value_error():
    with pytest.raises(ValueError):
        run_trajectory(SBML, duration=10.0, n_points=11, observables=["bogus"])


def test_run_trajectory_unreadable_model_is_value_error():
    with pytest.raises(ValueError):
        run_trajectory("not sbml", duration=10.0, n_points=11, observables=["S1"])


def test_step_runs_inside_a_composite_and_profiles():
    from process_bigraph import Composite
    from bigraph_schema import allocate_core

    core = allocate_core()
    core.register_link("TelluriumTrajectoryStep", TelluriumTrajectoryStep)
    doc = {
        "result": {},
        "engine": {
            "_type": "step", "address": "local:TelluriumTrajectoryStep",
            "config": {"model_source": SBML, "duration": 10.0, "n_points": 11,
                       "observables": ["S1", "S2"], "parameters": {}},
            "outputs": {"result": ["result"]},
        },
    }
    comp = Composite({"state": doc}, core=core)
    comp._profile_per_process = True
    comp.run(10.0)
    rep = comp.state["result"]
    assert "results" in rep and abs(rep["results"]["S1"][-1] - 10 * np.exp(-3)) < 0.02
    ts = comp.timing_summary()
    assert ts.total > 0 and ts.per_process   # the step shows up in the profile
