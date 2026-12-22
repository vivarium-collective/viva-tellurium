"""Solver-setting knobs on run_trajectory / TelluriumTrajectoryStep.

The one-shot trajectory path (what inflect-sim-core's simulate() runs an SBML
model through) used to fix CVODE's tolerances and leave max_steps / the
integrator unreachable, so a stiff model that tripped the solver hard-failed
with no way to retune it. These tests pin the new knobs AND that their defaults
reproduce the previous fixed configuration.
"""
import pytest
import tellurium as te
from process_bigraph import allocate_core
from viva_tellurium.processes import run_trajectory, TelluriumTrajectoryStep


@pytest.fixture
def core():
    c = allocate_core()
    c.register_link("TelluriumTrajectoryStep", TelluriumTrajectoryStep)
    return c


# A stiff-ish oscillator; over one period P returns near its start.
OSC = """
model osc
  P = 10; W = 10
  J1: -> P; kg*P
  J2: P -> W; kc*P*W
  J3: W -> ; kd*W
  kg = 1.0; kc = 0.1; kd = 1.0
end
"""


@pytest.fixture(scope="module")
def sbml():
    return te.antimonyToSBML(OSC)


def test_run_trajectory_defaults_preserved(sbml):
    """Omitting every solver kwarg runs exactly as before (explicit old defaults match)."""
    base, _ = run_trajectory(sbml, duration=20, n_points=11, observables=["P", "W"])
    explicit, _ = run_trajectory(
        sbml, duration=20, n_points=11, observables=["P", "W"],
        rel_tol=1e-6, abs_tol=1e-10, max_steps=None, integrator="cvode",
    )
    assert base["P"] == explicit["P"]
    assert base["W"] == explicit["W"]


def test_max_steps_reaches_the_integrator(sbml):
    """A tiny max_steps makes CVODE give up — proof the knob reaches the solver."""
    with pytest.raises(RuntimeError, match="mxstep|CV_TOO_MUCH_WORK"):
        run_trajectory(sbml, duration=20, n_points=11, observables=["P"], max_steps=1)
    # And a generous ceiling leaves the run intact.
    ok, _ = run_trajectory(sbml, duration=20, n_points=11, observables=["P"], max_steps=100000)
    assert len(ok["P"]) == 11


def test_non_cvode_integrator_skips_cvode_tolerances(sbml):
    """A non-CVODE integrator is selected and does not error on the CVODE-only knobs."""
    out, _ = run_trajectory(
        sbml, duration=5, n_points=3, observables=["P"],
        integrator="gillespie", rel_tol=1e-6, abs_tol=1e-10,
    )
    assert len(out["P"]) == 3


def test_step_forwards_solver_config(monkeypatch, sbml, core):
    """TelluriumTrajectoryStep threads every solver key into run_trajectory."""
    seen = {}

    def _capture(src, **kw):
        seen.update(kw)
        seen["src"] = src
        return {"time": [0.0, 1.0], "P": [10.0, 9.0]}, 0.01

    monkeypatch.setattr("viva_tellurium.processes.run_trajectory", _capture)
    step = TelluriumTrajectoryStep(core=core, config={
        "model_source": sbml, "duration": 20.0, "n_points": 11,
        "observables": ["P"], "parameters": {},
        "integrator": "cvode", "relative_tolerance": 1e-4,
        "absolute_tolerance": 1e-8, "max_steps": 50000,
    })
    step.update({})
    assert seen["rel_tol"] == pytest.approx(1e-4)
    assert seen["abs_tol"] == pytest.approx(1e-8)
    assert seen["max_steps"] == 50000
    assert seen["integrator"] == "cvode"


def test_step_defaults_mean_roadrunner_default_max_steps(monkeypatch, sbml, core):
    """The schema default max_steps (-1) forwards as None = leave roadrunner's default."""
    seen = {}

    def _capture(src, **kw):
        seen.update(kw)
        return {"time": [0.0], "P": [10.0]}, 0.0

    monkeypatch.setattr("viva_tellurium.processes.run_trajectory", _capture)
    step = TelluriumTrajectoryStep(core=core, config={
        "model_source": sbml, "duration": 20.0, "n_points": 11,
        "observables": ["P"], "parameters": {},
    })
    step.update({})
    assert seen["max_steps"] is None
    assert seen["rel_tol"] == pytest.approx(1e-6)
    assert seen["abs_tol"] == pytest.approx(1e-10)
    assert seen["integrator"] == "cvode"
