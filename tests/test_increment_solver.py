"""An external displacement must satisfy the same constraints and equilibrium."""

import fedoo as fd
from fedoo.core.increment import FieldLoader, IncrementAssembly, displacement_data
import numpy as np
import pytest


def plate():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(5, 5, elm_type="tri3")
    material = fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)
    a = fd.Assembly.create(fd.weakform.StressEquilibrium(material), mesh, n_elm_gp=1)
    p = fd.problem.NonLinear(a)
    p.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0)
    p.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 0.01)
    p.set_solver("direct_scipy")
    p.set_nr_criterion("Force")
    return p


def solve(p, solver=None, adaptive=False, **options):
    p.nlsolve(
        dt=0.5,
        tmax=1.0,
        update_dt=adaptive,
        tol_nr=1e-8,
        print_info=0,
        increment_solver=solver,
        **options,
    )
    return p.get_dof_solution().copy()


class Trial:
    def __init__(self, total):
        self.total = total
        self.commits = self.rejections = 0

    def __call__(self, problem, limit, tol):
        return problem.t_fact * self.total, 2

    def commit(self, problem):
        self.commits += 1

    def rollback(self, problem):
        self.rejections += 1


def test_rejected_then_accepted_trials_recover_fields_and_callbacks():
    ref = plate()
    expected = solve(ref)

    class RejectFirst(Trial):
        def __call__(self, problem, limit, tol):
            if not self.rejections:
                return None, limit
            return super().__call__(problem, limit, tol)

    trial = RejectFirst(expected)
    pb = plate()
    times = []
    actual = solve(
        pb,
        trial,
        True,
        callback=lambda p: times.append(p.time),
        exec_callback_at_each_iter=True,
    )
    assert trial.rejections == 1
    assert trial.commits == len(times) == pb.n_iter
    assert times[-1] == 1.0
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(
        pb.assembly.sv["Stress"], ref.assembly.sv["Stress"], atol=1e-12
    )
    np.testing.assert_allclose(pb.get_ext_forces(), ref.get_ext_forces(), atol=1e-12)


@pytest.mark.parametrize(
    "bad", ["zero", "shape", "nan", "complex", "count", "residual", "exception"]
)
def test_failed_trial_never_commits(bad):
    class Broken(Trial):
        def __call__(self, p, limit, tol):
            if bad == "exception":
                raise RuntimeError("failed trial")
            if bad == "count":
                return self.total, -1
            if bad == "residual":
                return p._Xbc.copy(), 1
            return {
                "zero": np.zeros_like(self.total),
                "shape": self.total[:, None],
                "nan": self.total * np.nan,
                "complex": self.total + 1j,
            }[bad], 1

    pb = plate()
    trial = Broken(solve(plate()))
    with pytest.raises(
        RuntimeError if bad in ("exception", "residual") else ValueError
    ):
        solve(pb, trial)
    assert (trial.commits, trial.rejections) == (0, 1)
    assert pb.time == 0
    assert not np.any(pb.get_dof_solution())
    assert not np.any(pb.assembly.sv["Stress"])


def test_increment_limit_rejects_equilibrated_displacement():
    trial = Trial(solve(plate()))
    pb = plate()
    with pytest.raises(RuntimeError, match="max_increment"):
        solve(pb, trial, max_increment={"Disp": 1e-5})
    assert (trial.commits, trial.rejections) == (0, 1)
    assert not np.any(pb.get_dof_solution())


def test_unsupported_criterion_does_not_change_default_solver():
    pb = plate()
    pb.set_nr_criterion("Displacement")
    with pytest.raises(ValueError, match="static Force"):
        solve(pb, lambda *_: pytest.fail("unexpected trial"))
    assert not pb._initialized
    np.testing.assert_allclose(solve(pb), solve(plate()), atol=1e-12)


def test_multipoint_constraint_is_checked_separately_from_dirichlet_values():
    def tied_plate():
        pb = plate()
        pb.bc.mpc([[8], [7]], ["DispY", "DispY"], [np.ones(1), -np.ones(1)])
        return pb

    x = solve(tied_plate())
    np.testing.assert_allclose(solve(tied_plate(), Trial(x)), x)
    with pytest.raises(ValueError, match="violates constraints"):
        solve(tied_plate(), Trial(solve(plate())))


def test_commit_error_restores_the_last_accepted_increment():
    class Stop(Trial):
        def commit(self, problem):
            if self.commits:
                raise RuntimeError("cancel trial")
            super().commit(problem)

    ref = plate()
    x = solve(ref)
    trial = Stop(x)
    pb = plate()
    with pytest.raises(RuntimeError, match="cancel trial"):
        solve(pb, trial)
    assert (trial.commits, trial.rejections) == (1, 1)
    assert pb.time == 0.5
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * x)
    np.testing.assert_allclose(
        pb.assembly.sv["Stress"],
        0.5 * np.asarray(ref.assembly.sv["Stress"]),
        atol=1e-12,
    )


def test_external_assembly_cannot_commit_missing_forces():
    pb = plate()
    solver = IncrementAssembly(pb)
    solver.pending = True
    solver.global_vector = None
    with pytest.raises(RuntimeError, match="No checked trial"):
        solver.commit(pb)
    np.testing.assert_array_equal(solver.committed, np.zeros(pb.n_dof))


def test_external_assembly_acceptance_and_reset():
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()
    loads = []

    class Replay(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            fixed, load, predictor = displacement_data(pb)
            np.testing.assert_allclose(load, 0)
            np.testing.assert_allclose(predictor[fixed], pb.t_fact * solution[fixed])
            self.force = pb.t_fact * force
            return pb.t_fact * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            factor = pb.t_fact

            def history():
                loads.append(factor)
                return np.array([factor])

            return {"History": FieldLoader(history)}

    pb = plate()
    source = pb.assembly
    solver = Replay(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(RuntimeError):
        solver.commit(pb)
    np.testing.assert_allclose(solve(pb, solver), solution)
    assert not loads
    assert source.sv["History"] is source.sv["History"]
    assert loads == [1.0]
    np.testing.assert_allclose(pb.get_ext_forces(), force)
    with pytest.raises(RuntimeError):
        solver.commit(pb)
    pb.reset()
    assert pb.assembly is source and not source.sv


@pytest.mark.parametrize("bad", ["shape", "nan", "unbalanced"])
def test_external_assembly_discards_failed_forces(bad):
    solution = solve(plate())
    pb = plate()

    class BadForce(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return pb.t_fact * solution, 1

        def internal_force(self):
            if bad == "shape":
                return np.zeros((pb.n_dof, 1))
            return np.full(pb.n_dof, np.nan if bad == "nan" else 1.0)

        def accept(self, pb):
            pytest.fail("A failed trial cannot publish material history")

    solver = BadForce(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises((ValueError, RuntimeError)):
        solve(pb, solver)
    assert not solver.pending
    assert pb.time == 0
    np.testing.assert_array_equal(solver.global_vector, np.zeros(pb.n_dof))


def test_named_factory_runs_once_per_problem(monkeypatch):
    expected = solve(plate())
    trials = []

    def factory(problem, *, device):
        assert not problem._initialized
        assert device == "example"
        trial = Trial(expected)
        trials.append(trial)
        return trial

    def lookup(group, name):
        assert (group, name) == ("fedoo.increment_solvers", "custom")
        return factory

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lookup)
    for _ in range(2):
        actual = solve(
            plate(), "Custom", increment_solver_options={"device": "example"}
        )
        np.testing.assert_allclose(actual, expected)
    assert [trial.commits for trial in trials] == [2, 2]


def test_named_factory_can_decline_before_initialization(monkeypatch):
    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: lambda problem: None
    )
    np.testing.assert_allclose(solve(plate(), "custom"), solve(plate()))


def test_bad_factory_or_options_fail_before_trial(monkeypatch):
    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: lambda problem: 0
    )
    pb = plate()
    with pytest.raises(TypeError, match="callable"):
        solve(pb, "custom")
    with pytest.raises(TypeError, match="named"):
        solve(pb, Trial(None), increment_solver_options={"device": "cpu"})
    assert not pb._initialized


def test_stress_model_reports_effective_kinematics_and_validates_frames(monkeypatch):
    from fedoo.core.increment import UnsupportedModelError, stress_equilibrium

    pb = plate()
    wf = pb.assembly.weakform
    law = wf.constitutivelaw
    monkeypatch.setattr(pb, "nlgeom", "TL", raising=False)
    monkeypatch.setattr(wf, "nlgeom", None)
    assert stress_equilibrium(pb) == (law, "TL")
    wf.nlgeom = False
    assert stress_equilibrium(pb) == (law, False)
    monkeypatch.setattr(law, "get_local_frame", lambda _: np.eye(3), raising=False)
    with pytest.raises(UnsupportedModelError, match="Rotated"):
        stress_equilibrium(pb)
    assert stress_equilibrium(pb, global_frame=False) == (law, False)


def test_quadrature_is_explicit_and_reference_follows_load_steps():
    from fedoo.core.increment import (
        UnsupportedModelError,
        force_reference,
        require_quadrature,
    )

    pb = plate()
    require_quadrature(pb.assembly, 1)
    with pytest.raises(UnsupportedModelError, match="3 Gauss points"):
        require_quadrature(pb.assembly)
    pb.assembly.n_elm_gp = 3
    require_quadrature(pb.assembly)
    with pytest.raises(UnsupportedModelError, match="Gauss point"):
        require_quadrature(pb.assembly, 1)
    reference = force_reference(pb)
    pb.nr_parameters["err0"] = 0.125
    assert reference(4.0) == 0.125
    pb.nr_parameters["err0"] = None
    assert reference(0.0) == 1.0
    assert reference(0.25) == 0.25


@pytest.mark.parametrize("stage", ["solver", "update"])
def test_invalid_kinematic_state_triggers_rollback_and_step_cut(stage):
    from fedoo.core.base import InvalidKinematicStateError

    expected = solve(plate())

    class CutOnce(Trial):
        def __init__(self, target):
            super().__init__(target)
            self.raised = False

        def __call__(self, problem, limit, tolerance):
            if stage == "solver" and not self.raised:
                self.raised = True
                raise InvalidKinematicStateError("inverted element")
            return super().__call__(problem, limit, tolerance)

    pb = plate()
    if stage == "update":
        orig_update = pb.assembly.update
        raised = {"done": False}

        def failing_update(problem, compute="all"):
            if not raised["done"] and compute == "vector":
                raised["done"] = True
                raise InvalidKinematicStateError("step cut requested")
            return orig_update(problem, compute=compute)

        pb.assembly.update = failing_update

    trial = CutOnce(expected)
    pb.set_nr_criterion("Force")
    pb.nlsolve(
        dt=0.5,
        tmax=1.0,
        update_dt=True,
        tol_nr=1e-10,
        print_info=0,
        increment_solver=trial,
    )
    assert trial.rejections == 1
    assert trial.commits >= 2
    np.testing.assert_allclose(pb.get_dof_solution(), expected, atol=1e-12)
