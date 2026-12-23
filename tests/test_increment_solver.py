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


def test_unbalanced_fp32_forces_and_bad_err0_are_rejected():
    solution = solve(plate())

    class HugeFP32(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return pb.t_fact * solution, 1

        def internal_force(self):
            # Norm overflows in FP32 (1e20**2 > 3.4e38) while staying finite in FP64.
            return np.full(self.committed.shape, np.float32(1e20), dtype=np.float32)

        def accept(self, pb):
            pytest.fail("Severely unbalanced FP32 trial must not be accepted")

    pb = plate()
    solver = HugeFP32(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(RuntimeError, match="not converged"):
        solve(pb, solver)

    for bad_err0 in (-1.0, 0.0, np.nan, np.inf):
        bad_pb = plate()
        bad_pb.set_nr_criterion("Force", err0=bad_err0)
        with pytest.raises(ValueError, match="err0"):
            bad_pb.check_increment_solver()


def test_tiny_fp64_forces_do_not_underflow_norm_to_zero():
    solution = solve(plate())

    class TinyFP64(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return pb.t_fact * solution, 1

        def internal_force(self):
            return np.full(self.committed.shape, 1e-200, dtype=np.float64)

        def accept(self, pb):
            pytest.fail("Unbalanced 1e-200 FP64 trial must not be accepted")

    pb = plate()
    solver = TinyFP64(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(RuntimeError, match="not converged"):
        solve(pb, solver)
    # Check directly that compute_nr_error matches sqrt(n_free / n_dof) = sqrt(35/50).
    pb2 = plate()
    solver2 = TinyFP64(pb2)
    pb2.change_assembly(solver2, update=False)
    pb2.initialize()
    pb2.apply_boundary_conditions(0.5, 0.0)
    solver2.pending = True
    solver2.update(pb2, "vector")
    pb2._update_d()
    expected = np.sqrt(len(pb2._dof_free) / pb2.n_dof)
    np.testing.assert_allclose(pb2.compute_nr_error(), expected, rtol=1e-14)

    # Coupled displacement-temperature Force path must also avoid 1e-200 underflow.
    space = fd.ModelingSpace("2Dplane")
    space.new_variable("Temp")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    mat = fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)
    asm = fd.Assembly.create(
        fd.weakform.StressEquilibrium(mat, space=space), mesh, n_elm_gp=1
    )
    pb_th = fd.problem.NonLinear(asm)
    pb_th.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_th.bc.add("Dirichlet", mesh.node_sets["left"], "Temp", 0.0)
    pb_th.set_nr_criterion("Force")
    pb_th.initialize()
    pb_th.apply_boundary_conditions(1.0, 0.0)
    pb_th.set_D(np.full(pb_th.n_dof, -1e-200, dtype=np.float64))
    err_th = pb_th.compute_nr_error()
    np.testing.assert_allclose(err_th, np.sqrt(2.0), rtol=1e-14)


def test_displacement_check_rejects_swapped_variables_and_mismatched_elm_type():
    from fedoo.core.increment import UnsupportedModelError, check_displacement_problem

    # Swapped variable registration: DispY gets rank 0 instead of DispX.
    space = fd.ModelingSpace("2Dplane")
    space.new_variable("DispY")
    space.new_variable("DispX")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    mat = fd.constitutivelaw.ElasticIsotrop(210000.0, 0.3)
    assembly = fd.Assembly.create(
        fd.weakform.StressEquilibrium(mat, space=space), mesh, n_elm_gp=1
    )
    pb = fd.problem.NonLinear(assembly)
    pb.set_nr_criterion("Force")
    with pytest.raises(UnsupportedModelError, match="standard DOF order"):
        check_displacement_problem(pb)

    # Mismatched element interpolation on a valid space.
    pb_ok = plate()
    pb_ok.assembly.elm_type = "tri6"
    with pytest.raises(UnsupportedModelError, match="element interpolation"):
        check_displacement_problem(pb_ok)


def test_commit_failure_restores_fields_without_materializing_lazy_loaders():
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()
    loaded = []

    class FailOnSecondAccept(IncrementAssembly):
        def __init__(self, pb):
            super().__init__(pb)
            self.calls = 0

        def solve_trial(self, pb, limit, tolerance):
            self.force = pb.t_fact * force
            return pb.t_fact * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            self.calls += 1
            if self.calls == 2:
                return "not-a-mapping"
            factor = pb.t_fact

            def load():
                loaded.append(factor)
                return np.array([factor])

            return {"History": FieldLoader(load)}

    pb = plate()
    source = pb.assembly
    solver = FailOnSecondAccept(pb)
    pb.change_assembly(solver, update=False)
    with pytest.raises(TypeError, match="mapping"):
        solve(pb, solver)
    assert not loaded
    assert pb.time == 0.5
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * solution)
    np.testing.assert_allclose(pb.get_ext_forces(), 0.5 * force)
    np.testing.assert_array_equal(source.sv["History"], [0.5])
    assert loaded == [0.5]
    assert source.sv["History"] is source.sv["History"]
    assert loaded == [0.5]
    np.testing.assert_array_equal(source.sv_start["History"], [0.5])


def test_check_simcoon_material_enforces_integration_options():
    from fedoo.core.increment import UnsupportedModelError, check_simcoon_material

    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
    good = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
    assert check_simcoon_material(good) is good

    cp = fd.constitutivelaw.Simcoon(
        "EPICP", props, tangent_mode=2, integrator="closest_point"
    )
    with pytest.raises(UnsupportedModelError, match="integrator"):
        check_simcoon_material(cp)

    min_ncp = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2, ncp="min")
    with pytest.raises(UnsupportedModelError, match="complementarity"):
        check_simcoon_material(min_ncp)

    custom = fd.constitutivelaw.Simcoon(
        "EPICP", props, tangent_mode=2, umat=lambda *a, **kw: None
    )
    with pytest.raises(UnsupportedModelError, match="Custom UMAT"):
        check_simcoon_material(custom)

    class SubSimcoon(fd.constitutivelaw.Simcoon):
        def _call_umat(self, *args, **kwargs):
            return super()._call_umat(*args, **kwargs)

    sub = SubSimcoon("EPICP", props, tangent_mode=2)
    with pytest.raises(UnsupportedModelError, match="standard Simcoon"):
        check_simcoon_material(sub)
    assert check_simcoon_material(sub, allow_subclasses=True) is sub


def test_named_resident_solver_reuses_across_stages_and_blocks_broken_fallback(
    monkeypatch,
):
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()
    created = []

    class StageAssembly(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            pull = pb.mesh.node_sets["right"][0]
            scale = predictor[pull] / solution[pull]
            self.force = scale * force
            return scale * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            return {}

    def factory(problem, *, fallback="raise"):
        if fallback == "cpu" and problem._initialized:
            return None
        solver = StageAssembly(problem)
        problem.change_assembly(solver, update=False)
        created.append(solver)
        return solver

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lambda *_: factory)

    pb = plate()
    right = pb.mesh.node_sets["right"]
    pb.bc.remove(list(pb.bc.list_all())[-1])
    stage1 = pb.bc.add("Dirichlet", right, "DispX", 0.5e-2)
    pb.set_nr_criterion("Force")
    pb.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver="demo"
    )
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * solution, atol=1e-12)

    pb.bc.remove(stage1)
    stage2 = pb.bc.add("Dirichlet", right, "DispX", 1e-2)
    pb.nlsolve(
        t0=0.5, dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver="demo"
    )
    assert len(created) == 1
    np.testing.assert_allclose(pb.get_dof_solution(), solution, atol=1e-12)

    # A fallback returning None while IncrementAssembly is still installed fails loudly
    # without destroying the cached solver so retrying the original name still works.
    with pytest.raises(RuntimeError, match="IncrementAssembly"):
        pb.nlsolve(
            t0=1.0,
            dt=0.5,
            tmax=1.5,
            update_dt=False,
            print_info=0,
            increment_solver="demo",
            increment_solver_options={"fallback": "cpu"},
        )
    with pytest.raises(RuntimeError, match="IncrementAssembly"):
        pb.nlsolve(t0=1.0, dt=0.5, tmax=1.5, update_dt=False, print_info=0)
    pb.nlsolve(
        t0=1.0, dt=0.5, tmax=1.5, update_dt=False, print_info=0, increment_solver="demo"
    )
    assert len(created) == 1

    pb.reset()
    pb.bc.remove(stage2)
    pb.bc.add("Dirichlet", right, "DispX", 0.5e-2)
    pb.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver="demo"
    )
    assert len(created) == 2


def test_cached_named_solver_detects_material_mutation_host_advance_and_option_mutation(
    monkeypatch,
):
    reference = plate()
    solution = solve(reference)
    force = reference.get_ext_forces().copy()

    # 1) Material mutation behind an active IncrementAssembly raises instead of reusing.
    class ResidentCheck(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            pull = pb.mesh.node_sets["right"][0]
            scale = predictor[pull] / solution[pull]
            self.force = scale * force
            return scale * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            return {}

    def resident_factory(problem):
        solver = ResidentCheck(problem)
        problem.change_assembly(solver, update=False)
        return solver

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: resident_factory
    )
    pb = plate()
    right = pb.mesh.node_sets["right"]
    pb.bc.remove(list(pb.bc.list_all())[-1])
    s1 = pb.bc.add("Dirichlet", right, "DispX", 0.5e-2)
    pb.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver="demo"
    )
    pb.assembly.source.weakform.constitutivelaw.E = 2e3
    pb.bc.remove(s1)
    pb.bc.add("Dirichlet", right, "DispX", 1e-2)
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver="demo",
        )
    # Direct callable invocation must also be blocked after material mutation.
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=pb.assembly,
        )

    # 1a) In-place mesh coordinate and connectivity mutations are also caught.
    pb_mesh = plate()
    right_m = pb_mesh.mesh.node_sets["right"]
    pb_mesh.bc.remove(list(pb_mesh.bc.list_all())[-1])
    pb_mesh.bc.add("Dirichlet", right_m, "DispX", 0.5e-2)
    pb_mesh.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver="demo"
    )
    pb_mesh.mesh.nodes[0, 0] += 0.1
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb_mesh.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=pb_mesh.assembly,
        )
    pb_mesh.mesh.nodes[0, 0] -= 0.1
    pb_mesh.mesh.elements[0, [1, 2]] = pb_mesh.mesh.elements[0, [2, 1]]
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb_mesh.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=pb_mesh.assembly,
        )

    # 1b) Mutating Simcoon integrator or umat behind an active IncrementAssembly is rejected.
    fd.ModelingSpace("2Dplane")
    mesh_s = fd.mesh.rectangle_mesh(5, 5, elm_type="tri3")
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
    for attr, value in (
        ("integrator", "closest_point"),
        ("umat", lambda *a, **kw: None),
    ):
        law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
        asm = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh_s, n_elm_gp=1)
        pb_s = fd.problem.NonLinear(asm)
        pb_s.bc.add("Dirichlet", mesh_s.node_sets["left"], "Disp", 0)
        bc_s = pb_s.bc.add("Dirichlet", mesh_s.node_sets["right"], "DispX", 1e-5)
        pb_s.set_solver("direct_scipy")
        pb_s.set_nr_criterion("Force")
        ref_s = fd.problem.NonLinear(
            fd.Assembly.create(
                fd.weakform.StressEquilibrium(
                    fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
                ),
                mesh_s,
                n_elm_gp=1,
            )
        )
        ref_s.bc.add("Dirichlet", mesh_s.node_sets["left"], "Disp", 0)
        ref_s.bc.add("Dirichlet", mesh_s.node_sets["right"], "DispX", 1e-5)
        ref_s.set_solver("direct_scipy")
        ref_s.set_nr_criterion("Force")
        sol_s = solve(ref_s)
        f_s = ref_s.get_ext_forces().copy()

        class SimResident(IncrementAssembly):
            def solve_trial(self, pb, limit, tolerance):
                self.force = pb.t_fact * f_s
                return pb.t_fact * sol_s, 1

            def internal_force(self):
                return self.force

            def accept(self, pb):
                return {}

        def sim_factory(problem):
            from fedoo.core.increment import check_simcoon_material

            check_simcoon_material(problem.assembly.weakform.constitutivelaw)
            solver = SimResident(problem)
            problem.change_assembly(solver, update=False)
            return solver

        monkeypatch.setattr(
            "fedoo.problem.non_linear._load_solver", lambda *_: sim_factory
        )
        pb_s.nlsolve(
            t0=0.0,
            dt=0.5,
            tmax=0.5,
            update_dt=False,
            print_info=0,
            increment_solver="sim_demo",
        )
        setattr(law, attr, value)
        pb_s.bc.remove(bc_s)
        pb_s.bc.add("Dirichlet", mesh_s.node_sets["right"], "DispX", 2e-5)
        with pytest.raises(RuntimeError, match="configuration changed"):
            pb_s.nlsolve(
                t0=0.5,
                dt=0.5,
                tmax=1.0,
                update_dt=False,
                print_info=0,
                increment_solver="sim_demo",
            )
        with pytest.raises(RuntimeError, match="configuration changed"):
            pb_s.nlsolve(
                t0=0.5,
                dt=0.5,
                tmax=1.0,
                update_dt=False,
                print_info=0,
                increment_solver=pb_s.assembly,
            )

    # 1c) validate_reuse() is also invoked on direct callable reuse of an active IncrementAssembly.
    reuse_checks = []

    class ValidatedResident(ResidentCheck):
        def validate_reuse(self, pb):
            reuse_checks.append(pb.t0)

    pb_val = plate()
    right_v = pb_val.mesh.node_sets["right"]
    pb_val.bc.remove(list(pb_val.bc.list_all())[-1])
    bc_v = pb_val.bc.add("Dirichlet", right_v, "DispX", 0.5e-2)
    val_asm = ValidatedResident(pb_val)
    pb_val.change_assembly(val_asm, update=False)
    pb_val.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver=val_asm,
    )
    assert reuse_checks == []
    pb_val.bc.remove(bc_v)
    pb_val.bc.add("Dirichlet", right_v, "DispX", 1e-2)
    pb_val.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver=val_asm,
    )
    assert reuse_checks == [0.5]

    # 2) Intervening host solve or nested option mutation invalidates a cached non-resident solver.
    seen_opts = []

    def non_resident_factory(problem, *, cfg):
        seen_opts.append(cfg["dtype"])
        return Trial(solution)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: non_resident_factory
    )
    pb2 = plate()
    opts = {"cfg": {"dtype": "fp32"}}
    pb2.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="demo",
        increment_solver_options=opts,
    )
    opts["cfg"]["dtype"] = "fp64"
    pb2.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="demo",
        increment_solver_options=opts,
    )
    assert seen_opts == ["fp32", "fp64"]

    # Intervening host stage clears the cached named solver.
    pb2.nlsolve(t0=1.0, dt=0.5, tmax=1.5, update_dt=False, print_info=0)
    pb2.nlsolve(
        t0=1.5,
        dt=0.5,
        tmax=2.0,
        update_dt=False,
        print_info=0,
        increment_solver="demo",
        increment_solver_options=opts,
    )
    assert seen_opts == ["fp32", "fp64", "fp64"]


def test_resident_pre_first_solve_callback_reattach_wrapper_and_elastoplasticity():
    import functools

    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()

    class FixedResident(IncrementAssembly):
        def __init__(self, pb):
            super().__init__(pb)
            self.commits = 0

        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            pull = pb.mesh.node_sets["right"][0]
            scale = predictor[pull] / solution[pull]
            self.force = scale * force
            return scale * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            self.commits += 1
            return {}

    # 1) Mutating E after installation but BEFORE the first solve is rejected.
    pb1 = plate()
    res1 = FixedResident(pb1)
    pb1.change_assembly(res1, update=False)
    res1.source.weakform.constitutivelaw.E *= 2.0
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb1.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res1
        )
    assert res1.commits == 0

    # 2) Mutating E or mesh inside a callback during a stage is rejected before next trial.
    pb2 = plate()
    res2 = FixedResident(pb2)
    pb2.change_assembly(res2, update=False)

    def mutate_in_callback(pb):
        if pb.time > 0.0:
            res2.source.weakform.constitutivelaw.E *= 2.0

    with pytest.raises(RuntimeError, match="configuration changed"):
        pb2.nlsolve(
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            callback=mutate_in_callback,
            exec_callback_at_each_iter=True,
            increment_solver=res2,
        )
    assert res2.commits == 1

    # 3) Detaching, mutating, and reattaching an old IncrementAssembly is rejected.
    pb3 = plate()
    orig3 = pb3.assembly
    res3 = FixedResident(pb3)
    pb3.change_assembly(res3, update=False)
    pb3.change_assembly(orig3, update=False)
    orig3.weakform.constitutivelaw.E *= 2.0
    pb3.change_assembly(res3, update=False)
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb3.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res3
        )

    # 4) Wrapping an active IncrementAssembly (e.g. functools.partial) still
    # enforces commit() and rollback() on the resident assembly independently.
    class RejectOnceResident(FixedResident):
        def __init__(self, pb):
            super().__init__(pb)
            self.rejected = False
            self.rollbacks = 0

        def solve_trial(self, pb, limit, tolerance):
            if not self.rejected:
                self.rejected = True
                return None, limit
            return super().solve_trial(pb, limit, tolerance)

        def rollback(self, pb):
            self.rollbacks += 1
            super().rollback(pb)

    pb4 = plate()
    res4 = RejectOnceResident(pb4)
    pb4.change_assembly(res4, update=False)
    pb4.nlsolve(
        dt=0.5,
        tmax=1.0,
        update_dt=True,
        print_info=0,
        increment_solver=functools.partial(res4),
    )
    assert res4.rollbacks == 1
    assert res4.commits >= 2
    assert not res4.pending
    np.testing.assert_allclose(pb4.get_ext_forces(), force, atol=1e-12)

    # 5) ElastoPlasticity hardening mutation is detected in the model fingerprint.
    fd.ModelingSpace("2Dplane")
    mesh_ep = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    ep = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    ep.set_hardening_function("power", h=100.0, beta=1.0)
    pb_ep = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep), mesh_ep, n_elm_gp=1)
    )
    pb_ep.bc.add("Dirichlet", mesh_ep.node_sets["left"], "Disp", 0.0)
    pb_ep.bc.add("Dirichlet", mesh_ep.node_sets["right"], "DispX", 1e-2)
    pb_ep.set_nr_criterion("Force")
    res_ep = FixedResident(pb_ep)
    pb_ep.change_assembly(res_ep, update=False)
    fp_before = pb_ep._model_fingerprint()
    ep.set_hardening_function("power", h=1000.0, beta=1.0)
    assert pb_ep._model_fingerprint() != fp_before
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb_ep.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_ep
        )


def test_tiny_prescribed_displacement_cannot_be_bypassed_by_zeros():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    law = fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)
    pb_ref = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    )
    pb_ref.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_ref.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-15)
    pb_ref.set_solver("direct_scipy")
    pb_ref.set_nr_criterion("Force")
    exact = solve(pb_ref)

    pb = fd.problem.NonLinear(
        fd.Assembly.create(
            fd.weakform.StressEquilibrium(fd.constitutivelaw.ElasticIsotrop(1e3, 0.3)),
            mesh,
            n_elm_gp=1,
        )
    )
    pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-15)
    pb.set_solver("direct_scipy")
    pb.set_nr_criterion("Force")

    # Zero displacement against prescribed 1e-15 must fail the constraint check.
    with pytest.raises(ValueError, match="violates constraints"):
        pb.nlsolve(
            dt=1.0,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=lambda p, m, t: (np.zeros(p.n_dof), 1),
        )

    # Exact tiny displacement passes both constraint and force checks.
    pb.nlsolve(
        dt=1.0,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver=lambda p, m, t: (exact, 1),
    )
    np.testing.assert_allclose(pb.get_dof_solution(), exact, rtol=1e-14, atol=0.0)


def _tracked_resident_class(solution, force):
    class TrackedResident(IncrementAssembly):
        def __init__(self, pb, *, reject_reuse=False):
            super().__init__(pb)
            self.commits = 0
            self.rollbacks = 0
            self.reuse_calls = 0
            self.reject_reuse = reject_reuse

        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            pull = pb.mesh.node_sets["right"][0]
            scale = predictor[pull] / solution[pull]
            self.force = scale * force
            return scale * solution, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            self.commits += 1
            return {}

        def rollback(self, pb):
            self.rollbacks += 1
            super().rollback(pb)

        def validate_reuse(self, pb):
            self.reuse_calls += 1
            if self.reject_reuse:
                raise RuntimeError("reuse forbidden")

    return TrackedResident


def test_resident_wrapper_custom_hooks_and_tampered_displacement_rejected():
    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(solution, force)

    pb_w = plate()
    res_w = TrackedResident(pb_w)
    pb_w.change_assembly(res_w, update=False)

    class CustomHookWrapper:
        def __call__(self, p, limit, tol):
            return res_w(p, limit, tol)

        def rollback(self, p):
            res_w.rollback(p)

    with pytest.raises(TypeError, match="separate commit or rollback"):
        pb_w.nlsolve(
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=CustomHookWrapper(),
        )
    assert res_w.commits == 0 and res_w.rollbacks == 0

    pb_t = plate()
    res_t = TrackedResident(pb_t)
    pb_t.change_assembly(res_t, update=False)

    def tamper_free(p, limit, tol):
        disp, count = res_t(p, limit, tol)
        tampered = disp.copy()
        tampered[p._dof_free] += 1.0
        return tampered, count

    with pytest.raises(ValueError, match="does not match"):
        pb_t.nlsolve(
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=tamper_free,
        )
    assert res_t.commits == 0 and not res_t.pending


def test_resident_commit_override_is_rejected():
    with pytest.raises(TypeError, match="override accept"):

        class BadCommitResident(IncrementAssembly):
            def commit(self, pb):
                super().commit(pb)
                raise RuntimeError("late failure")

    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(solution, force)
    pb = plate()
    res = TrackedResident(pb)
    pb.change_assembly(res, update=False)
    res.commit = lambda p: None
    with pytest.raises(TypeError, match="override accept"):
        pb.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res
        )


def test_named_partial_factory_runs_validate_reuse_and_blocks_post_reset_reattach(
    monkeypatch,
):
    import functools

    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(solution, force)

    created_res = []

    def partial_factory(problem):
        r = TrackedResident(problem, reject_reuse=True)
        problem.change_assembly(r, update=False)
        created_res.append(r)
        return functools.partial(r)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda *_: partial_factory
    )
    pb_n = plate()
    right_n = pb_n.mesh.node_sets["right"]
    pb_n.bc.remove(list(pb_n.bc.list_all())[-1])
    bc_n = pb_n.bc.add("Dirichlet", right_n, "DispX", 0.5e-2)
    pb_n.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver="demo"
    )
    assert created_res[0].commits == 1 and created_res[0].reuse_calls == 0
    pb_n.bc.remove(bc_n)
    pb_n.bc.add("Dirichlet", right_n, "DispX", 1e-2)
    with pytest.raises(RuntimeError, match="reuse forbidden"):
        pb_n.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver="demo",
        )
    assert created_res[0].reuse_calls == 1

    pb_r = plate()
    res_r = TrackedResident(pb_r)
    pb_r.change_assembly(res_r, update=False)
    pb_r.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver=res_r
    )
    pb_r.reset()
    pb_r.change_assembly(res_r, update=False)
    with pytest.raises(RuntimeError, match="after problem.reset"):
        pb_r.nlsolve(
            t0=0.0,
            dt=0.5,
            tmax=0.5,
            update_dt=False,
            print_info=0,
            increment_solver=res_r,
        )


def test_total_lagrangian_simcoon_models_initialize_cleanly():
    for dim, elm in (("2Dplane", "tri3"), ("3D", "hex8")):
        fd.ModelingSpace(dim)
        mesh_tl = (
            fd.mesh.rectangle_mesh(3, 3, elm_type=elm)
            if dim == "2Dplane"
            else fd.mesh.box_mesh(2, 2, 2, elm_type=elm)
        )
        props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
        for umat_name, p_arr in (("ELISO", props[:3]), ("EPICP", props)):
            law_tl = fd.constitutivelaw.Simcoon(umat_name, p_arr, tangent_mode=2)
            wf_tl = fd.weakform.StressEquilibrium(law_tl, nlgeom="TL")
            asm_tl = fd.Assembly.create(wf_tl, mesh_tl)
            ref_tl = fd.problem.NonLinear(
                fd.Assembly.create(
                    fd.weakform.StressEquilibrium(
                        fd.constitutivelaw.Simcoon(umat_name, p_arr, tangent_mode=2),
                        nlgeom="TL",
                    ),
                    mesh_tl,
                ),
                nlgeom="TL",
            )
            ref_tl.bc.add("Dirichlet", mesh_tl.node_sets["left"], "Disp", 0.0)
            ref_tl.bc.add("Dirichlet", mesh_tl.node_sets["right"], "DispX", 1e-4)
            ref_tl.set_solver("direct_scipy")
            ref_tl.set_nr_criterion("Force")
            ref_tl.nlsolve(dt=1.0, tmax=1.0, update_dt=False, print_info=0)
            sol_tl = ref_tl.get_dof_solution().copy()
            f_tl = ref_tl.get_ext_forces().copy()

            pb_tl = fd.problem.NonLinear(asm_tl, nlgeom="TL")
            pb_tl.bc.add("Dirichlet", mesh_tl.node_sets["left"], "Disp", 0.0)
            pb_tl.bc.add("Dirichlet", mesh_tl.node_sets["right"], "DispX", 1e-4)
            pb_tl.set_solver("direct_scipy")
            pb_tl.set_nr_criterion("Force")

            class TLResident(IncrementAssembly):
                def solve_trial(self, pb, limit, tolerance, _s=sol_tl, _f=f_tl):
                    self.force = _f
                    return _s, 1

                def internal_force(self):
                    return self.force

                def accept(self, pb):
                    return {}

            res_tl = TLResident(pb_tl)
            pb_tl.change_assembly(res_tl, update=False)
            pb_tl.nlsolve(
                dt=1.0,
                tmax=1.0,
                update_dt=False,
                print_info=0,
                increment_solver=res_tl,
            )
            np.testing.assert_allclose(pb_tl.get_dof_solution(), sol_tl, atol=1e-12)


def test_mutable_bound_method_and_closure_hardening_detected():
    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(solution, force)

    # Bound method capturing BOTH an outer closure variable AND mutable self.modulus.
    def make_hardening_class(scale):
        class ClosureBoundHardening:
            def __init__(self, modulus):
                self.modulus = modulus

            def value(self, p):
                return scale * self.modulus * np.asarray(p)

            def deriv(self, p):
                return np.full_like(np.asarray(p, dtype=float), scale * self.modulus)

        return ClosureBoundHardening

    fd.ModelingSpace("2Dplane")
    mesh_bm = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    ep_bm = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    hard = make_hardening_class(1.0)(100.0)
    ep_bm.set_hardening_function(
        "user", hardening_function=hard.value, hardening_function_derivative=hard.deriv
    )
    pb_bm = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep_bm), mesh_bm, n_elm_gp=1)
    )
    pb_bm.bc.add("Dirichlet", mesh_bm.node_sets["left"], "Disp", 0.0)
    pb_bm.bc.add("Dirichlet", mesh_bm.node_sets["right"], "DispX", 1e-2)
    pb_bm.set_nr_criterion("Force")
    res_bm = TrackedResident(pb_bm)
    pb_bm.change_assembly(res_bm, update=False)
    hard.modulus = 1000.0
    with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
        pb_bm.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_bm
        )


def test_overflowing_displacement_increment_is_rejected():
    class HugeSwingResident(IncrementAssembly):
        def __init__(self, pb):
            super().__init__(pb)
            self.step = 0

        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            disp = predictor.copy()
            sign = 1.0 if self.step == 0 else -1.0
            disp[pb._dof_free] = sign * 1e308
            self.step += 1
            return disp, 1

        def internal_force(self):
            f = np.zeros(self.problem.n_dof)
            f[self.problem._dof_slave] = 1.0
            return f

        def accept(self, pb):
            return {}

    pb = plate()
    res = HugeSwingResident(pb)
    pb.change_assembly(res, update=False)
    with pytest.raises(ValueError, match="overflowed"):
        pb.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res
        )


def test_host_only_solve_and_fingerprint_handle_structured_and_longdouble_scalars():
    pb_host = plate()
    struct_dt = np.dtype([("tag", "i4"), ("vec", "f8", 2), ("ld", np.longdouble)])
    law = pb_host.assembly.weakform.constitutivelaw
    law.E = np.longdouble(1e3)
    law.extra_c = np.clongdouble(1.0 + 2.0j)
    law.meta = np.array((1, [2.0, 3.0], np.longdouble(4.5)), dtype=struct_dt)[()]
    pb_host.nlsolve(dt=0.5, tmax=1.0, update_dt=False, print_info=0)
    fp1 = pb_host._model_fingerprint()
    law.E = np.longdouble(2e3)
    fp2 = pb_host._model_fingerprint()
    assert isinstance(fp1, tuple) and fp1 != fp2


def test_initial_statev_after_resident_install_is_rejected():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    props = np.array([210000.0, 0.3, 0.0, 250.0, 1000.0, 1.0])
    law = fd.constitutivelaw.Simcoon("EPICP", props, tangent_mode=2)
    asm = fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
    pb = fd.problem.NonLinear(asm)
    pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
    pb.set_nr_criterion("Force")

    class DummyResident(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            return np.zeros(pb.n_dof), 1

        def internal_force(self):
            return np.zeros(self.problem.n_dof)

        def accept(self, pb):
            return {}

    res = DummyResident(pb)
    pb.change_assembly(res, update=False)
    law.set_initial_statev(asm, "P", 0.125)
    with pytest.raises(RuntimeError, match="configuration changed|Initial material"):
        pb.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res
        )

    # Direct pre-initialization sv mutation without _initial_statev_components is also caught.
    pb2 = plate()
    res2 = DummyResident(pb2)
    pb2.change_assembly(res2, update=False)
    pb2.assembly.source.sv["Stress"] = np.ones((6, pb2.assembly.source.n_gauss_points))
    with pytest.raises(RuntimeError, match="Initial material"):
        pb2.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res2
        )


def test_mutable_function_defaults_and_private_slots_detected():
    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(solution, force)

    # 1) Mutable positional default argument on hardening function.
    state = [100.0]

    def harden_def(p, h=state):
        return h[0] * np.asarray(p)

    def dharden_def(p, *, h=state):
        return np.full_like(np.asarray(p, dtype=float), h[0])

    fd.ModelingSpace("2Dplane")
    mesh1 = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    ep1 = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    ep1.set_hardening_function(
        "user", hardening_function=harden_def, hardening_function_derivative=dharden_def
    )
    pb1 = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep1), mesh1, n_elm_gp=1)
    )
    pb1.bc.add("Dirichlet", mesh1.node_sets["left"], "Disp", 0.0)
    pb1.bc.add("Dirichlet", mesh1.node_sets["right"], "DispX", 1e-2)
    pb1.set_nr_criterion("Force")
    res1 = TrackedResident(pb1)
    pb1.change_assembly(res1, update=False)
    state[0] = 1000.0
    with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
        pb1.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res1
        )

    # 2) Name-mangled private __slots__ on bound-method hardening object without
    # configuration_fingerprint() is rejected as opaque.
    class PrivateSlottedHardening:
        __slots__ = ("__modulus",)

        def __init__(self, modulus):
            self.__modulus = modulus

        def set_modulus(self, modulus):
            self.__modulus = modulus

        def value(self, p):
            return self.__modulus * np.asarray(p)

        def deriv(self, p):
            return np.full_like(np.asarray(p, dtype=float), self.__modulus)

    mesh2 = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    ep2 = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    slotted = PrivateSlottedHardening(100.0)
    ep2.set_hardening_function(
        "user",
        hardening_function=slotted.value,
        hardening_function_derivative=slotted.deriv,
    )
    pb2 = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep2), mesh2, n_elm_gp=1)
    )
    pb2.bc.add("Dirichlet", mesh2.node_sets["left"], "Disp", 0.0)
    pb2.bc.add("Dirichlet", mesh2.node_sets["right"], "DispX", 1e-2)
    pb2.set_nr_criterion("Force")
    res2 = TrackedResident(pb2)
    pb2.change_assembly(res2, update=False)
    slotted.set_modulus(1000.0)
    with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
        pb2.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res2
        )


def test_masked_trial_internal_forces_and_displacement_are_rejected():
    ref = plate()
    solution = solve(ref)

    class MaskedForceResident(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            _, _, predictor = displacement_data(pb)
            wrong = predictor.copy()
            wrong[pb._dof_free] = 123.0
            return wrong, 1

        def internal_force(self):
            data = np.zeros(self.problem.n_dof)
            data[self.problem._dof_slave] = 1.0
            mask = np.zeros(self.problem.n_dof, dtype=bool)
            mask[self.problem._dof_free] = True
            return np.ma.MaskedArray(data, mask=mask)

        def accept(self, pb):
            return {}

    pb = plate()
    res = MaskedForceResident(pb)
    pb.change_assembly(res, update=False)
    with pytest.raises(ValueError, match="masked"):
        pb.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res
        )
    assert not res.pending

    # Masked trial displacement is also rejected.
    pb2 = plate()
    masked_u = np.ma.MaskedArray(solution.copy(), mask=np.zeros(pb2.n_dof, dtype=bool))
    with pytest.raises(ValueError, match="masked"):
        pb2.nlsolve(
            dt=1.0,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=lambda p, m, t: (masked_u, 1),
        )


_GLOBAL_HARDENING_MODULUS = 100.0


def _global_hardening(p):
    return _GLOBAL_HARDENING_MODULUS * np.asarray(p)


def _global_dhardening(p):
    return np.full_like(np.asarray(p, dtype=float), _GLOBAL_HARDENING_MODULUS)


def test_slotted_constitutive_law_and_module_global_hardening_detected():
    global _GLOBAL_HARDENING_MODULUS

    ref = plate()
    solution = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(solution, force)

    # 1) Slotted ConstitutiveLaw subclass catches slot and class-attribute mutations.
    class SlottedElastic(fd.constitutivelaw.ElasticIsotrop):
        __slots__ = ("_slotted_E",)
        SCALE = 1.0

        def __init__(self, E, nu):
            super().__init__(E, nu)
            self._slotted_E = E

        def configuration_fingerprint(self):
            return self.E, self.nu, self._slotted_E, self.SCALE

    fd.ModelingSpace("2Dplane")
    mesh_s = fd.mesh.rectangle_mesh(5, 5, elm_type="tri3")
    law_s = SlottedElastic(1e3, 0.3)
    pb_s = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(law_s), mesh_s, n_elm_gp=1)
    )
    pb_s.bc.add("Dirichlet", mesh_s.node_sets["left"], "Disp", 0.0)
    pb_s.bc.add("Dirichlet", mesh_s.node_sets["right"], "DispX", 1e-2)
    pb_s.set_nr_criterion("Force")
    res_s = TrackedResident(pb_s)
    pb_s.change_assembly(res_s, update=False)
    law_s._slotted_E = 2e3
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb_s.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_s
        )
    law_s._slotted_E = 1e3
    SlottedElastic.SCALE = 2.0
    try:
        with pytest.raises(RuntimeError, match="configuration changed"):
            pb_s.nlsolve(
                dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_s
            )
    finally:
        SlottedElastic.SCALE = 1.0

    # 2) Hardening function reading a mutable module-level global without
    # configuration_fingerprint() is rejected as opaque.
    _GLOBAL_HARDENING_MODULUS = 100.0
    try:
        mesh_g = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
        ep_g = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
        ep_g.set_hardening_function(
            "user",
            hardening_function=_global_hardening,
            hardening_function_derivative=_global_dhardening,
        )
        pb_g = fd.problem.NonLinear(
            fd.Assembly.create(fd.weakform.StressEquilibrium(ep_g), mesh_g, n_elm_gp=1)
        )
        pb_g.bc.add("Dirichlet", mesh_g.node_sets["left"], "Disp", 0.0)
        pb_g.bc.add("Dirichlet", mesh_g.node_sets["right"], "DispX", 1e-2)
        pb_g.set_nr_criterion("Force")
        res_g = TrackedResident(pb_g)
        pb_g.change_assembly(res_g, update=False)
        _GLOBAL_HARDENING_MODULUS = 1000.0
        with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
            pb_g.nlsolve(
                dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_g
            )
    finally:
        _GLOBAL_HARDENING_MODULUS = 100.0


def test_opaque_module_hardening_rejected_and_configuration_fingerprint_opt_in(
    monkeypatch,
):
    import types

    cfg = types.ModuleType("cfg_hardening_test")
    cfg.H = 100.0

    def mod_harden(p):
        return cfg.H * np.asarray(p)

    def mod_dharden(p):
        return np.full_like(np.asarray(p, dtype=float), cfg.H)

    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    ep_ref = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    ep_ref.set_hardening_function(
        "user", hardening_function=mod_harden, hardening_function_derivative=mod_dharden
    )
    pb_ref = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep_ref), mesh, n_elm_gp=1)
    )
    pb_ref.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_ref.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_ref.set_nr_criterion("Force")
    pb_ref.nlsolve(t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0)
    sol = pb_ref.get_dof_solution().copy()
    force = pb_ref.get_ext_forces().copy()

    class ReplayResident(IncrementAssembly):
        def solve_trial(self, pb, limit, tolerance):
            self.force = force
            return sol, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            return {}

    # 1) Without configuration_fingerprint(), reading cfg.H is rejected on resident reuse.
    ep_opaque = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    ep_opaque.set_hardening_function(
        "user", hardening_function=mod_harden, hardening_function_derivative=mod_dharden
    )
    pb_opaque = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep_opaque), mesh, n_elm_gp=1)
    )
    pb_opaque.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_opaque.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_opaque.set_nr_criterion("Force")
    res_opaque = ReplayResident(pb_opaque)
    pb_opaque.change_assembly(res_opaque, update=False)
    with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
        pb_opaque.nlsolve(
            t0=0.0,
            dt=0.5,
            tmax=0.5,
            update_dt=False,
            print_info=0,
            increment_solver=res_opaque,
        )

    # 2) Named non-resident solver is NOT silently cached across stages when an
    # opaque dependency is present (factory is re-invoked on stage 2).
    pb_ref.nlsolve(t0=0.5, dt=0.5, tmax=1.0, update_dt=False, print_info=0)
    sol2 = pb_ref.get_dof_solution().copy()
    factory_calls = []

    def opaque_factory(problem, **options):
        factory_calls.append(len(factory_calls))
        target = sol if len(factory_calls) == 1 else sol2
        return lambda p, m, t, _u=target: (_u, 1)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda group, name: opaque_factory
    )
    ep_named = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    ep_named.set_hardening_function(
        "user", hardening_function=mod_harden, hardening_function_derivative=mod_dharden
    )
    pb_named = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep_named), mesh, n_elm_gp=1)
    )
    pb_named.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_named.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_named.set_nr_criterion("Force")
    pb_named.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="opaque_test",
    )
    pb_named.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="opaque_test",
    )
    assert len(factory_calls) == 2

    # 3) With explicit configuration_fingerprint(), unchanged reuse works and
    # mutating cfg.H between stages is detected and rejected.
    class FingerprintedHardening:
        def __init__(self, module):
            self._mod = module

        def configuration_fingerprint(self):
            return (float(self._mod.H),)

        def value(self, p):
            return self._mod.H * np.asarray(p)

        def deriv(self, p):
            return np.full_like(np.asarray(p, dtype=float), self._mod.H)

    ep_fp = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    fp_hard = FingerprintedHardening(cfg)
    ep_fp.set_hardening_function(
        "user",
        hardening_function=fp_hard.value,
        hardening_function_derivative=fp_hard.deriv,
    )
    pb_fp = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep_fp), mesh, n_elm_gp=1)
    )
    pb_fp.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_fp.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_fp.set_nr_criterion("Force")
    res_fp = ReplayResident(pb_fp)
    pb_fp.change_assembly(res_fp, update=False)
    pb_fp.nlsolve(
        t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0, increment_solver=res_fp
    )
    cfg.H = 1000.0
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb_fp.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=res_fp,
        )


def test_external_solver_rejects_invalid_norm_type():
    ref = plate()
    exact = solve(ref)

    for bad_norm in (-1, -np.inf, 0, 0.5, np.nan, True, "fro", 10**400):
        pb = plate()
        pb.nr_parameters["norm_type"] = bad_norm
        with pytest.raises(ValueError, match="norm order"):
            pb.nlsolve(
                dt=0.5,
                tmax=1.0,
                update_dt=False,
                print_info=0,
                increment_solver=lambda p, m, t: (np.full(p.n_dof, 1000.0), 1),
            )

    for good_norm in (None, 1, 2, np.inf):
        pb = plate()
        pb.nr_parameters["norm_type"] = good_norm
        pb.nlsolve(
            dt=1.0,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=lambda p, m, t: (exact, 1),
        )
        np.testing.assert_allclose(pb.get_dof_solution(), exact, atol=1e-12)


def _two_stage_eliso_reference():
    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    props = np.array([210000.0, 0.3, 0.0])

    pb_ref = fd.problem.NonLinear(
        fd.Assembly.create(
            fd.weakform.StressEquilibrium(fd.constitutivelaw.Simcoon("ELISO", props)),
            mesh,
            n_elm_gp=1,
        )
    )
    pb_ref.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_ref.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
    pb_ref.set_solver("direct_scipy")
    pb_ref.set_nr_criterion("Force")
    pb_ref.nlsolve(t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0)
    sol1 = pb_ref.get_dof_solution().copy()
    f1 = pb_ref.get_ext_forces().copy()
    pb_ref.nlsolve(t0=0.5, dt=0.5, tmax=1.0, update_dt=False, print_info=0)
    sol2 = pb_ref.get_dof_solution().copy()
    f2 = pb_ref.get_ext_forces().copy()

    class TwoStageResident(IncrementAssembly):
        def __init__(self, pb):
            super().__init__(pb)
            self.stage = 0

        def solve_trial(self, pb, limit, tolerance):
            self.stage += 1
            if self.stage == 1:
                self.force = f1
                return sol1, 1
            self.force = f2
            return sol2, 1

        def internal_force(self):
            return self.force

        def accept(self, pb):
            return {}

    return mesh, props, sol2, TwoStageResident


def test_native_simcoon_and_modular_pass_resident_install_and_reuse():
    import simcoon

    mesh, props, sol2, TwoStageResident = _two_stage_eliso_reference()

    # Built-in ELISO and modular MODUL laws succeed across two resident stages
    # under both stock Simcoon 2.7.1 and forked Simcoon.
    laws = [
        fd.constitutivelaw.Simcoon("ELISO", props),
        fd.constitutivelaw.Simcoon("ELISO", props, umat=simcoon.umat),
        fd.constitutivelaw.Simcoon.from_modular(
            simcoon.modular.elastic_model(210000.0, 0.3)
        ),
        fd.constitutivelaw.Simcoon.from_modular(
            simcoon.modular.elastic_model(210000.0, 0.3), umat=simcoon.umat
        ),
    ]
    for law in laws:
        pb = fd.problem.NonLinear(
            fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
        )
        pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
        pb.set_nr_criterion("Force")
        res = TwoStageResident(pb)
        pb.change_assembly(res, update=False)
        pb.nlsolve(
            t0=0.0,
            dt=0.5,
            tmax=0.5,
            update_dt=False,
            print_info=0,
            increment_solver=res,
        )
        pb.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=res,
        )
        np.testing.assert_allclose(pb.get_dof_solution(), sol2, atol=1e-12)

    # Mutating a modular material's elasticity configuration between stages is detected.
    mod_law = fd.constitutivelaw.Simcoon.from_modular(
        simcoon.modular.elastic_model(210000.0, 0.3)
    )
    pb_mod = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(mod_law), mesh, n_elm_gp=1)
    )
    pb_mod.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_mod.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
    pb_mod.set_nr_criterion("Force")
    res_mod = TwoStageResident(pb_mod)
    pb_mod.change_assembly(res_mod, update=False)
    pb_mod.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver=res_mod,
    )
    mod_law.modular_material._elasticity = simcoon.modular.IsotropicElasticity(
        420000.0, 0.3
    )
    with pytest.raises(RuntimeError, match="configuration changed"):
        pb_mod.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=res_mod,
        )


def test_simcoon_metadata_providers_pass_resident_install_and_reuse():
    import simcoon

    if not hasattr(simcoon, "UmatBackendInfo"):
        pytest.skip("Requires Simcoon UmatBackendInfo metadata API")

    mesh, props, sol2, TwoStageResident = _two_stage_eliso_reference()

    def make_provider(meta):
        def provider(*args, **kwargs):
            return simcoon.umat(*args, **kwargs)

        provider.__simcoon_backend__ = meta
        return provider

    mapping_provider = make_provider(
        {
            "name": "demo_map",
            "standard_umats": ["ELISO", "MODUL"],
            "devices": ("cpu",),
        }
    )
    info_provider = make_provider(
        simcoon.UmatBackendInfo(
            name="demo_info",
            standard_umats=frozenset({"ELISO", "MODUL"}),
            devices=("cpu",),
        )
    )
    wrong_law_provider = make_provider(
        {"name": "demo_other", "standard_umats": ["EPICP"], "devices": ("cpu",)}
    )

    # Both documented metadata forms succeed for ELISO and modular MODUL.
    for prov in (mapping_provider, info_provider):
        for law in (
            fd.constitutivelaw.Simcoon("ELISO", props, umat=prov),
            fd.constitutivelaw.Simcoon.from_modular(
                simcoon.modular.elastic_model(210000.0, 0.3), umat=prov
            ),
        ):
            pb = fd.problem.NonLinear(
                fd.Assembly.create(fd.weakform.StressEquilibrium(law), mesh, n_elm_gp=1)
            )
            pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
            pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
            pb.set_nr_criterion("Force")
            res = TwoStageResident(pb)
            pb.change_assembly(res, update=False)
            pb.nlsolve(
                t0=0.0,
                dt=0.5,
                tmax=0.5,
                update_dt=False,
                print_info=0,
                increment_solver=res,
            )
            pb.nlsolve(
                t0=0.5,
                dt=0.5,
                tmax=1.0,
                update_dt=False,
                print_info=0,
                increment_solver=res,
            )
            np.testing.assert_allclose(pb.get_dof_solution(), sol2, atol=1e-12)

    # Provider that does not declare ELISO or MODUL in standard_umats is rejected as opaque.
    for law_bad in (
        fd.constitutivelaw.Simcoon("ELISO", props, umat=wrong_law_provider),
        fd.constitutivelaw.Simcoon.from_modular(
            simcoon.modular.elastic_model(210000.0, 0.3), umat=wrong_law_provider
        ),
    ):
        pb_bad = fd.problem.NonLinear(
            fd.Assembly.create(fd.weakform.StressEquilibrium(law_bad), mesh, n_elm_gp=1)
        )
        pb_bad.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        pb_bad.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-4)
        pb_bad.set_nr_criterion("Force")
        res_bad = TwoStageResident(pb_bad)
        pb_bad.change_assembly(res_bad, update=False)
        with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
            pb_bad.nlsolve(
                t0=0.0,
                dt=0.5,
                tmax=0.5,
                update_dt=False,
                print_info=0,
                increment_solver=res_bad,
            )


def test_class_level_callable_and_callable_dict_subclass_are_rejected(monkeypatch):
    ref = plate()
    exact = solve(ref)
    force = ref.get_ext_forces().copy()
    TrackedResident = _tracked_resident_class(exact, force)

    # 1) Mutable callable stored as a constitutive-law class attribute is opaque.
    class MutableScale:
        def __init__(self, scale):
            self.scale = scale

        def __call__(self):
            return self.scale

    class ClassCallableElastic(fd.constitutivelaw.ElasticIsotrop):
        scale_fn = MutableScale(1.0)

    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(5, 5, elm_type="tri3")
    pb_cls = fd.problem.NonLinear(
        fd.Assembly.create(
            fd.weakform.StressEquilibrium(ClassCallableElastic(1e3, 0.3)),
            mesh,
            n_elm_gp=1,
        )
    )
    pb_cls.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_cls.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_cls.set_nr_criterion("Force")
    res_cls = TrackedResident(pb_cls)
    pb_cls.change_assembly(res_cls, update=False)
    ClassCallableElastic.scale_fn.scale = 10.0
    with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
        pb_cls.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_cls
        )

    # Named non-resident factory is also NOT cached when class-level callable is present.
    calls = []

    def named_factory(problem, **options):
        calls.append(len(calls))
        return lambda p, m, t: (p.t_fact * exact, 1)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda group, name: named_factory
    )
    pb_named = fd.problem.NonLinear(
        fd.Assembly.create(
            fd.weakform.StressEquilibrium(ClassCallableElastic(1e3, 0.3)),
            mesh,
            n_elm_gp=1,
        )
    )
    pb_named.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_named.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_named.set_nr_criterion("Force")
    pb_named.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="cls_test",
    )
    pb_named.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="cls_test",
    )
    assert len(calls) == 2

    # 2) Callable dict subclass used as hardening function is rejected as opaque.
    class CallableDictHardening(dict):
        def __init__(self, modulus):
            super().__init__()
            self.modulus = modulus

        def __call__(self, p):
            return self.modulus * np.asarray(p)

    class CallableDictDeriv(dict):
        def __init__(self, modulus):
            super().__init__()
            self.modulus = modulus

        def __call__(self, p):
            return np.full_like(np.asarray(p, dtype=float), self.modulus)

    ep_dict = fd.constitutivelaw.ElastoPlasticity(1e3, 0.3, 10.0)
    h_dict = CallableDictHardening(100.0)
    dh_dict = CallableDictDeriv(100.0)
    ep_dict.set_hardening_function(
        "user", hardening_function=h_dict, hardening_function_derivative=dh_dict
    )
    pb_dict = fd.problem.NonLinear(
        fd.Assembly.create(fd.weakform.StressEquilibrium(ep_dict), mesh, n_elm_gp=1)
    )
    pb_dict.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
    pb_dict.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 1e-2)
    pb_dict.set_nr_criterion("Force")
    res_dict = TrackedResident(pb_dict)
    pb_dict.change_assembly(res_dict, update=False)
    h_dict.modulus = 1000.0
    dh_dict.modulus = 1000.0
    with pytest.raises(RuntimeError, match="opaque|cannot be verified"):
        pb_dict.nlsolve(
            dt=0.5, tmax=1.0, update_dt=False, print_info=0, increment_solver=res_dict
        )

    # 3) Callable dict subclass passed in increment_solver_options is NOT cached
    # unless it provides configuration_fingerprint().
    seen_settings = []

    def opt_factory(problem, **options):
        cfg = options["cfg"]
        seen_settings.append(cfg.modulus)
        return lambda p, m, t: (p.t_fact * exact, 1)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda group, name: opt_factory
    )
    pb_opt = plate()
    pb_opt.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="opt_test",
        increment_solver_options={"cfg": CallableDictHardening(1)},
    )
    pb_opt.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="opt_test",
        increment_solver_options={"cfg": CallableDictHardening(2)},
    )
    assert seen_settings == [1, 2]

    # With configuration_fingerprint(), equal configs reuse the cache and distinct ones miss.
    class FingerprintedDictOption(dict):
        def __init__(self, setting):
            super().__init__()
            self.setting = setting

        def configuration_fingerprint(self):
            return (self.setting,)

    fp_settings = []

    def fp_opt_factory(problem, **options):
        fp_settings.append(options["cfg"].setting)
        return lambda p, m, t: (p.t_fact * exact, 1)

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda group, name: fp_opt_factory
    )
    pb_opt_fp = plate()
    pb_opt_fp.nlsolve(
        t0=0.0,
        dt=0.25,
        tmax=0.25,
        update_dt=False,
        print_info=0,
        increment_solver="opt_fp_test",
        increment_solver_options={"cfg": FingerprintedDictOption(1)},
    )
    pb_opt_fp.nlsolve(
        t0=0.25,
        dt=0.25,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="opt_fp_test",
        increment_solver_options={"cfg": FingerprintedDictOption(1)},
    )
    pb_opt_fp.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="opt_fp_test",
        increment_solver_options={"cfg": FingerprintedDictOption(2)},
    )
    assert fp_settings == [1, 2]


def test_modular_hardening_models_pass_two_stage_resident_solve():
    import simcoon.modular as sm

    fd.ModelingSpace("2Dplane")
    mesh = fd.mesh.rectangle_mesh(3, 3, elm_type="tri3")
    el = sm.IsotropicElasticity(210000.0, 0.3)
    models = [
        sm.ModularMaterial(
            el,
            [
                sm.Plasticity(
                    sigma_Y=250.0,
                    isotropic_hardening=sm.LinearIsotropicHardening(1000.0),
                )
            ],
        ),
        sm.ModularMaterial(
            el,
            [
                sm.Plasticity(
                    sigma_Y=250.0,
                    kinematic_hardening=sm.ChabocheHardening(
                        terms=((5000.0, 50.0), (1000.0, 5.0))
                    ),
                )
            ],
        ),
        sm.ModularMaterial(
            el,
            [
                sm.Plasticity(
                    sigma_Y=250.0,
                    isotropic_hardening=sm.CombinedVoceHardening(
                        terms=((100.0, 10.0), (50.0, 2.0))
                    ),
                )
            ],
        ),
        sm.viscoelastic_model(210000.0, 0.3, [(50000.0, 0.3, 1e4, 1e4)]),
    ]
    for model in models:
        pb_ref = fd.problem.NonLinear(
            fd.Assembly.create(
                fd.weakform.StressEquilibrium(
                    fd.constitutivelaw.Simcoon.from_modular(model)
                ),
                mesh,
                n_elm_gp=1,
            )
        )
        pb_ref.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        pb_ref.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 5e-3)
        pb_ref.set_solver("direct_scipy")
        pb_ref.set_nr_criterion("Force")
        pb_ref.nlsolve(t0=0.0, dt=0.5, tmax=0.5, update_dt=False, print_info=0)
        sol1 = pb_ref.get_dof_solution().copy()
        f1 = pb_ref.get_ext_forces().copy()
        pb_ref.nlsolve(t0=0.5, dt=0.5, tmax=1.0, update_dt=False, print_info=0)
        sol2 = pb_ref.get_dof_solution().copy()
        f2 = pb_ref.get_ext_forces().copy()

        class ModularResident(IncrementAssembly):
            def __init__(self, pb, _s1=sol1, _f1=f1, _s2=sol2, _f2=f2):
                super().__init__(pb)
                self.stage = 0
                self._data = ((_s1, _f1), (_s2, _f2))

            def solve_trial(self, pb, limit, tolerance):
                s, f = self._data[self.stage]
                self.stage += 1
                self.force = f
                return s, 1

            def internal_force(self):
                return self.force

            def accept(self, pb):
                return {}

        pb = fd.problem.NonLinear(
            fd.Assembly.create(
                fd.weakform.StressEquilibrium(
                    fd.constitutivelaw.Simcoon.from_modular(model)
                ),
                mesh,
                n_elm_gp=1,
            )
        )
        pb.bc.add("Dirichlet", mesh.node_sets["left"], "Disp", 0.0)
        pb.bc.add("Dirichlet", mesh.node_sets["right"], "DispX", 5e-3)
        pb.set_nr_criterion("Force")
        res = ModularResident(pb)
        pb.change_assembly(res, update=False)
        pb.nlsolve(
            t0=0.0,
            dt=0.5,
            tmax=0.5,
            update_dt=False,
            print_info=0,
            increment_solver=res,
        )
        pb.nlsolve(
            t0=0.5,
            dt=0.5,
            tmax=1.0,
            update_dt=False,
            print_info=0,
            increment_solver=res,
        )
        np.testing.assert_allclose(pb.get_dof_solution(), sol2, atol=1e-12)


def test_cached_named_solver_isolates_and_revalidates_retained_options(monkeypatch):
    ref = plate()
    exact = solve(ref)

    # 1) Plain nested dict option: mutating the caller's dict after stage 1 must
    # not corrupt the cached solver when stage 2 passes a fresh equivalent dict.
    plain_observed = []
    plain_factory_calls = []

    def plain_factory(problem, **options):
        plain_factory_calls.append(len(plain_factory_calls))
        retained = options["cfg"]

        def solver(p, m, t):
            plain_observed.append(retained["precision"])
            return p.t_fact * exact, 1

        return solver

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda group, name: plain_factory
    )
    pb1 = plate()
    caller_cfg = {"precision": "fp64"}
    pb1.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="plain_opt",
        increment_solver_options={"cfg": caller_cfg},
    )
    caller_cfg["precision"] = "fp32"
    pb1.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="plain_opt",
        increment_solver_options={"cfg": {"precision": "fp64"}},
    )
    assert len(plain_factory_calls) == 1
    assert plain_observed == ["fp64", "fp64"]

    # 2) Fingerprinted custom dict subclass: mutating the retained object after
    # stage 1 invalidates the cache so a fresh fp64 request rebuilds cleanly.
    class FingerprintedConfig(dict):
        def __init__(self, precision):
            super().__init__()
            self.precision = precision

        def configuration_fingerprint(self):
            return (self.precision,)

    fp_observed = []
    fp_factory_calls = []

    def fp_factory(problem, **options):
        fp_factory_calls.append(len(fp_factory_calls))
        retained = options["cfg"]

        def solver(p, m, t):
            fp_observed.append(retained.precision)
            return p.t_fact * exact, 1

        return solver

    monkeypatch.setattr(
        "fedoo.problem.non_linear._load_solver", lambda group, name: fp_factory
    )
    pb2 = plate()
    opt1 = FingerprintedConfig("fp64")
    pb2.nlsolve(
        t0=0.0,
        dt=0.5,
        tmax=0.5,
        update_dt=False,
        print_info=0,
        increment_solver="fp_opt",
        increment_solver_options={"cfg": opt1},
    )
    opt1.precision = "fp32"
    pb2.nlsolve(
        t0=0.5,
        dt=0.5,
        tmax=1.0,
        update_dt=False,
        print_info=0,
        increment_solver="fp_opt",
        increment_solver_options={"cfg": FingerprintedConfig("fp64")},
    )
    assert len(fp_factory_calls) == 2
    assert fp_observed == ["fp64", "fp64"]


@pytest.mark.parametrize("between_stages", [False, True])
@pytest.mark.parametrize("preinstalled", [False, True])
def test_wrapped_resident_rechecks_retained_options(
    monkeypatch, between_stages, preinstalled
):
    import functools

    class Config:
        precision = "fp64"

        def configuration_fingerprint(self):
            return self.precision

    ref = plate()
    solution = solve(ref)
    Resident = _tracked_resident_class(solution, ref.get_ext_forces().copy())

    def factory(problem, cfg):
        if not preinstalled:
            problem.change_assembly(Resident(problem), update=False)
        resident = problem.assembly
        resident.cfg = cfg
        return functools.partial(resident)

    monkeypatch.setattr("fedoo.problem.non_linear._load_solver", lambda *_: factory)
    pb = plate()
    if preinstalled:
        pb.change_assembly(Resident(pb), update=False)
    options = dict(
        increment_solver="wrapped", increment_solver_options={"cfg": Config()}
    )
    step = dict(dt=0.5, update_dt=False, print_info=0)

    def mutate(problem):
        problem.assembly.cfg.precision = "fp32"

    if between_stages:
        pb.nlsolve(t0=0.0, tmax=0.5, **step, **options)
        mutate(pb)
        options = dict(increment_solver=pb.assembly, t0=0.5)
    else:
        options.update(callback=mutate, exec_callback_at_each_iter=True, t0=0.0)
    with pytest.raises(RuntimeError, match="options changed"):
        pb.nlsolve(tmax=1.0, **step, **options)
    assert pb.assembly.commits == 1


def test_unkeyed_material_subclass_needs_explicit_resident_contract():
    class Experiment(fd.constitutivelaw.ElasticIsotrop):
        pass

    pb = plate()
    pb.assembly.weakform.constitutivelaw = Experiment(1e3, 0.3)
    resident = IncrementAssembly(pb)
    pb.change_assembly(resident, update=False)
    with pytest.raises(RuntimeError, match="configuration_fingerprint"):
        solve(pb, resident)


def test_mesh_alias_change_between_trials_stops_before_second_commit():
    reference = plate()
    solution = solve(reference)
    Resident = _tracked_resident_class(solution, reference.get_ext_forces().copy())
    pb = plate()
    alias = pb.mesh.nodes.view()
    resident = Resident(pb)
    pb.change_assembly(resident, update=False)

    def mutate(problem):
        alias[0, 0] = np.nextafter(alias[0, 0], np.inf)

    with pytest.raises(RuntimeError, match="configuration changed"):
        solve(pb, resident, callback=mutate, exec_callback_at_each_iter=True)
    assert resident.commits == 1
    np.testing.assert_allclose(pb.get_dof_solution(), 0.5 * solution, atol=1e-12)


def test_cyclic_configuration_is_not_cacheable():
    from fedoo.problem._configuration import options_key

    values = []
    values.append(values)
    assert options_key({"values": values}) is None
