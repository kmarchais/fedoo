from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

import fedoo as fd
import fedoo.core.base as base


def _problem():
    space = fd.ModelingSpace("2Dstress")
    space.new_variable("Temp")
    mesh = fd.mesh.rectangle_mesh(nx=2, ny=2, elm_type="quad4")
    return fd.Problem(sparse.eye(4, format="csr"), mesh=mesh, space=space)


def test_invalidate_rebuilds_reduced_matrix_without_reuse():
    pb = _problem()
    pb.set_solver("direct_scipy")
    pb.apply_boundary_conditions()
    pb.set_B(np.ones(4))
    pb.solve()
    np.testing.assert_allclose(pb.get_X(), 1.0)
    pb.get_A().data *= 2
    pb.invalidate_factorization()
    pb.solve()
    np.testing.assert_allclose(pb.get_X(), 0.5)


@pytest.mark.parametrize("named", [False, True])
def test_prepared_solver_lifecycle(monkeypatch, named):
    pb = _problem()
    events = []

    def solver(matrix, rhs, *, option):
        events.append("ordinary")
        return rhs / matrix.diagonal()

    def prepare(matrix, *, option):
        assert option == 7
        events.append(matrix.shape)
        diagonal = matrix.diagonal()
        return SimpleNamespace(
            solve=lambda rhs: rhs / diagonal, close=lambda: events.append("close")
        )

    solver.prepare = prepare
    monkeypatch.setattr(base, "_load_solver", lambda group, name: solver)
    pb.set_solver("plugin" if named else solver, option=7)
    pb.bc.add("Neumann", [3], "Temp", 4.0, start_value=0.0)
    pb.apply_boundary_conditions()
    pb.solve()
    assert events == ["ordinary"]
    pb.set_reuse_factorization(True)
    assert events == ["ordinary"]
    pb.solve()
    pb.apply_boundary_conditions(0.5)
    pb.solve()
    np.testing.assert_allclose(pb.get_X(), [0, 0, 0, 2])
    assert events == ["ordinary", (4, 4)]

    pb.get_A().data *= 2
    pb.invalidate_factorization()
    assert events[-1] == "close"
    pb.solve()
    np.testing.assert_allclose(pb.get_X(), [0, 0, 0, 1])
    pb.bc.add("Dirichlet", [0], "Temp", 0)
    pb.apply_boundary_conditions()
    pb.solve()
    assert events[2:] == ["close", (4, 4), "close", (3, 3)]
    with pytest.raises(TypeError, match="prepare"):
        pb.set_solver(lambda matrix, rhs: rhs)
    assert pb.solver is solver
    pb.set_solver(solver, option=7)
    pb.solve()
    pb.set_reuse_factorization(False)
    pb.set_reuse_factorization(False)
    pb.solve()
    assert events[6:] == ["close", (3, 3), "close", "ordinary"]


def test_external_reuse_requires_prepare_and_solve():
    pb = _problem()

    def solver(matrix, rhs):
        return rhs

    pb.set_solver(solver)
    with pytest.raises(TypeError, match="prepare"):
        pb.set_reuse_factorization(True)
    solver.prepare = lambda matrix: object()
    pb.set_reuse_factorization(True)
    pb.apply_boundary_conditions()
    with pytest.raises(TypeError, match="solve"):
        pb.solve()
