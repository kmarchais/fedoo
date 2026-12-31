"""Named solvers are optional and have the same contract as callables."""

from importlib import metadata

import numpy as np
import pytest

from fedoo.core.base import ProblemBase, _load_solver
from fedoo.core.modelingspace import ModelingSpace


@pytest.fixture(autouse=True)
def isolate_discovery():
    _load_solver.cache_clear()
    yield
    _load_solver.cache_clear()


def test_builtin_and_callable_skip_discovery(monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("built-in and callable solvers should not scan packages")

    monkeypatch.setattr(metadata, "entry_points", unexpected)
    problem = ProblemBase(space=ModelingSpace("2Dplane"))
    problem.set_solver("CG")
    problem.set_solver(np.linalg.solve)
    assert problem.solver is np.linalg.solve


def test_named_solver_is_loaded_once_and_receives_options(monkeypatch):
    lookups = []

    def discover(*, group, name):
        lookups.append((group, name))
        return [metadata.EntryPoint(name, "scipy.linalg:solve", group)]

    monkeypatch.setattr(metadata, "entry_points", discover)
    problem = ProblemBase(space=ModelingSpace("2Dplane"))
    problem.set_solver("Example", assume_a="pos")
    for _ in range(2):
        np.testing.assert_array_equal(problem._solve(np.eye(2), np.ones(2)), [1, 1])
    other = ProblemBase(space=problem.space)
    other.set_solver("example")
    assert other.solver is problem.solver
    assert lookups == [("fedoo.linear_solvers", "example")]


@pytest.mark.parametrize(
    "targets, error, message",
    [
        ([], NameError, "example"),
        (["numpy:sum", "numpy:max"], ValueError, "Multiple providers"),
        (["numpy:pi"], TypeError, "callable"),
        (["missing_fedoo_example:solve"], ModuleNotFoundError, "missing_fedoo_example"),
    ],
)
def test_failed_lookup_preserves_solver(monkeypatch, targets, error, message):
    def discover(*, group, name):
        return [metadata.EntryPoint(name, target, group) for target in targets]

    monkeypatch.setattr(metadata, "entry_points", discover)
    problem = ProblemBase(space=ModelingSpace("2Dplane"))
    previous = problem.solver
    with pytest.raises(error, match=message):
        problem.set_solver("example")
    assert problem.solver is previous
