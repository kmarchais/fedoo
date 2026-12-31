import numpy as np
import pytest
from scipy import sparse

import fedoo as fd


def _problem():
    space = fd.ModelingSpace("2Dstress")
    space.new_variable("Temp")
    mesh = fd.mesh.rectangle_mesh(nx=2, ny=2, elm_type="quad4")
    return fd.Problem(sparse.eye(4, format="csr"), mesh=mesh, space=space)


def test_constraint_view_and_last_mpc_removal():
    pb = _problem()
    with pytest.raises(RuntimeError, match="apply_boundary_conditions"):
        _ = pb.constraints
    pb.bc.add("Dirichlet", [0], "Temp", 3.0, start_value=0.0)
    mpc = fd.MPC([[1], [2], [0]], ["Temp"] * 3, [1.0, -2.0, -1.0])
    pb.bc.add(mpc)
    pb.apply_boundary_conditions()
    view = pb.constraints
    assert view.has_mpc
    np.testing.assert_array_equal(view.free_dofs, [2, 3])
    np.testing.assert_array_equal(view.blocked_dofs, [0])
    np.testing.assert_array_equal(np.sort(view.slave_dofs), [0, 1])
    np.testing.assert_array_equal(view.lifting, [3, 3, 0, 0])
    np.testing.assert_array_equal(view.expand_correction([4, 5]), [0, 8, 4, 5])
    np.testing.assert_array_equal(view.lift([4, 5]), [3, 11, 4, 5])
    np.testing.assert_array_equal(view.project_residual([1, 2, 3, 4]), [7, 4])
    for array in (view.free_dofs, view.blocked_dofs, view.slave_dofs, view.lifting):
        with pytest.raises(ValueError):
            array[0] = 9

    pb.bc.remove(mpc)
    pb.bc.add("Dirichlet", [1], "Temp", 1.0, start_value=0.0)
    pb.apply_boundary_conditions()
    assert not pb.constraints.has_mpc
    np.testing.assert_array_equal(np.sort(pb.constraints.blocked_dofs), [0, 1])
    np.testing.assert_array_equal(pb.constraints.lift([4, 5]), [3, 1, 4, 5])
