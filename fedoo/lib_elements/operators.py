"""Dense isoparametric operators for backends that assemble their own matrices."""

import numpy as np

from .element_list import get_default_n_gp, get_element
from .triangle import Tri3, Tri3r


def reference_rule(elm_type, n_elm_gp=None):
    """Return reference gradients (point, direction, node) and quadrature weights.

    Use this small table when a backend computes Jacobians on its own device.
    """
    if n_elm_gp is None:
        n_elm_gp = get_default_n_gp(elm_type)
    rule = get_element(elm_type)(n_elm_gp)
    return (
        np.ascontiguousarray(rule.shape_function_derivative_gp, dtype=float),
        np.ascontiguousarray(rule.w_pg, dtype=float),
    )


def element_operators(elm_type, nodes, elements, n_elm_gp=None):
    """Return physical gradients and weights without constructing sparse operators.

    The arrays have axes (point, element, direction, local node) and
    (point, element). Flattening the first two axes gives Fedoo's Gauss-point
    order. Only full-dimensional isoparametric elements in global axes apply.
    Planar cells accept either winding. Solids require positive orientation.
    """
    if n_elm_gp is None:
        n_elm_gp = get_default_n_gp(elm_type)
    rule = get_element(elm_type)(n_elm_gp)
    coordinates = np.asarray(nodes, dtype=float)
    cells = np.asarray(elements)
    if (
        coordinates.ndim != 2
        or cells.ndim != 2
        or cells.dtype.kind not in "iu"
        or np.any(cells < 0)
        or np.any(cells >= len(coordinates))
        or np.shape(rule.shape_function_derivative_gp)
        != (n_elm_gp, coordinates.shape[1], cells.shape[1])
    ):
        raise ValueError("Expected full-dimensional isoparametric elements")
    if n_elm_gp == 1 and type(rule) in (Tri3, Tri3r):
        # Constant gradients. Avoid a dense inverse per cell on large meshes.
        x, y = coordinates[cells.T].transpose(2, 0, 1)
        det = (x[1] - x[0]) * (y[2] - y[0]) - (y[1] - y[0]) * (x[2] - x[0])
        if not np.isfinite(det).all() or np.any(det == 0):
            raise ValueError("Invalid element Jacobian")
        grad = np.empty((2, 3, len(cells)))
        grad[0] = y[1] - y[2], y[2] - y[0], y[0] - y[1]
        grad[1] = x[2] - x[1], x[0] - x[2], x[1] - x[0]
        grad /= det
        return grad.transpose(2, 0, 1)[None], (np.abs(det) * 0.5)[None]
    try:
        rule.compute_jacobian_with_inverse(coordinates[cells])
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular element Jacobian") from error
    signed_det = np.linalg.det(rule.jacobian_matrix)
    if coordinates.shape[1] == 2 and cells.shape[1] == 4:
        p0, p1, p2, p3 = coordinates[cells].transpose(1, 0, 2)
        e01, e03 = p1 - p0, p3 - p0
        e12, e32 = p2 - p1, p2 - p3
        corners = 0.25 * np.column_stack(
            (
                e01[:, 0] * e03[:, 1] - e01[:, 1] * e03[:, 0],
                e01[:, 0] * e12[:, 1] - e01[:, 1] * e12[:, 0],
                e32[:, 0] * e12[:, 1] - e32[:, 1] * e12[:, 0],
                e32[:, 0] * e03[:, 1] - e32[:, 1] * e03[:, 0],
            )
        )
        signed_det = np.concatenate((signed_det, corners), axis=1)
    if (
        not np.isfinite(rule.detJ).all()
        or not np.isfinite(signed_det).all()
        or np.any(signed_det == 0)
        or (coordinates.shape[1] == 3 and np.any(signed_det < 0))
        or (
            coordinates.shape[1] == 2
            and np.any((signed_det > 0).any(axis=1) & (signed_det < 0).any(axis=1))
        )
    ):
        raise ValueError("Invalid element Jacobian")
    gradients = rule.inv_jacobian_matrix @ rule.shape_function_derivative_gp
    return gradients.swapaxes(0, 1), (rule.detJ * rule.w_pg).T
