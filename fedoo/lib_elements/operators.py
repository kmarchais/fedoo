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
    elem_coords = coordinates[cells]
    try:
        rule.compute_jacobian_with_inverse(elem_coords)
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular element Jacobian") from error
    signed_det = np.linalg.det(rule.jacobian_matrix)
    xi_nd = getattr(rule, "xi_nd", None)
    if xi_nd is not None:
        geom_cls = next(
            cls
            for cls in type(rule).__mro__
            if not getattr(cls, "use_center_jacobian", False)
        )
        dn_nodes = np.asarray(
            geom_cls.shape_function_derivative(rule, np.asarray(xi_nd, dtype=float)),
            dtype=float,
        )
        if dn_nodes.shape == (len(xi_nd), coordinates.shape[1], cells.shape[1]):
            node_det = np.linalg.det(dn_nodes @ elem_coords[:, None])
            signed_det = np.concatenate((signed_det, node_det), axis=1)
    if (
        not np.isfinite(rule.detJ).all()
        or not np.isfinite(signed_det).all()
        or np.any(signed_det == 0)
        or (coordinates.shape[1] == 3 and np.any(signed_det < 0))
        or (
            coordinates.shape[1] < 3
            and np.any((signed_det > 0).any(axis=1) & (signed_det < 0).any(axis=1))
        )
    ):
        raise ValueError("Invalid element Jacobian")
    gradients = rule.inv_jacobian_matrix @ rule.shape_function_derivative_gp
    return gradients.swapaxes(0, 1), (rule.detJ * rule.w_pg).T
