"""Dense isoparametric operators for backends that assemble their own matrices."""

import numpy as np

from .element_list import get_default_n_gp, get_element
from .hexahedron import Hex8
from .triangle import Tri3, Tri3r

# Exact Lagrange-to-Bernstein and de Casteljau subdivision operators for the
# tri-quadratic Jacobian determinant det J of a trilinear Hex8 on [-1, 1]^3.
_HEX_T1D = np.array([[1.0, 0.0, 0.0], [-0.5, 2.0, -0.5], [0.0, 0.0, 1.0]])
_HEX_T27_T = np.kron(np.kron(_HEX_T1D, _HEX_T1D), _HEX_T1D).T
_HEX_SL = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.25, 0.5, 0.25]])
_HEX_SR = np.array([[0.25, 0.5, 0.25], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
_HEX_DN27_FLAT = None


def _hex8_dn27_flat():
    global _HEX_DN27_FLAT
    if _HEX_DN27_FLAT is None:
        g1 = np.array([-1.0, 0.0, 1.0])
        xi, eta, zeta = np.meshgrid(g1, g1, g1, indexing="ij")
        grid = np.column_stack((xi.ravel(), eta.ravel(), zeta.ravel()))
        dn27 = np.asarray(Hex8.shape_function_derivative(Hex8(8), grid), dtype=float)
        _HEX_DN27_FLAT = dn27.reshape(81, 8)
    return _HEX_DN27_FLAT


def _hex8_positive_jacobian(elem_coords, max_depth=6):
    """Conservatively verify det J(xi, eta, zeta) > 0 everywhere on [-1, 1]^3."""
    if len(elem_coords) == 0:
        return True
    dn_flat = _hex8_dn27_flat()
    jac = (dn_flat @ elem_coords.transpose(1, 0, 2).reshape(8, -1)).reshape(
        27, 3, -1, 3
    )
    det27 = (
        jac[:, 0, :, 0]
        * (jac[:, 1, :, 1] * jac[:, 2, :, 2] - jac[:, 1, :, 2] * jac[:, 2, :, 1])
        - jac[:, 0, :, 1]
        * (jac[:, 1, :, 0] * jac[:, 2, :, 2] - jac[:, 1, :, 2] * jac[:, 2, :, 0])
        + jac[:, 0, :, 2]
        * (jac[:, 1, :, 0] * jac[:, 2, :, 1] - jac[:, 1, :, 1] * jac[:, 2, :, 0])
    ).T
    if not np.isfinite(det27).all() or np.any(det27 <= 0.0):
        return False
    bern = (det27 @ _HEX_T27_T).reshape(-1, 3, 3, 3)
    ambiguous = bern[bern.min(axis=(1, 2, 3)) <= 0.0]
    if len(ambiguous) == 0:
        return True
    for _ in range(max_depth):
        for axis in (1, 2, 3):
            if axis == 1:
                left = np.einsum("ia,majk->mijk", _HEX_SL, ambiguous)
                right = np.einsum("ia,majk->mijk", _HEX_SR, ambiguous)
            elif axis == 2:
                left = np.einsum("jb,mibk->mijk", _HEX_SL, ambiguous)
                right = np.einsum("jb,mibk->mijk", _HEX_SR, ambiguous)
            else:
                left = np.einsum("kc,mijc->mijk", _HEX_SL, ambiguous)
                right = np.einsum("kc,mijc->mijk", _HEX_SR, ambiguous)
            ambiguous = np.concatenate((left, right), axis=0)
            if np.any(ambiguous[:, ::2, ::2, ::2] <= 0.0):
                return False
            ambiguous = ambiguous[ambiguous.min(axis=(1, 2, 3)) <= 0.0]
            if len(ambiguous) == 0:
                return True
    return False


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
    order. Only 2D and 3D full-dimensional isoparametric elements in global
    axes apply. Planar cells accept either winding. Solids require positive
    orientation.
    """
    if n_elm_gp is None:
        n_elm_gp = get_default_n_gp(elm_type)
    rule = get_element(elm_type)(n_elm_gp)
    coordinates = np.asarray(nodes, dtype=float)
    cells = np.asarray(elements)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] not in (2, 3)
        or cells.ndim != 2
        or cells.dtype.kind not in "iu"
        or np.any(cells < 0)
        or np.any(cells >= len(coordinates))
        or np.shape(rule.shape_function_derivative_gp)
        != (n_elm_gp, coordinates.shape[1], cells.shape[1])
    ):
        raise ValueError("Expected 2D or 3D full-dimensional isoparametric elements")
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
    geom_cls = next(
        cls
        for cls in type(rule).__mro__
        if not getattr(cls, "use_center_jacobian", False)
    )
    if geom_cls is Hex8:
        if not _hex8_positive_jacobian(elem_coords):
            raise ValueError("Invalid element Jacobian")
    else:
        xi_nd = getattr(rule, "xi_nd", None)
        if xi_nd is not None:
            dn_nodes = np.asarray(
                geom_cls.shape_function_derivative(
                    rule, np.asarray(xi_nd, dtype=float)
                ),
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
            coordinates.shape[1] == 2
            and np.any((signed_det > 0).any(axis=1) & (signed_det < 0).any(axis=1))
        )
    ):
        raise ValueError("Invalid element Jacobian")
    gradients = rule.inv_jacobian_matrix @ rule.shape_function_derivative_gp
    return gradients.swapaxes(0, 1), (rule.detJ * rule.w_pg).T
