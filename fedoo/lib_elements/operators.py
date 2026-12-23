"""Dense isoparametric operators for backends that assemble their own matrices."""

import functools
import math

import numpy as np

from .element_list import get_default_n_gp, get_element
from .hexahedron import Hex8, Hex8r, Hex20, Hex20r
from .quadrangle import Quad4, Quad4r, Quad8, Quad9
from .tetrahedron import Tet4, Tet4r, Tet10, Tet10r
from .triangle import Tri3, Tri3r, Tri6, Tri6r

# Exact verified element classes mapped to (geometry_cls, family, det_J_degree):
#   "const": constant Jacobian (Tri3, Tet4)
#   "tensor": tensor-product Bernstein check on [-1, 1]^ndim
#   "simplex": barycentric simplex Bernstein check
_VERIFIED_ELEMENTS = {
    Tri3: (Tri3, "const", 0),
    Tri3r: (Tri3, "const", 0),
    Tet4: (Tet4, "const", 0),
    Tet4r: (Tet4, "const", 0),
    Quad4: (Quad4, "tensor", 1),
    Quad4r: (Quad4, "tensor", 1),
    Quad8: (Quad8, "tensor", 3),
    Quad9: (Quad9, "tensor", 3),
    Hex8: (Hex8, "tensor", 2),
    Hex8r: (Hex8, "tensor", 2),
    Hex20: (Hex20, "tensor", 5),
    Hex20r: (Hex20, "tensor", 5),
    Tri6: (Tri6, "simplex", 2),
    Tri6r: (Tri6, "simplex", 2),
    Tet10: (Tet10, "simplex", 3),
    Tet10r: (Tet10, "simplex", 3),
}


@functools.lru_cache(maxsize=16)
def _tensor_ops_1d(deg):
    t = np.linspace(-1.0, 1.0, deg + 1)
    u = 0.5 * (1.0 + t)
    v = 0.5 * (1.0 - t)
    vand = np.empty((deg + 1, deg + 1))
    for j in range(deg + 1):
        vand[:, j] = math.comb(deg, j) * (v ** (deg - j)) * (u**j)
    l2b = np.linalg.inv(vand)
    s_left = np.zeros((deg + 1, deg + 1))
    s_right = np.zeros((deg + 1, deg + 1))
    for i in range(deg + 1):
        for j in range(i + 1):
            s_left[i, j] = math.comb(i, j) * (0.5**i)
        for j in range(i, deg + 1):
            s_right[i, j] = math.comb(deg - i, j - i) * (0.5 ** (deg - i))
    return t, l2b, s_left, s_right


@functools.lru_cache(maxsize=16)
def _tensor_dn_flat(geom_cls, ndim, deg):
    t, _, _, _ = _tensor_ops_1d(deg)
    mesh = np.meshgrid(*([t] * ndim), indexing="ij")
    grid = np.column_stack([m.ravel() for m in mesh])
    dn = np.asarray(geom_cls.shape_function_derivative(geom_cls(), grid), dtype=float)
    return dn.reshape(len(grid) * ndim, -1), len(grid)


def _simplex_lattice(ndim, deg):
    out = []

    def rec(rem, axis, cur):
        if axis == ndim:
            out.append(cur + (rem,))
            return
        for v in range(rem + 1):
            rec(rem - v, axis + 1, cur + (v,))

    rec(deg, 0, ())
    return tuple(out)


def _simplex_bernstein(bary, indices, deg):
    d_fact = math.factorial(deg)
    vand = np.empty((len(bary), len(indices)))
    for j, alpha in enumerate(indices):
        coeff = d_fact / math.prod(math.factorial(a) for a in alpha)
        val = np.full(len(bary), coeff)
        for k, a in enumerate(alpha):
            if a:
                val = val * (bary[:, k] ** a)
        vand[:, j] = val
    return vand


@functools.lru_cache(maxsize=8)
def _simplex_ops(geom_cls, ndim, deg):
    indices = _simplex_lattice(ndim, deg)
    bary = np.array(indices, dtype=float) / deg
    grid = bary[:, 1:]
    l2b = np.linalg.inv(_simplex_bernstein(bary, indices, deg))
    corners = tuple(i for i, alpha in enumerate(indices) if max(alpha) == deg)
    if ndim == 2:
        v = np.eye(3)
        m01, m02, m12 = 0.5 * (v[0] + v[1]), 0.5 * (v[0] + v[2]), 0.5 * (v[1] + v[2])
        children = (
            np.array([v[0], m01, m02]),
            np.array([m01, v[1], m12]),
            np.array([m02, m12, v[2]]),
            np.array([m12, m02, m01]),
        )
    else:
        v = np.eye(4)
        m = {(i, j): 0.5 * (v[i] + v[j]) for i in range(4) for j in range(i + 1, 4)}
        children = (
            np.array([v[0], m[0, 1], m[0, 2], m[0, 3]]),
            np.array([m[0, 1], v[1], m[1, 2], m[1, 3]]),
            np.array([m[0, 2], m[1, 2], v[2], m[2, 3]]),
            np.array([m[0, 3], m[1, 3], m[2, 3], v[3]]),
            np.array([m[0, 3], m[1, 2], m[0, 1], m[0, 2]]),
            np.array([m[0, 3], m[1, 2], m[0, 2], m[2, 3]]),
            np.array([m[0, 3], m[1, 2], m[2, 3], m[1, 3]]),
            np.array([m[0, 3], m[1, 2], m[1, 3], m[0, 1]]),
        )
    splits = tuple(
        (l2b @ _simplex_bernstein(bary @ child, indices, deg)).T for child in children
    )
    dn = np.asarray(geom_cls.shape_function_derivative(geom_cls(), grid), dtype=float)
    return dn.reshape(len(grid) * ndim, -1), len(grid), l2b.T, corners, splits


def _eval_det(dn_flat, n_pts, elem_coords, ndim):
    n_nodes = elem_coords.shape[1]
    jac = (dn_flat @ elem_coords.transpose(1, 0, 2).reshape(n_nodes, -1)).reshape(
        n_pts, ndim, -1, ndim
    )
    # Also compute scale-safe row-normalized determinant so extreme coordinate
    # rescaling (e.g. 2**-600) cannot underflow det_scale to 0.
    jac_m = jac.transpose(2, 0, 1, 3)  # (n_elm, n_pts, ndim, ndim)
    row_max = np.max(np.abs(jac_m), axis=-1, keepdims=True)
    if not np.isfinite(row_max).all() or np.any(row_max == 0.0):
        return None, None, None
    unit = jac_m / row_max
    unit_scale = np.prod(np.linalg.norm(unit, axis=-1), axis=-1)
    if ndim == 2:
        det = (jac[:, 0, :, 0] * jac[:, 1, :, 1] - jac[:, 0, :, 1] * jac[:, 1, :, 0]).T
        unit_det = unit[:, :, 0, 0] * unit[:, :, 1, 1] - (
            unit[:, :, 0, 1] * unit[:, :, 1, 0]
        )
        return det, unit_det, unit_scale
    det = (
        jac[:, 0, :, 0]
        * (jac[:, 1, :, 1] * jac[:, 2, :, 2] - jac[:, 1, :, 2] * jac[:, 2, :, 1])
        - jac[:, 0, :, 1]
        * (jac[:, 1, :, 0] * jac[:, 2, :, 2] - jac[:, 1, :, 2] * jac[:, 2, :, 0])
        + jac[:, 0, :, 2]
        * (jac[:, 1, :, 0] * jac[:, 2, :, 1] - jac[:, 1, :, 1] * jac[:, 2, :, 0])
    ).T
    unit_det = (
        unit[:, :, 0, 0]
        * (unit[:, :, 1, 1] * unit[:, :, 2, 2] - unit[:, :, 1, 2] * unit[:, :, 2, 1])
        - unit[:, :, 0, 1]
        * (unit[:, :, 1, 0] * unit[:, :, 2, 2] - unit[:, :, 1, 2] * unit[:, :, 2, 0])
        + unit[:, :, 0, 2]
        * (unit[:, :, 1, 0] * unit[:, :, 2, 1] - unit[:, :, 1, 1] * unit[:, :, 2, 0])
    )
    return det, unit_det, unit_scale


def _jacobian_rank_ok(jac):
    """Check full rank after normalizing each Jacobian row to unit max-norm."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        row_max = np.max(np.abs(jac), axis=-1, keepdims=True)
        if not np.isfinite(row_max).all() or np.any(row_max == 0.0):
            return False
        unit = jac / row_max
        unit_det = np.linalg.det(unit)
        unit_scale = np.prod(np.linalg.norm(unit, axis=-1), axis=-1)
        return bool(
            np.isfinite(unit_det).all()
            and np.isfinite(unit_scale).all()
            and np.all(np.abs(unit_det) > 1e-12 * unit_scale)
        )


def _normalize_det_sign(det, unit_det, unit_scale, ndim):
    if (
        det is None
        or not np.isfinite(det).all()
        or not np.isfinite(unit_det).all()
        or not np.isfinite(unit_scale).all()
        or np.any(np.abs(unit_det) <= 1e-12 * unit_scale)
        or np.any(det == 0.0)
    ):
        return None
    if ndim == 2:
        if np.any((det > 0.0).any(axis=1) & (det < 0.0).any(axis=1)):
            return None
        return np.where(det[:, :1] < 0.0, -det, det)
    if np.any(det <= 0.0):
        return None
    return det


def _tensor_jacobian_valid(geom_cls, elem_coords, ndim, deg, max_depth=6):
    if len(elem_coords) == 0:
        return True
    _, l2b, s_left, s_right = _tensor_ops_1d(deg)
    dn_flat, n_pts = _tensor_dn_flat(geom_cls, ndim, deg)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        det, unit_det, unit_scale = _eval_det(dn_flat, n_pts, elem_coords, ndim)
    det = _normalize_det_sign(det, unit_det, unit_scale, ndim)
    if det is None:
        return False
    det = det / np.max(det, axis=1, keepdims=True)
    bern = det.reshape((-1,) + (deg + 1,) * ndim)
    for axis in range(1, ndim + 1):
        bern = np.moveaxis(np.tensordot(bern, l2b, axes=([axis], [1])), -1, axis)
    if not np.isfinite(bern).all():
        return False
    axes = tuple(range(1, ndim + 1))
    ambiguous = bern[bern.min(axis=axes) <= 0.0]
    if len(ambiguous) == 0:
        return True
    corners = (slice(None),) + (slice(None, None, deg),) * ndim
    for _ in range(max_depth):
        for axis in range(1, ndim + 1):
            left = np.moveaxis(
                np.tensordot(ambiguous, s_left, axes=([axis], [1])), -1, axis
            )
            right = np.moveaxis(
                np.tensordot(ambiguous, s_right, axes=([axis], [1])), -1, axis
            )
            ambiguous = np.concatenate((left, right), axis=0)
            if np.any(ambiguous[corners] <= 0.0):
                return False
            ambiguous = ambiguous[ambiguous.min(axis=axes) <= 0.0]
            if len(ambiguous) == 0:
                return True
    return False


def _simplex_jacobian_valid(geom_cls, elem_coords, ndim, deg, max_depth=5):
    if len(elem_coords) == 0:
        return True
    dn_flat, n_pts, l2b_t, corners, splits = _simplex_ops(geom_cls, ndim, deg)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        det, unit_det, unit_scale = _eval_det(dn_flat, n_pts, elem_coords, ndim)
    det = _normalize_det_sign(det, unit_det, unit_scale, ndim)
    if det is None:
        return False
    det = det / np.max(det, axis=1, keepdims=True)
    bern = det @ l2b_t
    if not np.isfinite(bern).all():
        return False
    ambiguous = bern[bern.min(axis=1) <= 0.0]
    if len(ambiguous) == 0:
        return True
    for _ in range(max_depth):
        ambiguous = np.concatenate([ambiguous @ split for split in splits], axis=0)
        if np.any(ambiguous[:, corners] <= 0.0):
            return False
        ambiguous = ambiguous[ambiguous.min(axis=1) <= 0.0]
        if len(ambiguous) == 0:
            return True
    return False


def _resolve_rule(elm_type, n_elm_gp):
    cls = get_element(elm_type)
    if n_elm_gp is None:
        n_elm_gp = getattr(cls, "default_n_gp", None)
        if n_elm_gp is None:
            n_elm_gp = get_default_n_gp(elm_type)
    return cls(n_elm_gp), n_elm_gp


def reference_rule(elm_type, n_elm_gp=None):
    """Return reference gradients (point, direction, node) and quadrature weights.

    Use this small table when a backend computes Jacobians on its own device.
    """
    rule, _ = _resolve_rule(elm_type, n_elm_gp)
    return (
        np.ascontiguousarray(rule.shape_function_derivative_gp, dtype=float),
        np.ascontiguousarray(rule.w_pg, dtype=float),
    )


def element_operators(elm_type, nodes, elements, n_elm_gp=None):
    """Return physical gradients and weights without constructing sparse operators.

    The arrays have axes (point, element, direction, local node) and
    (point, element). Flattening the first two axes gives Fedoo's Gauss-point
    order. Supported continuum families are tri3/tri6, quad4/quad8/quad9,
    tet4/tet10, hex8/hex20 (and their reduced-integration variants). Planar
    cells accept either consistent winding. Solids require positive orientation.
    """
    rule, n_elm_gp = _resolve_rule(elm_type, n_elm_gp)
    spec = _VERIFIED_ELEMENTS.get(type(rule))
    if spec is None:
        raise ValueError(f"Unsupported element type {elm_type!r} for element_operators")
    geom_cls, family, deg = spec
    if isinstance(nodes, np.ma.MaskedArray) or isinstance(elements, np.ma.MaskedArray):
        raise ValueError("Masked arrays are not supported")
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
        e1x, e1y = x[1] - x[0], y[1] - y[0]
        e2x, e2y = x[2] - x[0], y[2] - y[0]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            det = e1x * e2y - e1y * e2x
            s1 = np.maximum(np.abs(e1x), np.abs(e1y))
            s2 = np.maximum(np.abs(e2x), np.abs(e2y))
            if (
                not np.isfinite(det).all()
                or not np.isfinite(s1).all()
                or not np.isfinite(s2).all()
                or np.any(s1 == 0.0)
                or np.any(s2 == 0.0)
                or np.any(det == 0.0)
            ):
                raise ValueError("Invalid element Jacobian")
            u1x, u1y = e1x / s1, e1y / s1
            u2x, u2y = e2x / s2, e2y / s2
            unit_det = u1x * u2y - u1y * u2x
            unit_scale = np.hypot(u1x, u1y) * np.hypot(u2x, u2y)
            if np.any(np.abs(unit_det) <= 1e-12 * unit_scale):
                raise ValueError("Invalid element Jacobian")
            grad = np.empty((2, 3, len(cells)))
            grad[0] = y[1] - y[2], y[2] - y[0], y[0] - y[1]
            grad[1] = x[2] - x[1], x[0] - x[2], x[1] - x[0]
            grad /= det
            weights = (np.abs(det) * 0.5)[None]
        if (
            not np.isfinite(grad).all()
            or not np.isfinite(weights).all()
            or np.any(weights <= 0.0)
        ):
            raise ValueError("Invalid element Jacobian")
        return grad.transpose(2, 0, 1)[None], weights
    elem_coords = coordinates[cells]
    try:
        rule.compute_jacobian_with_inverse(elem_coords)
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular element Jacobian") from error
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        signed_det = np.linalg.det(rule.jacobian_matrix)
    if not _jacobian_rank_ok(rule.jacobian_matrix):
        raise ValueError("Invalid element Jacobian")
    if family == "tensor":
        if not _tensor_jacobian_valid(geom_cls, elem_coords, coordinates.shape[1], deg):
            raise ValueError("Invalid element Jacobian")
    elif family == "simplex":
        if not _simplex_jacobian_valid(
            geom_cls, elem_coords, coordinates.shape[1], deg
        ):
            raise ValueError("Invalid element Jacobian")
    if (
        not np.isfinite(rule.detJ).all()
        or np.any(rule.detJ <= 0.0)
        or not np.isfinite(signed_det).all()
        or np.any(signed_det == 0.0)
        or (coordinates.shape[1] == 3 and np.any(signed_det < 0))
        or (
            coordinates.shape[1] == 2
            and np.any((signed_det > 0).any(axis=1) & (signed_det < 0).any(axis=1))
        )
    ):
        raise ValueError("Invalid element Jacobian")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gradients = (
            rule.inv_jacobian_matrix @ rule.shape_function_derivative_gp
        ).swapaxes(0, 1)
        weights = (rule.detJ * rule.w_pg).T
        expected_sign = np.sign(rule.w_pg)[:, None]
        total_measure = np.sum(weights, axis=0)
    if (
        not np.isfinite(gradients).all()
        or not np.isfinite(weights).all()
        or not np.isfinite(total_measure).all()
        or np.any(np.sign(weights) != expected_sign)
        or np.any(total_measure <= 0.0)
    ):
        raise ValueError("Invalid element Jacobian")
    return gradients, weights
