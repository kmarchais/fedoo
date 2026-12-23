"""Force equilibrium for externally managed displacement increments."""

from __future__ import annotations

from math import inf, isfinite, sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


def force_error(
    residual_squared: float,
    internal_squared: float,
    reference_force: Callable[[float], float],
) -> tuple[float, float]:
    """Return relative error and force scale, rejecting invalid device reductions."""
    # A sum of squares cannot be negative. Clamping it with max(0, value)
    # would also turn NaN into zero and allow a failed trial to converge.
    if not (0 <= residual_squared < inf and 0 <= internal_squared < inf):
        return inf, inf
    scale = reference_force(sqrt(internal_squared))
    if not isfinite(scale) or scale <= 0:
        return inf, inf
    return sqrt(residual_squared) / scale, scale


MAX_BACKTRACKS = 5
_MIN_STEP = 1e-4
_STRONG_REDUCTION = 0.5
_FULL_STEP_LIMIT = 0.99
_SECANT_LIMIT = 1.05


def _is_valid(valid: bool, error: float, scale: float) -> bool:
    return bool(valid) and isfinite(error) and error >= 0.0 and 0.0 < scale < inf


def solve_equilibrium(
    initial: tuple[bool, float, float] | None,
    correct: Callable[[int, float, float], None],
    evaluate: Callable[[float], tuple[bool, float, float]],
    *,
    limit: int,
    tolerance: float,
    work: Callable[[], float] | None = None,
    linearized: bool = False,
) -> tuple[bool, int, float]:
    """Run force-controlled Newton corrections on provider-owned vectors.

    `initial` and `evaluate(step)` give (valid, relative error, force scale).
    `correct(iteration, error, scale)` saves the current iterate and solves
    for its correction. Repeated evaluations must use that same base.
    Supply `work()` for a line search along the correction, or omit it
    for full steps. A linearized initial residual requires a full correction
    before acceptance. Pass initial=None for an already computed predictor.
    Such a predictor counts as one correction and can backtrack if invalid.

    Return (converged, correction count, relative error). The caller retains
    the trial. Only Fedoo's independent residual check can commit history.
    """
    count = 0
    if initial is None:
        if limit < 1:
            return False, 0, inf
        count = 1
        for attempt in range(MAX_BACKTRACKS + 1):
            valid, error, scale = evaluate(0.5**attempt)
            if _is_valid(valid, error, scale):
                break
    else:
        valid, error, scale = initial
    while _is_valid(valid, error, scale):
        if not linearized and error <= tolerance:
            return True, count, error
        if count >= limit:
            return False, count, error
        correct(count, error, scale)
        count += 1
        if linearized or work is None:
            valid, error, scale = evaluate(1.0)
            linearized = False
        else:
            valid, error, scale = _search_direction(
                evaluate, work, error, tolerance, work()
            )
    return False, count, inf


def _search_direction(
    evaluate: Callable[[float], tuple[bool, float, float]],
    work: Callable[[], float],
    previous_error: float,
    tolerance: float,
    initial_work: float,
) -> tuple[bool, float, float]:
    """Scale a free-DOF correction using the residual projected on its direction.

    Each evaluation rebuilds the trial from the same base displacement and
    committed history. Leave the selected trial active for the next Newton
    iteration. Only the outer force criterion can accept an increment.
    """
    lower, lower_work = 0.0, initial_work
    upper, upper_work = None, 0.0
    best_step, best_error, best_index = None, inf, -1
    attempt = 0
    step = 1.0
    valid, error, scale = False, inf, inf
    for attempt in range(MAX_BACKTRACKS + 1):
        valid, error, scale = evaluate(step)
        valid = _is_valid(valid, error, scale)
        if valid and error <= tolerance:
            return True, error, scale
        if valid and error < best_error:
            best_step, best_error, best_index = step, error, attempt
        projected = work() if valid else float("nan")
        if valid and _sufficient_decrease(
            step, error / previous_error, initial_work, projected, first=not attempt
        ):
            return True, error, scale

        # Interpolate a zero of the directional work only inside a bracket.
        bracketed = True
        if initial_work > 0 and projected < 0:
            upper, upper_work = step, projected
        elif initial_work > 0 and projected > 0 and upper is not None:
            lower, lower_work = step, projected
        else:
            bracketed = False
        candidate = 0.5 * step
        if bracketed and upper is not None:
            fraction = min(max(lower_work / (lower_work - upper_work), 0.1), 0.8)
            candidate = lower + (upper - lower) * fraction
        if candidate < _MIN_STEP or attempt == MAX_BACKTRACKS:
            break
        step = candidate

    if best_index == attempt:
        return True, error, scale
    return evaluate(best_step) if best_step is not None else (False, inf, inf)


def _sufficient_decrease(
    step: float, ratio: float, initial: float, projected: float, *, first: bool
) -> bool:
    if first:
        return ratio <= _STRONG_REDUCTION or (
            ratio <= _FULL_STEP_LIMIT and (initial <= 0 or projected >= -0.5 * initial)
        )
    return (
        initial > 0 and abs(projected) <= 0.5 * initial and ratio <= _SECANT_LIMIT
    ) or ratio <= 1 - 1e-4 * step
