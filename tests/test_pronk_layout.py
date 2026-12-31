"""Check the property-major layout of generalized Maxwell materials."""

import numpy as np
import pytest

pytest.importorskip("simcoon")
from fedoo.constitutivelaw.simcoon_umat import Simcoon


@pytest.mark.parametrize("name", ["PRONK", "PRONK_closed"])
@pytest.mark.parametrize("points", [1, 5])
def test_pronk_state_size(name, points):
    props = np.array([3000, 0.3, 0, 2, 1000, 0.25, 200, 100, 500, 0.2, 400, 250])
    if points > 1:
        props = np.repeat(props[:, None], points, axis=1)
        props[0] += np.arange(points)
    law = Simcoon(name, props)
    assert isinstance(law.n_statev, int)
    assert law.n_statev == 21
    assert law.props.shape == (12, points)


@pytest.mark.parametrize("count", [1, 2.5])
def test_pronk_rejects_incompatible_branch_counts(count):
    props = np.zeros((12, 2))
    props[3] = [2, count] if count == 1 else count
    with pytest.raises(ValueError, match="branch count"):
        Simcoon("PRONK_closed", props)
