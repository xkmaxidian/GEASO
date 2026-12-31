from types import SimpleNamespace

import pytest
import torch

from GEASO.alignment.elastic_registration import ElasticRegistration


@pytest.mark.parametrize(
    "weight, guidance_shift, expected",
    [
        (0.0, [0.0, -2.0], [2.0, -4.0]),
        (1.0, [2.0, -4.0], [2.0, -4.0]),
        (1.0, [0.0, -2.0], [1.0, -3.0]),
    ],
)
def test_rigid_translation_counts_guidance_once(weight, guidance_shift, expected):
    # With equal total weights, the translation is the mean of the two shifts.
    source = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, -2.0], [0.0, 2.0]])
    pairs = torch.eye(len(source))
    state = SimpleNamespace(
        coords_source=source,
        coords_target=source + torch.tensor([2.0, -4.0]),
        displacement_source=torch.zeros_like(source),
        P=pairs,
        K_NA=pairs.sum(dim=1),
        K_NB=pairs.sum(dim=0),
        Sp=pairs.sum(),
        sigma2=1.0,
        nn_init_weight=weight,
        inlier_source=source,
        inlier_target=source + torch.tensor(guidance_shift),
        inlier_P=torch.ones(len(source), 1),
        C=torch.eye(2),
        SVI_mode=True,
        batch_idx=torch.arange(len(source)),
        step_size=1.0,
    )

    ElasticRegistration.update_rigid(state)

    torch.testing.assert_close(state.rotation, torch.eye(2))
    torch.testing.assert_close(state.t, torch.tensor([expected]))
