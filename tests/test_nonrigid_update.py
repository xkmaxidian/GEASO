from types import SimpleNamespace

import pytest
import torch

from GEASO.alignment.elastic_registration import ElasticRegistration


@pytest.mark.parametrize("num_inducing", [1, 2])
def test_full_batch_nonrigid_update_weights_each_source_point(num_inducing):
    source = torch.eye(2)
    pairs = torch.diag(torch.tensor([1.0, 0.5]))
    kernel = torch.tensor([[1.0, 0.5], [0.5, 1.0]])[:, :num_inducing]
    state = SimpleNamespace(
        SVI_mode=False,
        source_transformed_temp=source,
        coords_target=source.clone(),
        P=pairs,
        K_NA=pairs.sum(dim=1),
        GXU=kernel,
        GUU=kernel[:num_inducing],
        sigma2=1.0,
        lambda_VF=1.0,
    )

    ElasticRegistration.update_non_rigid(state)
    torch.testing.assert_close(state.displacement_source, torch.zeros_like(source))

    # Only the second point moves, and its correspondence has weight 0.5.
    state.coords_target[1] += torch.tensor([2.0, -1.0])
    ElasticRegistration.update_non_rigid(state)
    torch.testing.assert_close(state.PXB_term, torch.tensor([[0.0, 0.0], [1.0, -0.5]]))
