import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from GEASO.alignment.elastic_registration import ElasticRegistration


def rotation(degrees):
    angle = math.radians(degrees)
    return np.array(
        [[math.cos(angle), -math.sin(angle)],
         [math.sin(angle), math.cos(angle)]],
        dtype=np.float64,
    )


def rigid_state(step, mass_ratio, guidance=False, nonzero=False):
    source = np.array(
        [[-2.0, -0.7], [-0.4, 1.8], [1.1, -1.3], [2.4, 0.9], [0.3, 2.7]],
        dtype=np.float64,
    )
    source -= source.mean(axis=0)
    true_rotation = rotation(23.0)
    true_translation = np.array([[-0.23, 0.19]], dtype=np.float64)
    deformation = np.zeros_like(source)
    if nonzero:
        deformation = np.array(
            [[0.00, 0.00], [0.20, -0.10], [-0.04, 0.08],
             [0.10, 0.15], [-0.03, -0.06]],
            dtype=np.float64,
        )
    target = source @ true_rotation.T + true_translation + deformation
    batch = np.array([1, 3, 4], dtype=np.int64)
    coupling = np.zeros((len(source), len(batch)), dtype=np.float64)
    coupling[1, 0] = 0.20
    coupling[3, 1] = 0.80
    coupling[4, 2] = 0.30
    current_mass = float(coupling.sum())
    inlier_source = np.array(
        [[-1.6, 0.4], [0.5, -1.8], [1.7, 1.2]], dtype=np.float64
    )
    inlier_target = inlier_source @ true_rotation.T + true_translation
    inlier_weights = np.array([[0.21], [0.82], [0.37]], dtype=np.float64)

    def cv(value):
        return torch.as_tensor(value, dtype=torch.float64)

    state = SimpleNamespace(
        coords_source=cv(source),
        coords_target=cv(target),
        displacement_source=cv(deformation),
        P=cv(coupling),
        K_NA=cv(coupling.sum(axis=1)),
        K_NB=cv(coupling.sum(axis=0)),
        Sp=cv(current_mass * mass_ratio),
        sigma2=cv(0.73),
        nn_init_weight=0.61 if guidance else 0.0,
        inlier_source=cv(inlier_source),
        inlier_target=cv(inlier_target),
        inlier_P=cv(inlier_weights),
        rotation=cv(rotation(-11.0)),
        t=cv(np.array([[0.12, -0.09]], dtype=np.float64)),
        C=cv(np.eye(2)),
        SVI_mode=True,
        batch_idx=batch,
        step_size=cv(step),
    )
    return state, true_rotation, true_translation


@pytest.mark.parametrize("mass_ratio", [0.7, 1.3])
def test_rigid_update_uses_current_mass_before_averaging(mass_ratio):
    step = 0.37
    state, fitted_rotation, _ = rigid_state(step, mass_ratio)
    expected_rotation = step * fitted_rotation + (1.0 - step) * state.rotation.numpy()
    # Translation is fitted using the stored rotation after averaging.
    batch = state.batch_idx
    source = state.coords_source.numpy()[batch]
    target = state.coords_target.numpy()[batch]
    conditional_translation = np.average(
        target - source @ expected_rotation.T,
        axis=0,
        weights=state.K_NB.numpy(),
    ).reshape(1, 2)
    expected_t = step * conditional_translation + (1.0 - step) * state.t.numpy()

    ElasticRegistration.update_rigid(state)

    np.testing.assert_allclose(state.rotation, expected_rotation, rtol=0, atol=2e-11)
    np.testing.assert_allclose(state.t, expected_t, rtol=0, atol=2e-11)


@pytest.mark.parametrize("mass_ratio", [0.7, 1.3])
def test_final_rigid_fit_uses_current_mass(mass_ratio):
    state, expected_rotation, expected_t = rigid_state(0.37, mass_ratio)

    ElasticRegistration.get_optimal_R(state)

    np.testing.assert_allclose(state.optimal_R, expected_rotation, rtol=0, atol=2e-11)
    np.testing.assert_allclose(state.optimal_t, expected_t[0], rtol=0, atol=2e-11)


def test_rigid_update_with_deformed_points_and_undeformed_anchors():
    state, expected_rotation, expected_t = rigid_state(1.0, 1.0, guidance=True, nonzero=True)

    ElasticRegistration.update_rigid(state)

    np.testing.assert_allclose(state.rotation, expected_rotation, rtol=0, atol=2e-11)
    np.testing.assert_allclose(state.t, expected_t, rtol=0, atol=2e-11)
