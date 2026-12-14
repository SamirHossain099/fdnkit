import warnings

import numpy as np
import pytest
import scipy.linalg as LA

from fdnkit.fodn import FODN, FODNResult, HaarWaveletTransform, fit_fodn
from fdnkit.synthetic import synthetic_ieeg


def test_fodn_runs_and_shapes():
    sig, _ = synthetic_ieeg(n_channels=6, n_samples=1000, seed=0)
    res = fit_fodn(sig, n_iter=3)
    assert isinstance(res, FODNResult)
    assert res.alpha.shape == (6,)
    assert res.coupling.shape == (6, 6)
    assert res.eigenvalues.shape == (6,)
    assert res.dominant_eigvec.shape == (6,)


def test_fodn_outputs_finite():
    sig, _ = synthetic_ieeg(n_channels=5, n_samples=800, seed=1)
    res = fit_fodn(sig, n_iter=2)
    assert np.all(np.isfinite(res.alpha))
    assert np.all(np.isfinite(res.coupling))
    assert np.isfinite(res.leading_eig)
    assert 0.0 <= res.sparseness <= 1.0


def test_fodn_deterministic():
    sig, _ = synthetic_ieeg(n_channels=5, n_samples=800, seed=2)
    a = fit_fodn(sig, n_iter=2)
    b = fit_fodn(sig, n_iter=2)
    assert np.allclose(a.coupling, b.coupling)
    assert np.allclose(a.alpha, b.alpha)


def test_fodn_rejects_single_channel():
    with pytest.raises(ValueError):
        FODN().fit(np.random.default_rng(0).standard_normal((1, 500)))


def test_fodn_rejects_more_channels_than_samples():
    with pytest.raises(ValueError):
        FODN().fit(np.random.default_rng(0).standard_normal((50, 10)))


def test_result_before_fit_raises():
    with pytest.raises(RuntimeError):
        FODN().result()


def test_haar_transform_shapes():
    x = np.random.default_rng(0).standard_normal(256)
    wt = HaarWaveletTransform(x)
    wt.normalize()
    approx, detail = wt.transform()
    assert approx.shape == detail.shape
    assert approx.shape[0] == 128


def test_haar_rejects_2d():
    with pytest.raises(ValueError):
        HaarWaveletTransform(np.ones((4, 4)))


def _serial_lasso(model, b_vec, lambda_):
    """The ADMM-LASSO step as the validated source wrote it: one residual vector
    at a time. Kept here verbatim as the oracle for the batched solver."""
    a = model._b
    b_vec = np.reshape(b_vec, (np.size(b_vec), 1))
    max_iter, abstol, reltol = 100, 1e-4, 1e-2
    m, n = np.shape(a)
    atb = np.matmul(a.T, b_vec)
    rho = 1 / lambda_
    alpha = 1.0
    z = np.zeros((n, 1))
    u = np.zeros((n, 1))
    l_inv, u_inv = model._pre.l_inv, model._pre.u_inv
    for _ in range(max_iter):
        q = atb + rho * (z - u)
        x = np.matmul(u_inv, np.matmul(l_inv, q))
        z_old = np.array(z)
        x_hat = alpha * x + (1 - alpha) * z_old
        z = FODN._shrinkage(x_hat + u, lambda_ / rho)
        u += x_hat - z
        r_norm = LA.norm(x - z)
        s_norm = LA.norm(-rho * (z - z_old))
        eps_pri = np.sqrt(n) * abstol + reltol * np.max((LA.norm(x), LA.norm(-z)))
        eps_dual = np.sqrt(n) * abstol + reltol * LA.norm(rho * u)
        if r_norm < eps_pri and s_norm < eps_dual:
            break
    return np.squeeze(z)


def _fitted_model_and_residuals(n_channels=8, n_samples=1200, seed=5):
    sig, _ = synthetic_ieeg(n_channels=n_channels, n_samples=n_samples, seed=seed)
    model = FODN(n_iter=1).fit(sig)
    residual = model._z[:, 1:] - np.matmul(model._a_hist[0], sig[:, :-1])
    # Rescale blocks of columns so the batch mixes problems that converge in a
    # step or two with ones that run to the iteration cap. The batched solver
    # must freeze each column at its own stopping point, not at the slowest one.
    residual = residual.copy()
    residual[:, ::3] *= 1e3
    residual[:, 1::3] *= 1e-3
    return model, residual


def test_batched_lasso_matches_serial_column_by_column():
    model, residual = _fitted_model_and_residuals()
    batched = model._lasso(residual, model.lambda_)
    assert batched.shape == (model.num_inputs_, residual.shape[1])
    serial = np.column_stack(
        [_serial_lasso(model, residual[:, k], model.lambda_) for k in range(residual.shape[1])]
    )
    # Both solvers take the same number of ADMM steps on every column, so the
    # only residue is rounding, which grows with the column's magnitude over
    # the 100-step cap. A mismatched step count would differ at the 1e-2
    # relative stopping tolerance, eight orders of magnitude above this bound.
    scale = np.maximum(1.0, np.abs(serial).max(axis=0))
    assert np.all(np.abs(batched - serial) <= 1e-12 * scale)
    assert np.any(np.abs(serial) > 0)


def test_lasso_single_vector_matches_its_batch_column():
    model, residual = _fitted_model_and_residuals(n_channels=6, n_samples=600, seed=6)
    batched = model._lasso(residual, model.lambda_)
    for k in (0, 1, 2, residual.shape[1] - 1):
        one = model._lasso(residual[:, k], model.lambda_)
        assert one.shape == (model.num_inputs_,)
        scale = max(1.0, float(np.abs(one).max()))
        assert np.all(np.abs(one - batched[:, k]) <= 1e-12 * scale)


# n_iter=0 isolates the least-squares step. The LASSO refinement is left out
# because lambda_ is a penalty in the units of the signal, so it is not
# scale-free by construction.
@pytest.mark.parametrize("scale", [1e-7, 1e-6, 1e-5, 1e3, 1e6])
def test_least_squares_coupling_does_not_depend_on_signal_units(scale):
    # EDF files load in volts. An absolute ridge shrank the coupling there, by
    # a few percent at 10 microvolts and by about 80% at 1 microvolt.
    sig, _ = synthetic_ieeg(n_channels=6, n_samples=1000, seed=0)
    ref = fit_fodn(sig, n_iter=0)
    res = fit_fodn(sig * scale, n_iter=0)
    assert np.allclose(res.alpha, ref.alpha, rtol=1e-9)
    assert np.allclose(res.coupling, ref.coupling, rtol=0, atol=1e-9)


def test_least_squares_coupling_follows_per_channel_units():
    # Rescaling channel i by d_i must map A to D A D^-1. A ridge sized from the
    # recording as a whole would swamp the quiet channels and break this.
    sig, _ = synthetic_ieeg(n_channels=5, n_samples=1000, seed=1)
    d = np.array([1e-6, 1.0, 1e3, 1e-3, 1e5])
    ref = fit_fodn(sig, n_iter=0).coupling
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no ill-conditioning warning either
        res = fit_fodn(sig * d[:, None], n_iter=0).coupling
    assert np.allclose(res / d[:, None] * d, ref, rtol=0, atol=1e-8)


def test_volt_and_microvolt_recordings_agree_after_refinement():
    sig, _ = synthetic_ieeg(n_channels=6, n_samples=2000, seed=0)
    ref = fit_fodn(sig)
    res = fit_fodn(sig * 1e-6)
    # What remains is the LASSO penalty, which is a few percent.
    assert np.abs(res.coupling - ref.coupling).max() < 0.05 * np.abs(ref.coupling).max()


def test_flat_channel_still_fits():
    sig, _ = synthetic_ieeg(n_channels=4, n_samples=800, seed=2)
    sig[1] = 0.0
    res = fit_fodn(sig, n_iter=2)
    assert np.all(np.isfinite(res.coupling))
    assert np.allclose(res.coupling[:, 1], 0.0)
    assert np.all(fit_fodn(np.zeros((3, 500)), n_iter=2).coupling == 0.0)


def test_fractional_kernel_matches_gamma_formula():
    from scipy.special import gamma

    j = np.arange(51)
    for order in (-0.4, 0.2, 0.7, 1.3):
        expected = gamma(-order + j) / gamma(-order) / gamma(j + 1)
        assert np.allclose(FODN._difference_kernel(order, 50), expected, rtol=1e-12)


def test_fractional_kernel_at_integer_orders():
    # Order 0 is the identity and order 1 the first difference. The gamma
    # function has poles there, so the closed formula gives nan.
    assert np.array_equal(FODN._difference_kernel(0.0, 4), [1, 0, 0, 0, 0])
    assert np.array_equal(FODN._difference_kernel(1.0, 4), [1, -1, 0, 0, 0])


def test_long_fractional_kernel():
    # gamma(j + 1) overflows at j = 171, which used to abort the fit.
    sig, _ = synthetic_ieeg(n_channels=4, n_samples=800, seed=3)
    a = fit_fodn(sig, num_fract=170, n_iter=2)
    b = fit_fodn(sig, num_fract=400, n_iter=2)
    assert np.all(np.isfinite(b.coupling))
    assert np.allclose(a.coupling, b.coupling, atol=0.02)


def test_refitting_does_not_remember_the_previous_recording():
    big, _ = synthetic_ieeg(n_channels=8, n_samples=800, seed=4)
    small, _ = synthetic_ieeg(n_channels=3, n_samples=800, seed=5)
    model = FODN(n_iter=2).fit(big)
    assert model.num_inputs_ == 4
    model.fit(small)
    assert model.num_inputs is None
    assert model.num_inputs_ == 1
    assert np.array_equal(model.coupling_, FODN(n_iter=2).fit(small).coupling_)


def test_rejects_more_inputs_than_channels():
    with pytest.raises(ValueError, match="num_inputs"):
        FODN(num_inputs=5).fit(np.random.default_rng(0).standard_normal((3, 500)))
