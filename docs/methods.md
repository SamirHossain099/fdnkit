# Methods

## Detrended fluctuation analysis (DFA)

For a signal `x`, DFA computes the integrated profile `Y = cumsum(x - mean(x))`,
partitions it into non-overlapping windows of size `s`, removes a low-order
polynomial trend in each window, and measures the root-mean-square residual
`F(s)`. The Hurst exponent `H` is the slope of `log2 F(s)` against `log2 s`.
Values `H ≈ 0.5` indicate white noise, `H > 0.5` persistent (long-range)
correlations, and `H > 1` non-stationary (motion-like) behavior.

Every window must hold at least `order + 2` samples. A polynomial of order `m`
passes exactly through `m + 1` points, so a shorter window leaves a residual of
rounding error instead of a fluctuation, and the fitted slope is no longer an
estimate of `H`. `dfa` and `mfdfa` raise a `ValueError` for such scales. The
default scales start at 4, which suits `order` 1 and 2; for `order >= 3` pass
`scales` explicitly.

A scale larger than the signal has no window to measure, so it is skipped: its
fluctuation is `nan` and the slope is fitted on the scales that fit. Both
functions issue a `RuntimeWarning` naming the skipped scales, because the
exponent is then estimated from a grid the user did not ask for. The default
grid reaches 256 samples, so a one-second window needs a sampling rate of at
least 256 Hz to use it in full; shorter windows should pass a smaller `scales`.
Fewer than two usable scales leave no slope to fit and raise a `ValueError`.

The signal itself must be one-dimensional and finite. A `nan` or `inf`
anywhere in it enters the cumulative profile and from there every window, so
the result would be `nan` throughout; `dfa` and `mfdfa` raise a `ValueError`
that counts the offending samples and gives the position of the first, since
dropped samples and rejected artifacts are often stored as `nan`. A
multi-channel array of shape `(n_channels, n_samples)` is also rejected rather
than flattened into one long series: analyse channels one at a time, or use
`fdnkit.features.dfa_features` and `mfdfa_features`, which summarise per
channel and skip, with a warning, any channel that is not finite. The FODN model
couples all channels, so it cannot skip one: remove non-finite channels first
with `fdnkit.preprocessing.flag_bad_channels`, which flags them, or interpolate
the gap.

## Multifractal DFA (MFDFA)

MFDFA generalizes the second step to arbitrary moment orders `q`:

$$ F_q(s) = \left(\frac{1}{N_s}\sum_v \mathrm{RMS}_v(s)^{\,q}\right)^{1/q}, \qquad
   F_0(s) = \exp\!\left(\tfrac12 \langle \ln \mathrm{RMS}_v(s)^2\rangle\right). $$

The generalized Hurst exponent `h(q)` is the log–log slope of `F_q(s)` vs `s`.
A signal is **monofractal** when `h(q)` is constant and **multifractal** when it
decreases with `q`; the width `Δh = max h(q) − min h(q)` quantifies this. A
Legendre transform yields the singularity spectrum `f(α)` (`fdnkit.mfdfa.multifractal_spectrum`).

FDNkit uses a forward (non-overlapping) partition and the default grids
`scales = [4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]` and
`q = [-5, -3, -2, -1, 0, 1, 2, 3, 5]`, matching the validated reference
implementation.

## Fractional-order dynamical network (FODN)

FODN models the multi-channel signal as a sparsely-coupled fractional-order
linear system. For each channel it:

1. estimates a **fractional order** `α` from the slope of Haar-wavelet detail
   variance across dyadic scales;
2. forms the **Grünwald–Letnikov fractional difference** `z` using the truncated
   kernel `Γ(-α + j) / [Γ(-α) Γ(j+1)]`;
3. fits a **coupling matrix** `A` from `z_k ≈ A x_{k-1}` by regularized least
   squares, then refines it with an ADMM-LASSO unknown-input step that promotes
   sparsity.

Z-score the channels before fitting. The fractional orders and the least-squares
step do not depend on the units of the signal, but the LASSO weight `lambda_` is
a penalty in those units. On a recording in volts, which is what `load_edf`
returns, the default is large enough to switch the unknown-input step off. In
tests on synthetic signals that moved the coupling matrix by up to about 3 percent.

From `A`, FDNkit reports the **leading eigenvalue** (spectral radius, a
network-gain / stability proxy), the **dominant eigenvector** magnitude
(per-channel hub scores), and **sparseness** (fraction of appreciable edges).

## A note on negative `q`

Negative moment orders probe small-fluctuation regions and are numerically
fragile: a segment with near-zero detrended variance is weighted as
`[F^2]^(-|q|/2)` and can dominate `F_q(s)`, producing a spuriously broad
spectrum. This is a documented failure mode (Ludescher et al. 2011; arXiv:2603.04609),
and the usual remedies are to restrict to positive `q`, narrow `|q|`, or drop the
smallest scales. FDNkit applies a milder scale-relative floor on each segment's
fluctuation (`rel_floor`, default `1e-3`, set to `0` to disable), which keeps
negative `q` usable without perturbing well-behaved signals. If your conclusions
depend on negative `q`, validate them against surrogates as that literature
recommends.

In practice the usual trigger is a **constant run** in the recording: amplifier
saturation, clipping, dropped or interpolated samples, or a disconnected channel.
A flat run makes the integrated profile locally linear, so any segment inside it
has near-zero detrended variance. The effect is severe out of proportion to its
size: a single 32-sample flat run in a 16,384-sample series, 0.2% of the data,
is enough to take the multifractal width from about 0.04 to above 10.

FDNkit therefore screens for this. `fdnkit.preprocessing.find_flat_runs` and
`flat_fraction` locate constant runs and quantify how much of a channel they
cover; `flag_bad_channels` drops channels exceeding `max_flat_fraction`
(default 5%); and `mfdfa` warns whenever negative `q` is requested on a signal
containing runs long enough to fill a segment. Pass `check_flat=False` to
silence that warning.

## Honest evaluation

Because trials from one patient are highly self-similar, evaluating a classifier
with row-wise splits lets patient identity leak from train to test and inflates
accuracy. FDNkit defaults to **leave-one-subject-out** cross-validation (whole
subjects held out), requires an explicit `groups` argument for it, and provides a
**group-aware permutation test** and **bootstrap confidence intervals**.
Trial-wise leave-one-out is available but flagged optimistic.

## Validation

The numerical core is tested against ground truth:

- DFA recovers the Hurst exponent of exact fractional Gaussian noise
  (Davies–Harte synthesis) across `H = 0.3–0.9`; white noise → `0.5`, Brownian
  motion → `1.5`.
- MFDFA reports a wide `h(q)` for a multiplicative binomial cascade and a narrow
  one for a monofractal signal; `h(q=2)` equals the DFA Hurst exponent exactly.
- FODN returns finite orders, coupling, and hubs on synthetic coupled systems.

## References

- Peng et al. (1994), *Phys. Rev. E* 49:1685.
- Kantelhardt et al. (2002), *Physica A* 316:87.
- Davies & Harte (1987), *Biometrika* 74:95.
- Gupta, Pequito & Bogdan (2018), *ACC*.
- Beeram et al. (2026), *Front. Netw. Physiol.* 6:1768476.
