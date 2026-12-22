# Changelog

All notable changes to FDNkit are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- `classify` no longer fails in its default permutation test when one subject
  holds every trial of a class, as happens when a label is a property of the
  subject or a cohort is small. Holding that subject out leaves a training fold
  with a single class. `classify` already predicted that class for such a fold,
  but the permutation test refits the same folds through scikit-learn and
  stopped with a solver error, so the call failed unless `permutation=False`
  was passed. The permutation test now applies the same rule, which makes its
  unpermuted score match the reported accuracy. Where every training fold has
  both classes the p-value is unchanged.

### Tests
- `load_edf` is now tested, against an EDF file written byte by byte in the
  test so no EDF writer is needed. It was the one public loader with no test,
  and the 1.2.1 FODN fix and the z-scoring advice in the docs both rest on its
  returning volts whatever unit the file stores. The test pins that conversion,
  along with the channel names, sampling rate and time vector. MNE-Python is
  added to the `dev` extra so the test runs in CI rather than being skipped.

## [1.2.1] - 2026-12-14

If you ran `FODN`, `fit_fodn` or `fdnkit extract` on recordings in volts without
z-scoring, rerun those analyses: the coupling matrix and everything derived from
it were underestimated in all earlier versions.

### Fixed
- `FODN` no longer underestimates coupling on recordings stored in volts. The
  least-squares step adds a small ridge to stay invertible, and its size was a
  fixed `1e-8`, which rivals the signal itself once amplitudes are in volts.
  `load_edf` returns volts and `fdnkit extract` z-scores only with `--zscore`,
  so this could happen without any warning. On synthetic recordings cut into
  1000-sample windows the leading eigenvalue was off by about 0.1% at
  100 microvolts, 9% at 10 microvolts and 91% at 1 microvolt, and by more in
  shorter windows. The ridge is now `1e-8` of each channel's mean power. Results
  for z-scored signals and for signals in microvolts agree with 1.2.0 to within
  1e-9. `lambda_` is still a penalty in the units of the signal, which is now
  documented, so z-scoring first remains the recommended workflow.
- `FODN` accepts `num_fract` above 170, which overflowed the gamma function and
  stopped the fit with an error about infs or NaNs. The fractional-difference
  weights now come from their recurrence, which is also finite at integer orders.
- Fitting the same `FODN` object again no longer reuses the number of unknown
  inputs worked out for the previous recording, which changed the result on
  a recording with fewer channels or failed outright. The resolved value is in the
  new `num_inputs_` attribute and `num_inputs` keeps what the user passed.
  Asking for more inputs than channels raises a `ValueError` that says so.

## [1.2.0] - 2026-12-13

Most of this release makes FDNkit report bad input instead of returning a
plausible wrong number. Code that passed such input without noticing may now see
a `ValueError` or a `RuntimeWarning`, and `flag_bad_channels` may return more
channels. Non-integer scales are rounded instead of truncated, which changes
results for grids built with `np.geomspace` or `np.logspace`. With `order` 3 or
higher, `scales` must now be given explicitly. Valid input on the default scales
with `order` 1 or 2 gives the same results as 1.1.0, to floating-point rounding
for FODN.

### Added
- Regression tests pinning the scale invariance of `h(q)`. Multiplying a signal
  by a positive constant cannot change its scaling exponents, and `rel_floor`
  is what makes that hold: the floor tracks the median positive fluctuation at
  each scale instead of sitting at a fixed value. The tests cover a clean
  fractional Gaussian noise signal, white noise against its known `h(q=2)`, and
  a signal carrying a constant run where an absolute floor drifts by about 4.0
  across twelve orders of magnitude of input scaling while the relative floor
  drifts by about 1.6e-4.
- `CODE_OF_CONDUCT.md`, adapted from the Contributor Covenant 2.1.
- A `py.typed` marker (PEP 561), so mypy and pyright now read FDNkit's inline
  annotations instead of treating the whole API as `Any`. A test checks that the
  marker ships with the package.

### Fixed
- `dfa` and `mfdfa` now raise a `ValueError` when a scale is smaller than
  `order + 2`. A polynomial of order `m` fits a window of `m + 1` samples
  exactly, so the fluctuation at that scale was rounding error (about `1e-14`)
  and it dominated the log-log fit. With `order=3` and the default scales, a
  fractional Gaussian noise signal with `H = 0.7` returned `H = 3.6`, with no
  error and no warning from FDNkit. Scales of zero or below, which previously
  surfaced as a `ZeroDivisionError` or a failed SVD, are rejected by the same
  check. The default scales are unchanged and remain valid for `order` 1 and 2;
  `order >= 3` now needs explicit `scales`.
- Non-integer `scales` are now rounded to the nearest window instead of
  truncated. Log-spaced grids carry rounding error:
  `np.geomspace(4, 256, 7)` returns `7.999999999999999` for 8, so `dfa` and
  `mfdfa` analysed windows of 7, 31, 63 and 127 samples instead of 8, 32, 64
  and 128, reported those in `result.scales`, and shifted `H` by about 0.003
  on fractional Gaussian noise. Because the error sits in the last bit of a
  floating-point result, which grid a user got could depend on the platform's
  maths library. Non-finite scales are rejected with a `ValueError`; an
  infinite scale previously escaped as an `OverflowError`.
- `dfa` and `mfdfa` now warn when a scale is larger than the signal. Such a
  scale has no window to measure, and both functions skipped it silently and
  fitted the exponent on whatever remained, while `result.scales` still listed
  the full grid. A one-second window at 160 Hz loses the two largest default
  scales this way and reported `H` from eleven scales instead of thirteen; a
  9-sample signal returned an exponent from three single-segment scales with
  no sign that anything was wrong. The skipped scales are now named in a
  `RuntimeWarning`, their fluctuations stay `nan`, and the fit on the remaining
  scales is unchanged, so existing results are not affected. When fewer than
  two scales fit, which left `hurst` as `nan`, both functions now raise a
  `ValueError` instead. The length check is shared by the two functions, which
  previously duplicated it.
- `dfa` and `mfdfa` now reject a signal containing `nan` or `inf`, and a
  multi-channel array, with a `ValueError` that says what to do instead.
  A single `nan` anywhere in the input made every output `nan` with no
  message from FDNkit, because the cumulative profile carries it into every
  window; dropped samples and rejected artifacts are routinely stored as
  `nan`, so this was an ordinary input, not a corner case. The error counts
  the non-finite samples and gives the position of the first. An array of
  shape `(n_channels, n_samples)` was flattened into one long series, so an
  8-channel recording returned a single exponent that belonged to no
  channel; it is now rejected with a pointer to per-channel analysis and to
  `fdnkit.features`. Singleton axes such as `(1, n)` and `(n, 1)` are still
  accepted. `dfa_features` and `mfdfa_features` keep summarising the
  channels that are finite, as they always did, and now name the channels
  they skip in a `RuntimeWarning` instead of dropping them silently.
- Type hints that would have been wrong once visible downstream.
  `segment` and `sliding_windows` declared `step: int = None` and
  `min_size: int = None`, so a user passing the documented default `step=None`
  would get a false error from their type checker. They are now `int | None`,
  and both functions declare their return types. `mfdfa_features` reused one
  variable name for a list and an array; the array now has its own name.
- `classify` now accepts binary labels in any encoding and reports the same
  result for all of them. It cast `y` to `int` and computed the majority
  baseline as `max(mean(y), 1 - mean(y))`, which only holds for `0/1`. On a
  70% positive dataset, labels of `-1/+1` gave a baseline of 0.6 instead of
  0.7, a plausible number that made the classifier look further above chance
  than it was; `1/2` gave an impossible 1.7. String labels such as
  `"rest"/"seizure"`, the natural column type for `classify_dataframe`, failed
  with an `int()` conversion error. Labels are now encoded to `0/1` internally,
  with the label that sorts last as the positive class for ROC-AUC. A label
  column with three or more classes, which previously ran and returned an AUC
  of `nan` with a wrong baseline, now raises a `ValueError`.
- `flag_bad_channels` now flags any channel containing `nan` or `inf`, and such
  a channel no longer affects the verdict on the others. A single `nan` sample
  made the across-channel median amplitude `nan`, and since every comparison
  with `nan` is false, the amplitude check then passed every channel: in a
  6-channel recording with one dropped sample, neither the channel holding it
  nor an unrelated channel at 100 times the normal amplitude was flagged. The
  quality check was switched off, without a message, by the kind of defect it
  exists to catch. `fdnkit extract --drop-bad` kept the channel as well and
  then stopped with a linear-algebra error from the FODN fit. Results for
  recordings without non-finite samples are unchanged.
- `classify` no longer floods the terminal with warnings on scikit-learn 1.10.
  That release renamed the `C` parameter of `LogisticRegression` to
  `alpha = 1 / C` and warns on every fit that still sets `C`, which here means
  once per fold and permutation, and it will remove `C` in 1.14. The strength is
  now passed under the name the installed version uses.
  `make_classifier(C=...)` is unchanged.

### Changed
- `FODN.fit` solves the ADMM-LASSO unknown-input step for every timepoint in
  one batch instead of one timepoint at a time. The per-timepoint problems share
  a single matrix and are independent, so the batched solver follows the
  validated serial iteration exactly: each column takes the same number of ADMM
  steps it would take alone and is frozen the moment its own stopping rule
  fires. On synthetic signals the unknown inputs agree with the serial code to
  about 1e-14 and the coupling matrices to about 1e-16, and a test pins that
  agreement column by column against the serial code kept as the oracle. An
  8-channel, 5000-sample fit with ten refinement iterations drops from about
  19 s to about 0.1 s, and step 3 of the tutorial, a 48-trial feature table,
  from about six minutes to under 40 s, the remainder being the MFDFA pass.
  The slow fit was the first thing a new user met, and it made FODN look far
  more expensive than it is.
- CI now runs on Linux, Windows and macOS rather than Linux alone, and adds
  Python 3.13. Windows matters here specifically: NumPy's default integer is
  32-bit there, which is the kind of platform difference that silently changes
  numerical results rather than raising.
- The Python 3.9 CI job runs on Ubuntu 24.04. `ubuntu-latest` moved to 26.04,
  for which no Python 3.9 build is published, so the job failed before it
  installed anything and the oldest supported version went untested.
- CI now type-checks the package with mypy, and `mypy` joins the `dev` extras.
  With the marker in place the annotations are part of the public contract, so
  they need a check that keeps them accurate.

## [1.1.0] - 2026-09-05

### Added
- `fdnkit.preprocessing.find_flat_runs` and `flat_fraction`: locate constant
  runs (amplifier saturation, clipping, dropped or interpolated samples) and
  report the fraction of samples they cover.
- `flag_bad_channels` gains `max_flat_fraction` (default `0.05`) and
  `flat_run_length`, so partially-flat channels are flagged, not only wholly
  flat ones.
- `mfdfa(..., check_flat=True)` warns when negative `q` is requested and the
  signal contains constant runs long enough to fill an analysis segment. Such
  runs give a segment near-zero detrended variance, which dominates negative-`q`
  moments and can inflate the multifractal width by orders of magnitude.

## [1.0.0] - 2026-09-05

Initial public release.

### Added
- `fdnkit.dfa`: monofractal DFA Hurst exponent.
- `fdnkit.mfdfa`: MFDFA generalized Hurst `h(q)`, multifractal width `Δh`, and
  the `f(α)` singularity spectrum.
- `fdnkit.fodn`: fractional-order dynamical network model (per-channel `α`,
  sparse directed coupling matrix, eigenvector hub scores, sparseness).
- `fdnkit.features`: tidy per-trial feature tables with a five-feature "core"
  set matching the reference study.
- `fdnkit.classify`: subject-wise cross-validation by default (leave-one-subject-out),
  group-aware permutation test, bootstrap confidence intervals; trial-wise LOO is
  opt-in and labeled optimistic.
- `fdnkit.io`: EDF (MNE) and HDF5 (h5py) readers, Excel label loading, feature CSV IO.
- `fdnkit.preprocessing`: z-scoring, bad-channel flagging, windowing.
- `fdnkit.viz`: fluctuation, `h(q)`, spectrum, coupling-heatmap, and hub plots.
- `fdnkit.synthetic`: fractional Gaussian noise / motion (Davies–Harte),
  binomial cascades, and coupled multi-channel iEEG-like signals.
- `fdnkit` command-line interface: `extract`, `classify`, `demo`.
- Test suite (79 tests, ~91% coverage) validating the numerical core against
  signals with known scaling properties; GitHub Actions CI on Python 3.9–3.12.
- JOSS paper draft (`paper/`), documentation (`docs/`), and runnable examples:
  a synthetic quickstart (`examples/quickstart.py`) and a real-data walkthrough
  on public PhysioNet EEG (`examples/real_data_eegbci.py`).
