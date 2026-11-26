"""Build 1D complex Gabor filters and Gabor filter banks in normalized units.

A **Gabor filter** is a complex sinusoid of center frequency f0 under a
Gaussian envelope of width sigma:

    g[n] = exp(-n^2 / (2 sigma^2)) * exp(j 2 pi f0 n),   n in [-ceil(k sigma), ceil(k sigma)]

Everything here is in **normalized units**: f0 in cycles/sample (in
[-0.5, 0.5)) and sigma in samples. The filter math does not depend on the
sample rate; plots convert to Hz and microseconds using the I/Q capture's
sample rate.

Reading the formula:

- The Gaussian envelope localizes the filter in time. Its width sigma sets how
  many samples the filter "looks at" at once.
- The complex exponential shifts the filter's passband to f0. Because it is
  complex (not a cosine), the passband sits only at +f0, so the filter can tell
  positive from negative frequencies in complex baseband (I/Q) data.
- The frequency response is itself a Gaussian centered at f0 with standard
  deviation 1 / (2 pi sigma) cycles/sample. Wider in time means narrower in
  frequency: that is the time-frequency uncertainty trade-off.
- k sets the filter length: ceil(k sigma) taps each side of the center, so
  2 ceil(k sigma) + 1 taps in all (129 taps at sigma = 16, k = 4). At k = 4 the
  envelope has fallen to exp(-8), about 0.03 %, so truncation is negligible.

The peak tap is 1 (no gain normalization), so a Gabor response's magnitude
depends on sigma. Comparisons across filters with different sigma (constant-Q
banks) should keep that in mind.
"""

import math

import numpy as np


def gabor_filter(f0: float, sigma: float, k: float = 4.0) -> np.ndarray:
    """Return the taps of one Gabor filter, centered on the middle tap.

    Args:
        f0: center frequency in cycles/sample (normalized frequency).
        sigma: Gaussian envelope width in samples.
        k: half-length in units of sigma; the filter has 2 ceil(k sigma) + 1 taps.

    Returns:
        Complex128 array of taps; tap index ceil(k sigma) is n = 0.
    """
    half_length = math.ceil(k * sigma)
    n = np.arange(-half_length, half_length + 1)
    envelope = np.exp(-(n**2) / (2.0 * sigma**2))
    return envelope * np.exp(2j * np.pi * f0 * n)


class GaborFilterBank:
    """An ordered set of Gabor filters, carrying their parameters with their taps.

    Attributes:
        center_freqs: center frequency f0 of each filter, cycles/sample, ascending.
        sigmas: envelope width of each filter, samples.
        taps: list of complex tap arrays, one per filter. Filters may have
            different lengths (constant-Q banks), so this is a list, not a 2D array.
        half_lengths: ceil(k sigma) per filter; also the number of samples at
            each end of a Gabor response affected by zero padding (the edge region).
        k: half-length in units of sigma used to build every filter.
    """

    def __init__(self, center_freqs, sigmas, k):
        self.center_freqs = np.asarray(center_freqs, dtype=float)
        self.sigmas = np.asarray(sigmas, dtype=float)
        self.k = k
        self.taps = [gabor_filter(f0, s, k) for f0, s in zip(self.center_freqs, self.sigmas)]
        self.half_lengths = np.array([len(t) // 2 for t in self.taps])

    def __len__(self):
        return len(self.taps)

    def nearest_index(self, f0: float) -> int:
        """Index of the filter whose center frequency is nearest f0 (cycles/sample)."""
        return int(np.argmin(np.abs(self.center_freqs - f0)))


def gabor_filter_bank(
    num_filters: int = 32,
    sigma: float = 16.0,
    k: float = 4.0,
    mode: str = "constant-sigma",
    q: float = 4.0,
    min_abs_f0: float = 0.01,
) -> GaborFilterBank:
    """Build a Gabor filter bank whose center frequencies tile [-0.5, 0.5).

    Center frequencies are f0_i = (i - floor(N/2)) / N for i = 0 .. N-1:
    evenly spaced 1/N apart across [-0.5, 0.5), so the bank covers the whole
    complex baseband spectrum, with one filter always at exactly 0 Hz, where
    the I/Q capture's signal sits. For even N (e.g. the default 32) that is
    -0.5, -0.5 + 1/N, ..., 0.5 - 1/N. For odd N the bank is symmetric around
    0 Hz. N = 1 gives a single Gabor filter at f0 = 0.

    Two ways to choose each filter's width sigma:

    - **constant-sigma** (default): every filter has the same sigma, so the
      same time width and the same bandwidth (1 / (2 pi sigma) cycles/sample).
      Resolution is uniform across baseband, like a short-time Fourier
      transform with a Gaussian window. A good fit for I/Q captures, where
      frequency offsets from 0 Hz are just shifts and nothing makes high
      frequencies special: channelizers, spectrum monitoring, STFT-style
      analysis.
    - **constant-Q**: sigma is tied to the center frequency so that every
      filter spans Q cycles of its own f0 within one sigma: sigma = Q / |f0|.
      Filters far from 0 Hz are short (sharp in time, broad in frequency);
      filters near 0 Hz are long (sharp in frequency, smeared in time). This is
      the wavelet-style trade-off used for audio, music (notes are spaced
      logarithmically), seismic and vision signals, where relative bandwidth
      matters. Because sigma -> infinity as f0 -> 0, |f0| is floored at
      `min_abs_f0`, so the f0 = 0 filter gets sigma = Q / min_abs_f0
      (400 samples at the defaults, 3201 taps). Filters in one constant-Q bank
      have different lengths.

    Args:
        num_filters: N, the number of filters.
        sigma: envelope width in samples (constant-sigma mode).
        k: half-length in units of sigma.
        mode: "constant-sigma" or "constant-q".
        q: cycles per sigma (constant-Q mode).
        min_abs_f0: floor on |f0| in cycles/sample when computing sigma (constant-Q mode).
    """
    center_freqs = (np.arange(num_filters) - num_filters // 2) / num_filters
    if mode == "constant-sigma":
        sigmas = np.full(num_filters, float(sigma))
    elif mode == "constant-q":
        sigmas = q / np.maximum(np.abs(center_freqs), min_abs_f0)
    else:
        raise ValueError(f"mode must be 'constant-sigma' or 'constant-q', got {mode!r}")
    return GaborFilterBank(center_freqs, sigmas, k)
