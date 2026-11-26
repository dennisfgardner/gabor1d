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


def gabor_filter_bank(num_filters: int = 32, sigma: float = 16.0, k: float = 4.0) -> GaborFilterBank:
    """Build a Gabor filter bank whose center frequencies tile [-0.5, 0.5).

    Center frequencies are f0_i = -0.5 + i / N for i = 0 .. N-1, so the bank
    covers the whole complex baseband spectrum. N = 1 gives a single Gabor
    filter at f0 = -0.5.

    Every filter has the same sigma (constant-sigma bank): the same time width
    and the same bandwidth, so resolution is uniform across baseband, much like
    a short-time Fourier transform with a Gaussian window.

    Args:
        num_filters: N, the number of filters.
        sigma: Gaussian envelope width in samples, shared by every filter.
        k: half-length in units of sigma.
    """
    center_freqs = -0.5 + np.arange(num_filters) / num_filters
    sigmas = np.full(num_filters, float(sigma))
    return GaborFilterBank(center_freqs, sigmas, k)
