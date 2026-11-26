"""Lessons about a single Gabor filter and a Gabor filter bank.

A Gabor filter is g[n] = exp(-n^2 / 2 sigma^2) * exp(j 2 pi f0 n):
a complex sinusoid at center frequency f0 (cycles/sample) under a Gaussian
envelope of width sigma (samples). Each test below checks one property you
can rely on when reading the plots.
"""

import numpy as np
import pytest

from gen_1d_gabor import gabor_filter, gabor_filter_bank


@pytest.mark.parametrize("f0", [0.0, 0.1, 0.25, -0.1, -0.3])
def test_frequency_response_peaks_at_f0(f0):
    # A Gabor filter is a band-pass filter. Its frequency response is a
    # Gaussian bump centered at f0. Because the filter is *complex*, the bump
    # sits only at +f0, not at both +f0 and -f0 as it would for a real filter.
    # That is what lets a Gabor filter bank tell positive from negative
    # frequencies in I/Q data. Negative f0 values are included on purpose.
    taps = gabor_filter(f0=f0, sigma=16, k=4)

    # Zero-pad to a long FFT so the response is finely sampled in frequency,
    # then shift so frequencies run from -0.5 to +0.5 cycles/sample.
    nfft = 8192
    response = np.abs(np.fft.fftshift(np.fft.fft(taps, nfft)))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft))

    peak_freq = freqs[np.argmax(response)]
    assert peak_freq == pytest.approx(f0, abs=1 / nfft)


def test_envelope_falls_to_e_minus_half_at_plus_minus_sigma():
    # sigma is the standard deviation of the Gaussian envelope, measured in
    # samples. By definition of a Gaussian exp(-n^2 / 2 sigma^2), the envelope
    # is exp(-1/2) ~= 0.607 of its peak exactly one sigma from the center.
    # The magnitude |g[n]| *is* the envelope: the complex exponential has
    # magnitude 1 everywhere, so it does not change |g|.
    sigma = 16
    taps = gabor_filter(f0=0.2, sigma=sigma, k=4)
    center = len(taps) // 2
    magnitude = np.abs(taps)

    assert magnitude[center] == pytest.approx(1.0)
    assert magnitude[center + sigma] == pytest.approx(np.exp(-0.5))
    assert magnitude[center - sigma] == pytest.approx(np.exp(-0.5))


def test_filter_length_is_plus_minus_k_sigma():
    # k = 4 and sigma = 16 give ceil(4 * 16) = 64 taps either side plus the
    # center tap: 129 taps, the spec's default.
    assert len(gabor_filter(f0=0.0, sigma=16, k=4)) == 129


def test_bank_of_one_is_a_single_gabor_filter():
    # N = 1 is not a special case: it is a Gabor filter bank holding one
    # Gabor filter. Every bank has a filter at 0 Hz, so that single filter
    # sits at f0 = 0, the middle of baseband, where the I/Q capture's signal
    # is. Studying one filter uses the same code path.
    bank = gabor_filter_bank(num_filters=1, sigma=16, k=4)
    assert len(bank) == 1
    assert len(bank.taps) == 1
    assert bank.center_freqs.tolist() == [0.0]


def test_odd_banks_are_symmetric_around_zero():
    # Centers are (i - floor(N/2)) / N: one filter at 0 Hz and the rest
    # stepping out by 1/N on either side. For N = 3: -1/3, 0, +1/3.
    bank = gabor_filter_bank(num_filters=3, sigma=16, k=4)
    assert np.allclose(bank.center_freqs, [-1 / 3, 0.0, 1 / 3])


def test_bank_centers_are_evenly_spaced_across_baseband():
    # The default bank tiles the whole complex baseband spectrum [-0.5, 0.5)
    # cycles/sample with N evenly spaced center frequencies, (i - floor(N/2)) / N,
    # one of them at exactly 0 Hz. For even N this runs from -0.5 upward.
    # For N = 32 the spacing is 1/32 = 0.03125 cycles/sample, i.e.
    # 31.25 kHz at a 1 MHz sample rate. Note +0.5 itself is *not* included:
    # in sampled data +0.5 and -0.5 cycles/sample are the same frequency.
    bank = gabor_filter_bank(num_filters=32, sigma=16, k=4)
    assert len(bank) == 32
    assert bank.center_freqs[0] == pytest.approx(-0.5)
    assert bank.center_freqs[-1] == pytest.approx(0.5 - 1 / 32)
    assert np.allclose(np.diff(bank.center_freqs), 1 / 32)
    assert bank.center_freqs[16] == 0.0
    # A constant-sigma bank uses the same width (and therefore length) for all.
    assert np.all(bank.sigmas == 16)
    assert all(len(t) == 129 for t in bank.taps)
    assert np.all(bank.half_lengths == 64)


def test_constant_q_bank_ties_sigma_to_center_frequency():
    # In a constant-Q bank every Gabor filter spans the same number of cycles
    # of its own center frequency within one sigma: sigma * |f0| = Q.
    # High-frequency filters are therefore short (good time resolution) and
    # low-frequency ones long (good frequency resolution), like a wavelet.
    # At f0 = 0 that would need infinite sigma, so |f0| is floored at 0.01
    # cycles/sample: there sigma = Q / 0.01 = 400 samples for Q = 4.
    bank = gabor_filter_bank(num_filters=32, k=4, mode="constant-q", q=4, min_abs_f0=0.01)
    effective_f0 = np.maximum(np.abs(bank.center_freqs), 0.01)
    assert np.allclose(bank.sigmas * effective_f0, 4)
    assert bank.sigmas[bank.nearest_index(0.0)] == pytest.approx(400)
    assert bank.sigmas[0] == pytest.approx(8)  # f0 = -0.5: 4 / 0.5
    # Lengths differ from filter to filter: +-ceil(k sigma) taps each.
    assert len(bank.taps[0]) == 2 * 32 + 1


def test_unknown_bank_mode_raises():
    with pytest.raises(ValueError, match="constant-sigma"):
        gabor_filter_bank(num_filters=4, mode="wavelet")
