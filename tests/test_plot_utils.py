"""Headless smoke test: every plot function runs and returns a figure.

The Agg backend renders off-screen, so no windows open. There is no image
comparison: these tests only catch plot code that crashes, which is the
regression you would otherwise find by clicking through windows.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import plot_utils  # noqa: E402
from gen_1d_gabor import gabor_filter_bank  # noqa: E402
from main import apply_gabor_bank  # noqa: E402

SAMPLE_RATE = 1e6


@pytest.fixture
def small_capture():
    rng = np.random.default_rng(1)
    return (rng.standard_normal(512) + 1j * rng.standard_normal(512)) / np.sqrt(2)


@pytest.fixture
def small_bank():
    return gabor_filter_bank(num_filters=8, sigma=4, k=4)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_gabor_scalogram_returns_a_figure(small_capture, small_bank):
    responses = apply_gabor_bank(small_capture, small_bank)
    fig = plot_utils.plot_gabor_scalogram(responses, small_bank, SAMPLE_RATE)
    assert isinstance(fig, Figure)


def test_filter_responses_returns_a_figure(small_bank):
    fig = plot_utils.plot_filter_responses(small_bank, [0, 4, 7], SAMPLE_RATE)
    assert isinstance(fig, Figure)


def test_filter_responses_handles_a_single_filter():
    bank = gabor_filter_bank(num_filters=1, sigma=4, k=4)
    assert isinstance(plot_utils.plot_filter_responses(bank, [0], SAMPLE_RATE), Figure)


def test_bank_overlay_returns_a_figure(small_bank):
    assert isinstance(plot_utils.plot_bank_overlay(small_bank, SAMPLE_RATE), Figure)


def test_bank_overlay_handles_constant_q():
    bank = gabor_filter_bank(num_filters=8, k=4, mode="constant-q", q=4, min_abs_f0=0.05)
    assert isinstance(plot_utils.plot_bank_overlay(bank, SAMPLE_RATE), Figure)


def test_iq_time_series_returns_a_figure(small_capture):
    fig = plot_utils.plot_iq_time_series(small_capture, SAMPLE_RATE, label="qpsk, noisy capture")
    assert isinstance(fig, Figure)


def raised_cosine_qpsk(samples_per_symbol, delay, num_symbols=400, beta=0.35, seed=0):
    """QPSK with raised-cosine pulses, symbol k centered at delay + k * samples_per_symbol.

    A raised-cosine pulse is a Nyquist pulse: zero at every other symbol
    instant, so sampling exactly at the symbol instants returns the clean
    constellation points (no inter-symbol interference). Off those instants,
    neighbouring symbols leak in and the points smear.
    """
    rng = np.random.default_rng(seed)
    symbols = (rng.choice([-1, 1], num_symbols) + 1j * rng.choice([-1, 1], num_symbols)) / np.sqrt(2)
    n = np.arange(int(num_symbols * samples_per_symbol))
    x = np.zeros(n.size, dtype=complex)
    for k, s in enumerate(symbols):
        t = (n - delay - k * samples_per_symbol) / samples_per_symbol
        denom = 1 - (2 * beta * t) ** 2
        safe = np.where(np.abs(denom) < 1e-8, 1.0, denom)
        pulse = np.where(np.abs(denom) < 1e-8, np.pi / 4 * np.sinc(1 / (2 * beta)), np.sinc(t) * np.cos(np.pi * beta * t) / safe)
        x += s * pulse
    return x


@pytest.mark.parametrize("samples_per_symbol, delay", [(8, 3.0), (10, 0.0), (7.5, 2.0), (10, 6.5)])
def test_timing_offset_search_finds_the_true_symbol_instants(samples_per_symbol, delay):
    # Timing recovery: a receiver does not know where in each symbol period
    # the symbol instants fall. Trying every offset within one symbol and
    # keeping the one where the sampled points cluster tightest recovers them.
    # Samples per symbol may be fractional (7.5): offsets are then resolved
    # between samples by interpolation.
    iq = raised_cosine_qpsk(samples_per_symbol, delay)
    offset = plot_utils.find_symbol_timing_offset(iq, samples_per_symbol)
    error = (offset - delay + samples_per_symbol / 2) % samples_per_symbol - samples_per_symbol / 2
    assert abs(error) <= 0.3


def test_constellation_returns_a_figure(small_capture):
    fig = plot_utils.plot_constellation(small_capture, SAMPLE_RATE, samples_per_symbol=10.0, label="qpsk, clean signal")
    assert isinstance(fig, Figure)


def test_constellation_without_symbol_instants_returns_a_figure(small_capture):
    # FSK, OFDM, AM and LFM pulse have no discrete constellation points.
    fig = plot_utils.plot_constellation(small_capture, SAMPLE_RATE, samples_per_symbol=None)
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("tone_freq", [0.11, -0.27, 0.0])
def test_gabor_spectrum_of_a_tone_peaks_at_the_nearest_filter(tone_freq):
    # The Gabor spectrum is each Gabor response's power averaged over time,
    # one value per filter: a smoothed spectrum sampled at the bank's center
    # frequencies. A tone *between* two centers (0.11 lies between 0.09375 and
    # 0.125) still lands highest in the filter whose passband is centered
    # nearest to it, because each passband is a Gaussian peaked at its f0.
    bank = gabor_filter_bank(num_filters=32, sigma=16, k=4)
    tone = np.exp(2j * np.pi * tone_freq * np.arange(4096))
    spectrum = plot_utils.gabor_spectrum(apply_gabor_bank(tone, bank))
    assert spectrum.shape == (32,)
    assert np.argmax(spectrum) == bank.nearest_index(tone_freq)


def test_gabor_spectrum_plot_returns_a_figure(small_capture, small_bank):
    responses = apply_gabor_bank(small_capture, small_bank)
    fig = plot_utils.plot_gabor_spectrum(small_capture, responses, small_bank, SAMPLE_RATE, label="x")
    assert isinstance(fig, Figure)


def test_magnitude_traces_returns_a_figure(small_capture, small_bank):
    responses = apply_gabor_bank(small_capture, small_bank)
    fig = plot_utils.plot_magnitude_traces(responses, small_bank, [4, 5, 7], SAMPLE_RATE, label="x")
    assert isinstance(fig, Figure)


@pytest.mark.parametrize("samples_per_symbol", [10.0, None])
def test_f0_zero_constellation_returns_a_figure(small_capture, small_bank, samples_per_symbol):
    responses = apply_gabor_bank(small_capture, small_bank)
    fig = plot_utils.plot_f0_zero_constellation(responses, small_bank, SAMPLE_RATE, samples_per_symbol, label="x")
    assert isinstance(fig, Figure)
