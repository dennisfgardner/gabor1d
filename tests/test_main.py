"""Lessons about applying a Gabor filter bank to an I/Q capture.

`apply_gabor_bank(iq, bank)` convolves the complex I/Q capture with every
complex Gabor filter (centered, same-length convolution) and returns one
complex Gabor response per filter, shape (N, num_samples). These tests use
synthetic numpy signals only, so they teach the filtering itself, with no
radio data source involved.
"""

import numpy as np
import pytest

from gen_1d_gabor import gabor_filter_bank
from main import apply_gabor_bank, default_chosen_filters


def complex_tone(f0, num_samples=4096):
    """A pure complex tone exp(j 2 pi f0 n): all its energy sits at one frequency."""
    n = np.arange(num_samples)
    return np.exp(2j * np.pi * f0 * n)


@pytest.mark.parametrize("filter_index", [0, 5, 16, 20, 31])
def test_tone_at_a_bank_center_lights_up_the_matching_filter(filter_index):
    # The bank acts as a frequency detector. A tone at filter i's center
    # frequency passes through filter i at full gain, and through its
    # neighbours only partly (their Gaussian passbands are centered elsewhere).
    # So the filter with the largest mean |Gabor response| names the tone's
    # frequency. Index 0 is f0 = -0.5, which also tests the band edge.
    bank = gabor_filter_bank(num_filters=32, sigma=16, k=4)
    tone = complex_tone(bank.center_freqs[filter_index])

    responses = apply_gabor_bank(tone, bank)
    mean_magnitude = np.abs(responses).mean(axis=1)

    assert np.argmax(mean_magnitude) == filter_index


def test_responses_are_same_length_as_the_input():
    # "Same-length" convolution keeps one output sample per input sample, so a
    # Gabor response lines up sample-for-sample with the I/Q capture and can be
    # drawn on the same time axis.
    bank = gabor_filter_bank(num_filters=8, sigma=16, k=4)
    iq = complex_tone(0.1, num_samples=1000)
    responses = apply_gabor_bank(iq, bank)
    assert responses.shape == (8, 1000)
    assert np.iscomplexobj(responses)


def test_responses_are_time_aligned_with_the_input():
    # "Centered" (non-causal) convolution means filter tap n = 0 lines up with
    # the current sample, so the filter adds no delay. An impulse at the
    # middle of the capture produces a response whose magnitude peaks at that
    # same index. A causal filter of 129 taps would instead delay it by 64.
    num_samples = 1001
    impulse = np.zeros(num_samples, dtype=complex)
    impulse[500] = 1.0
    bank = gabor_filter_bank(num_filters=4, sigma=16, k=4)

    responses = apply_gabor_bank(impulse, bank)

    for response in responses:
        assert np.argmax(np.abs(response)) == 500


def test_phase_equivariance():
    # Rotating an I/Q capture by phase phi (multiplying every sample by
    # exp(j phi)) rotates every Gabor response by exactly phi. Convolution is
    # linear, and a constant complex factor passes straight through it.
    # Consequence: response *magnitudes* (the Gabor scalogram) do not depend
    # on the carrier phase at all, while the responses still carry the phase.
    rng = np.random.default_rng(0)
    iq = rng.standard_normal(2048) + 1j * rng.standard_normal(2048)
    phi = 0.7
    bank = gabor_filter_bank(num_filters=16, sigma=8, k=4)

    responses = apply_gabor_bank(iq, bank)
    rotated_responses = apply_gabor_bank(iq * np.exp(1j * phi), bank)

    assert np.allclose(rotated_responses, responses * np.exp(1j * phi))
    assert np.allclose(np.abs(rotated_responses), np.abs(responses))


def test_constant_q_responses_are_same_length_as_the_input():
    # Constant-Q filters have different lengths (the f0 = 0 filter, 3201 taps,
    # is even longer than this capture), yet every Gabor response still lines
    # up sample-for-sample with the I/Q capture.
    bank = gabor_filter_bank(num_filters=16, k=4, mode="constant-q", q=4, min_abs_f0=0.01)
    iq = complex_tone(0.25, num_samples=2048)
    responses = apply_gabor_bank(iq, bank)
    assert responses.shape == (16, 2048)
    assert np.argmax(np.abs(responses).mean(axis=1)) == bank.nearest_index(0.25)


def test_default_chosen_filters_span_center_band_edge_and_out_of_band():
    # With 32 filters spaced 1/32 = 0.03125 cycles/sample apart and a 100 kHz
    # signal at 1 MHz (B = 0.1 cycles/sample, occupying about [-0.05, 0.05]):
    #   nearest 0          -> f0 = 0        -> index 16
    #   nearest +B/2=0.05  -> f0 = 0.0625   -> index 18  (0.03125 is farther)
    #   nearest 1.5B=0.15  -> f0 = 0.15625  -> index 21  (well out of band)
    bank = gabor_filter_bank(num_filters=32, sigma=16, k=4)
    assert default_chosen_filters(bank, bandwidth=100e3, sample_rate=1e6) == [16, 18, 21]


def test_default_chosen_filters_drop_duplicates_in_a_small_bank():
    # With only 2 filters (f0 = -0.5 and 0) the targets collapse: 0 and 0.05
    # both pick the f0 = 0 filter; it is listed once.
    bank = gabor_filter_bank(num_filters=2, sigma=16, k=4)
    assert default_chosen_filters(bank, bandwidth=100e3, sample_rate=1e6) == [1]
