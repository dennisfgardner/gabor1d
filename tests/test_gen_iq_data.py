"""Lessons about the I/Q capture generator.

`generate_iq_capture(...)` is the single public entry point. It returns a
complex I/Q capture (numpy array) plus a metadata dict describing it in our
own terms. These tests check that the data you learn from is what it claims
to be.
"""

import numpy as np
import pytest

from gen_iq_data import generate_iq_capture

DEFAULTS = dict(
    modulation_type="qpsk",
    sample_rate=1e6,
    bandwidth=100e3,
    num_samples=4096,
    seed=1234,
)


def capture(**overrides):
    return generate_iq_capture(**{**DEFAULTS, **overrides})


@pytest.fixture(scope="module")
def qpsk():
    return capture()


def test_capture_is_complex_and_has_the_requested_length(qpsk):
    # An I/Q capture is one complex number per sample: I is the real part,
    # Q the imaginary part. 4096 samples at 1 MHz is 4.096 ms of signal.
    iq, _ = qpsk
    assert iq.shape == (4096,)
    assert np.iscomplexobj(iq)


def test_capture_has_unit_average_power(qpsk):
    # Average power is mean(|x|^2) = mean(I^2 + Q^2). Normalizing every capture
    # to 1 makes Gabor response amplitudes and scalogram colors comparable
    # across modulation types, whatever scale TorchSig produced.
    iq, _ = qpsk
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)


def test_raw_power_before_normalization_is_recorded(qpsk):
    # TorchSig's generators scale their output differently. We keep the power
    # *before* normalization so that difference stays visible.
    _, meta = qpsk
    assert meta["raw_power"] > 0
    assert meta["raw_power"] != pytest.approx(1.0)


def test_metadata_describes_the_capture_in_our_own_terms(qpsk):
    # These are the values we asked for, not TorchSig's estimates of them.
    _, meta = qpsk
    assert meta["modulation_type"] == "qpsk"
    assert meta["sample_rate"] == 1e6
    assert meta["bandwidth"] == 100e3
    assert meta["num_samples"] == 4096
    assert meta["seed"] == 1234


def test_same_seed_gives_a_bit_identical_capture(qpsk):
    # Reproducibility: comparing two filter settings is only fair if they see
    # exactly the same I/Q capture. Same seed -> same random symbols.
    iq, _ = qpsk
    iq_again, _ = capture()
    assert np.array_equal(iq, iq_again)


def test_different_seed_gives_a_different_capture(qpsk):
    iq, _ = qpsk
    iq_other, _ = capture(seed=99)
    assert not np.allclose(iq, iq_other)
