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
