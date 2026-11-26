"""Explanatory plots for I/Q captures, Gabor filters and Gabor responses.

Every plot function takes data plus the sample rate (so axes can show both
physical and normalized units) and returns a matplotlib Figure. The caller
(`main.py`) decides whether to show and/or save it. Each docstring explains
what the plot shows and how to read it.

Unit conventions:

- Frequency axes show normalized frequency (cycles/sample) and kHz.
  kHz = cycles/sample x sample rate / 1000.
- Time axes show samples and microseconds. us = samples / sample rate x 1e6.
"""

import matplotlib.pyplot as plt
import numpy as np

from gen_1d_gabor import GaborFilterBank

EDGE_COLOR = "0.5"
EDGE_ALPHA = 0.35


def _title(text: str, label: str | None) -> str:
    """Append the I/Q capture's clean/noisy label to a plot title."""
    return f"{text} [{label}]" if label else text


def _add_time_us_axis(ax, sample_rate: float, location: str = "top"):
    """Add a secondary time axis in microseconds to an axis whose x is in samples."""
    scale = 1e6 / sample_rate
    sec = ax.secondary_xaxis(location, functions=(lambda s: s * scale, lambda us: us / scale))
    sec.set_xlabel("time (µs)")
    return sec


def _add_freq_khz_axis(ax, sample_rate: float, axis: str = "x"):
    """Add a secondary frequency axis in kHz to an axis in cycles/sample."""
    scale = sample_rate / 1e3
    funcs = (lambda f: f * scale, lambda khz: khz / scale)
    if axis == "x":
        sec = ax.secondary_xaxis("top", functions=funcs)
        sec.set_xlabel("frequency (kHz)")
    else:
        sec = ax.secondary_yaxis("right", functions=funcs)
        sec.set_ylabel("center frequency (kHz)")
    return sec


def _shade_edges(ax, num_samples: int, half_length: int):
    """Shade the first and last half_length samples (zero-padding edge regions)."""
    ax.axvspan(-0.5, half_length - 0.5, color=EDGE_COLOR, alpha=EDGE_ALPHA, lw=0)
    ax.axvspan(num_samples - half_length - 0.5, num_samples - 0.5, color=EDGE_COLOR, alpha=EDGE_ALPHA, lw=0)


def plot_gabor_scalogram(
    responses: np.ndarray,
    bank: GaborFilterBank,
    sample_rate: float,
    label: str | None = None,
):
    """Gabor scalogram: |Gabor response| as a time x center-frequency image.

    Each row is one Gabor filter (its center frequency on the y axis), each
    column one sample of the I/Q capture (time on the x axis). Brightness is
    the magnitude of that filter's Gabor response at that time: how much of the
    capture's energy is near that frequency at that moment.

    How to read it:

    - A pure tone is a bright horizontal line at its frequency.
    - PSK/QAM: a horizontal band as wide as the signal's bandwidth around 0 Hz.
    - FSK: energy hopping between two rows. OOK: the band switching on and off.
    - LFM pulse: diagonal stripes (frequency rising linearly in time).
    - Rows are only as sharp in frequency as a filter's bandwidth
      (~1/(2 pi sigma) cycles/sample) and only as sharp in time as sigma:
      that is the time-frequency trade-off.
    - Grey-shaded columns at each end are edge regions: within ceil(k sigma)
      samples of the ends, the filter overlaps the zero padding outside the
      capture, so magnitudes there drop off artificially.

    Because the phase is discarded, the image does not change if the capture's
    phase is rotated (phase equivariance of the responses).
    """
    num_filters, num_samples = responses.shape
    magnitude = np.abs(responses)
    freqs = bank.center_freqs
    # Row edges halfway between centers so each filter gets its own band.
    step = np.diff(freqs).mean() if num_filters > 1 else 1.0
    f_edges = np.concatenate([freqs - step / 2, [freqs[-1] + step / 2]])
    t_edges = np.arange(num_samples + 1) - 0.5

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    mesh = ax.pcolormesh(t_edges, f_edges, magnitude, shading="flat", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label="|Gabor response|", pad=0.08)

    # Shade each filter's edge region (lengths may differ in constant-Q banks).
    for i, half in enumerate(bank.half_lengths):
        lo, hi = f_edges[i], f_edges[i + 1]
        for x0, x1 in ((-0.5, half - 0.5), (num_samples - half - 0.5, num_samples - 0.5)):
            ax.fill_between([x0, x1], lo, hi, color="white", alpha=EDGE_ALPHA, lw=0)

    ax.set_xlabel("time (samples)")
    ax.set_ylabel("center frequency (cycles/sample)")
    ax.set_xlim(t_edges[0], t_edges[-1])
    _add_time_us_axis(ax, sample_rate)
    _add_freq_khz_axis(ax, sample_rate, axis="y")
    ax.set_title(_title("Gabor scalogram (shaded: edge regions)", label))
    return fig
