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


def _frequency_response(taps: np.ndarray, nfft: int = 4096):
    """Magnitude frequency response of a filter on [-0.5, 0.5) cycles/sample."""
    response = np.abs(np.fft.fftshift(np.fft.fft(taps, nfft)))
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft))
    return freqs, response


def plot_filter_responses(bank: GaborFilterBank, indices, sample_rate: float):
    """Each chosen Gabor filter in time (left) and frequency (right).

    Left panel, time: the real part (solid) and imaginary part (dashed) of the
    filter taps, with the Gaussian envelope +-exp(-n^2 / 2 sigma^2) overlaid.
    The real and imaginary parts are a cosine and a sine at f0, a quarter cycle
    apart, both shaped by the envelope. The envelope is |g[n]|: the filter's
    magnitude never oscillates, only its phase does. The dotted lines mark
    n = +-sigma, where the envelope has fallen to exp(-1/2) ~ 0.61.
    A filter near f0 = 0 barely oscillates; one near +-0.5 flips sign every
    sample.

    Right panel, frequency: the magnitude frequency response |G(f)|, a
    Gaussian bump centered at f0 with standard deviation 1 / (2 pi sigma)
    cycles/sample (the shaded band). There is no mirror bump at -f0: a complex
    Gabor filter passes only one side of 0 Hz. The peak value equals the sum of
    the envelope, ~ sigma * sqrt(2 pi).
    """
    indices = list(indices)
    fig, axes = plt.subplots(len(indices), 2, figsize=(11, 2.8 * len(indices)), layout="constrained", squeeze=False)
    for row, i in enumerate(indices):
        taps, f0, sigma = bank.taps[i], bank.center_freqs[i], bank.sigmas[i]
        half = bank.half_lengths[i]
        n = np.arange(-half, half + 1)
        envelope = np.abs(taps)

        ax_t = axes[row, 0]
        ax_t.plot(n, taps.real, label="real (I)", lw=1)
        ax_t.plot(n, taps.imag, "--", label="imag (Q)", lw=1)
        ax_t.plot(n, envelope, "k", lw=0.8, label="envelope")
        ax_t.plot(n, -envelope, "k", lw=0.8)
        for x in (-sigma, sigma):
            ax_t.axvline(x, color="0.4", ls=":", lw=0.8)
        ax_t.set_xlabel("tap n (samples)")
        ax_t.set_ylabel("amplitude")
        ax_t.set_title(f"filter {i}: f0 = {f0:+.4f} cycles/sample ({f0 * sample_rate / 1e3:+.1f} kHz), σ = {sigma:g}")
        ax_t.legend(loc="upper right", fontsize=7)
        _add_time_us_axis(ax_t, sample_rate)

        ax_f = axes[row, 1]
        freqs, response = _frequency_response(taps)
        ax_f.plot(freqs, response)
        width = 1 / (2 * np.pi * sigma)
        ax_f.axvspan(f0 - width, f0 + width, color="C1", alpha=0.2, lw=0, label="f0 ± 1/(2πσ)")
        ax_f.axvline(f0, color="C1", lw=0.8)
        ax_f.set_xlim(-0.5, 0.5)
        ax_f.set_xlabel("frequency (cycles/sample)")
        ax_f.set_ylabel("|G(f)|")
        ax_f.set_title("magnitude frequency response")
        ax_f.legend(loc="upper right", fontsize=7)
        _add_freq_khz_axis(ax_f, sample_rate)
    fig.suptitle("Gabor filters: time and frequency response")
    return fig


def plot_bank_overlay(bank: GaborFilterBank, sample_rate: float):
    """Every Gabor filter's magnitude frequency response on one axis.

    Each curve is one filter's Gaussian passband. Together they show how the
    Gabor filter bank tiles the baseband spectrum [-0.5, 0.5) cycles/sample:

    - Spacing between peaks is the center-frequency step 1/N.
    - Width of each bump is set by sigma (standard deviation 1/(2 pi sigma)).
      Bumps much narrower than the spacing leave gaps: frequencies there
      excite no filter strongly. Bumps much wider than the spacing overlap
      heavily: neighbouring Gabor responses become nearly identical.
    - Where neighbours cross is the frequency each pair "shares"; the dashed
      black curve (sum of all responses) shows how evenly the bank covers baseband.
    - In a constant-Q bank, bumps narrow toward 0 Hz and widen toward +-0.5.

    Each curve is normalized to its own peak, so the shape, not the gain, is
    compared (the raw peak gain is ~ sigma sqrt(2 pi), which differs between
    filters in a constant-Q bank).
    """
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    total = None
    for i, taps in enumerate(bank.taps):
        freqs, response = _frequency_response(taps)
        response = response / response.max()
        total = response if total is None else total + response
        ax.plot(freqs, response, lw=1, color=plt.cm.viridis(i / max(len(bank) - 1, 1)))
    ax.plot(freqs, total, "k--", lw=1, label="sum of all filters")
    ax.set_xlim(-0.5, 0.5)
    ax.set_xlabel("frequency (cycles/sample)")
    ax.set_ylabel("|G(f)| / peak")
    ax.set_ylim(0, max(1.3, total.max() * 1.15))
    ax.legend(loc="upper right")
    _add_freq_khz_axis(ax, sample_rate)
    ax.set_title(f"Gabor filter bank: {len(bank)} frequency responses")
    return fig


def plot_iq_time_series(iq: np.ndarray, sample_rate: float, label: str | None = None):
    """The raw I/Q capture against time: I, Q and magnitude.

    Top panel: the in-phase (I, real part) and quadrature (Q, imaginary part)
    waveforms. Together they are one complex number per sample; neither alone
    is "the signal". Bottom panel: the magnitude |x| = sqrt(I^2 + Q^2), the
    instantaneous amplitude (envelope).

    What to look for:

    - PSK/QAM with SRRC pulses: I and Q wander smoothly between symbol values,
      and |x| dips whenever the waveform passes near the origin. QPSK and BPSK
      do not have constant |x| once pulse-shaped.
    - FSK, GMSK and LFM pulses: constant |x| (pure phase/frequency modulation);
      the information is in how fast I and Q rotate.
    - OOK and LFM pulse: |x| switches on and off.
    - OFDM: noise-like I and Q with a large peak-to-average |x|.
    - AM-DSB: |x| follows the message around a carrier level.

    The whole capture is shown; zoom in to see individual symbols.
    """
    n = np.arange(iq.size)
    fig, (ax_iq, ax_mag) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, layout="constrained")
    ax_iq.plot(n, iq.real, lw=0.7, label="I (real)")
    ax_iq.plot(n, iq.imag, lw=0.7, label="Q (imag)")
    ax_iq.set_ylabel("amplitude")
    ax_iq.legend(loc="upper right")
    _add_time_us_axis(ax_iq, sample_rate)
    ax_iq.set_title(_title("I/Q capture: time series", label))
    ax_mag.plot(n, np.abs(iq), lw=0.7, color="k")
    ax_mag.set_ylabel("|x| (magnitude)")
    ax_mag.set_xlabel("time (samples)")
    ax_mag.set_xlim(0, iq.size - 1)
    return fig
