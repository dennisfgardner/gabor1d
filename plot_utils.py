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
from scipy.cluster.vq import kmeans2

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


def _filter_name(bank: GaborFilterBank, i: int, sample_rate: float) -> str:
    """E.g. 'filter 18: f0 = +0.0625 cycles/sample (+62.5 kHz)'."""
    f0 = bank.center_freqs[i]
    return f"filter {i}: f0 = {f0:+.4f} cycles/sample ({f0 * sample_rate / 1e3:+.1f} kHz)"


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
        ax_t.set_title(f"{_filter_name(bank, i, sample_rate)}, σ = {sigma:g}")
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


def _sample_at(iq: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Values of iq at (possibly fractional) sample times, by linear interpolation."""
    n = np.arange(iq.size)
    return np.interp(times, n, iq.real) + 1j * np.interp(times, n, iq.imag)


def _symbol_times(num_samples: int, samples_per_symbol: float, offset: float) -> np.ndarray:
    return np.arange(offset, num_samples - 1, samples_per_symbol)


def _cluster_spread(points: np.ndarray, num_clusters: int) -> float:
    """How loosely `points` fall into `num_clusters` clusters, relative to their power.

    k-means groups the points into the expected number of constellation points
    (seeded, best of a few starts); the spread is the mean squared distance
    to the nearest cluster center divided by the mean power, so an offset
    that merely pulls every point toward the origin does not look "tighter".
    """
    data = np.column_stack([points.real, points.imag])
    best = np.inf
    for seed in range(3):
        centers, labels = kmeans2(data, num_clusters, minit="++", seed=seed)
        best = min(best, np.mean(np.sum((data - centers[labels]) ** 2, axis=1)))
    return float(best / np.mean(np.abs(points) ** 2))


def find_symbol_timing_offset(
    iq: np.ndarray, samples_per_symbol: float, constellation_size: int, step: float = 0.1
) -> float:
    """The timing offset in [0, samples_per_symbol) where symbol samples cluster tightest.

    This is a simple form of what a receiver's timing recovery does. Symbol
    instants fall every `samples_per_symbol` samples (possibly fractional), but
    pulse-shaping filters and resampling delay the signal by an unknown amount,
    so the first instant is not at sample 0.

    We try offsets on a grid of `step` samples across one symbol period,
    sample the capture at offset + k * samples_per_symbol (interpolating
    between samples), and keep the offset whose points fall most tightly into
    `constellation_size` clusters (2 for BPSK and OOK, 4 for QPSK, 16 or 64
    for QAM). Telling the search how many clusters to expect matters: at some
    wrong offsets a pulse-shaped signal also lands on a grid of tight points,
    just many more of them, each a blend of neighbouring symbols. The outer
    5 % of the capture is ignored, where pulse-shaping start-up and wind-down
    distort symbols.
    """
    margin = 0.05 * iq.size
    offsets = np.arange(0.0, samples_per_symbol, step)
    spreads = []
    for offset in offsets:
        times = _symbol_times(iq.size, samples_per_symbol, offset)
        times = times[(times >= margin) & (times <= iq.size - 1 - margin)]
        spreads.append(_cluster_spread(_sample_at(iq, times), constellation_size))
    return float(offsets[int(np.argmin(spreads))])


def plot_constellation(
    iq: np.ndarray,
    sample_rate: float,
    samples_per_symbol: float | None = None,
    constellation_size: int | None = None,
    label: str | None = None,
    title: str = "Constellation of the I/Q capture",
):
    """Constellation: every I/Q sample as a point in the complex plane (I right, Q up).

    Every sample is drawn faintly, so you see the paths the waveform traces.
    With SRRC pulse shaping those paths curve between the ideal symbol points;
    with rectangular pulses the points sit still for a symbol and then jump.

    When `samples_per_symbol` and `constellation_size` are given
    (PSK/QAM/ASK/OOK), the samples at the symbol instants are highlighted.
    Their timing offset is found automatically as the one that clusters the
    points most tightly into `constellation_size` points (see
    `find_symbol_timing_offset`): that is what a receiver's timing recovery
    does before deciding which symbol was sent. The highlighted points form the
    textbook constellation: 2 points for BPSK, 4 for QPSK, 16/64 squares for
    QAM, an "off" point at 0 and an "on" point for OOK. They are not perfectly
    tight with SRRC because a single SRRC filter is not a Nyquist pulse (the
    matched receive filter would complete it); noise also spreads them.

    FSK, OFDM, AM and LFM pulse have no discrete constellation points, so only
    the faint samples are drawn: a circle for constant-envelope FSK/GMSK and
    LFM pulse (the point just rotates), a Gaussian-looking cloud for OFDM, and
    a smear along the carrier direction for AM.
    """
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    ax.plot(iq.real, iq.imag, ".", ms=2, alpha=0.15, color="C0", label="every sample")
    if samples_per_symbol and constellation_size:
        offset = find_symbol_timing_offset(iq, samples_per_symbol, constellation_size)
        points = _sample_at(iq, _symbol_times(iq.size, samples_per_symbol, offset))
        ax.plot(points.real, points.imag, ".", ms=6, color="C3", label=f"symbol instants (offset {offset:.1f} samples)")
    ax.axhline(0, color="0.7", lw=0.5)
    ax.axvline(0, color="0.7", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("I (in-phase)")
    ax.set_ylabel("Q (quadrature)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(_title(title, label))
    return fig


def gabor_spectrum(responses: np.ndarray) -> np.ndarray:
    """Time-averaged power of each Gabor response: mean_t |response_i(t)|^2, one value per filter."""
    return np.mean(np.abs(responses) ** 2, axis=1)


def plot_gabor_spectrum(
    iq: np.ndarray,
    responses: np.ndarray,
    bank: GaborFilterBank,
    sample_rate: float,
    label: str | None = None,
):
    """Gabor spectrum (dots) on top of the ordinary FFT power spectrum (grey).

    The grey curve is |FFT(x)|^2 of the whole I/Q capture: the finest
    frequency detail available (resolution 1/num_samples cycles/sample), and
    noisy-looking because every bin is a single random estimate.

    The dots are the Gabor spectrum: for each Gabor filter, the time-averaged
    power of its Gabor response, plotted at its center frequency. Each value is
    the capture's spectrum weighted by that filter's Gaussian passband
    |G(f)|^2 and summed. So a Gabor filter bank is a *smoothed, sampled*
    spectrum analyzer:

    - smoothed, because each dot averages the spectrum over a passband of
      width ~1/(2 pi sigma): larger sigma = narrower passband = less smoothing
      (sharper band edges), smaller sigma = more smoothing (rounded edges);
    - sampled, because there is one dot per filter: N sets how finely the
      smoothed spectrum is sampled.

    To put both on one axis, each Gabor value is divided by its filter's
    energy sum_n |g[n]|^2. By Parseval's theorem the result is exactly the
    FFT power spectrum averaged with weights |G(f)|^2, in the same units
    (power per FFT bin). The dots therefore run through the FFT curve,
    slightly above its visual middle: averaging in linear power favours peaks,
    and the dB scale exaggerates the dips. Both are in dB relative to the peak
    of the Gabor spectrum.
    """
    nfft = iq.size
    fft_power = np.abs(np.fft.fftshift(np.fft.fft(iq))) ** 2 / nfft
    fft_freqs = np.fft.fftshift(np.fft.fftfreq(nfft))
    filter_energy = np.array([np.sum(np.abs(taps) ** 2) for taps in bank.taps])
    spectrum = gabor_spectrum(responses) / filter_energy
    reference = spectrum.max()

    def db(p):
        return 10 * np.log10(np.maximum(p / reference, 1e-12))

    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.plot(fft_freqs, db(fft_power), color="0.65", lw=0.6, label="FFT power spectrum")
    ax.plot(bank.center_freqs, db(spectrum), "o-", color="C3", ms=4, lw=1.2, label="Gabor spectrum")
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-80, max(10, db(fft_power).max() + 3))
    ax.set_xlabel("frequency (cycles/sample)")
    ax.set_ylabel("power (dB rel. peak)")
    ax.legend(loc="upper right")
    _add_freq_khz_axis(ax, sample_rate)
    ax.set_title(_title("Gabor spectrum vs FFT spectrum", label))
    return fig


def plot_magnitude_traces(
    responses: np.ndarray,
    bank: GaborFilterBank,
    indices,
    sample_rate: float,
    label: str | None = None,
):
    """|Gabor response(t)| for a few chosen filters, one panel each.

    These are single rows of the Gabor scalogram drawn as lines, so you can
    read exact values that the scalogram's colours hide. By default the
    filters are the ones nearest 0 Hz (center of the signal), nearest the
    upper band edge (+bandwidth/2) and one well out of band:

    - Near 0 Hz the magnitude is large and fluctuates as symbols go by: the
      Gabor response follows the signal's local energy near that frequency,
      smoothed over ~sigma samples.
    - At the band edge it is smaller and dips more often.
    - Well out of band it is near zero for SRRC pulses, but clearly non-zero
      for rectangular pulses (their sidelobes) or with noise.

    Grey-shaded regions at each end are edge regions: within ceil(k sigma)
    samples of the ends the filter overlaps the zero padding outside the
    capture, so the magnitude rolls off artificially.
    """
    indices = list(indices)
    num_samples = responses.shape[1]
    n = np.arange(num_samples)
    fig, axes = plt.subplots(len(indices), 1, figsize=(11, 2.4 * len(indices)), sharex=True, layout="constrained", squeeze=False)
    for ax, i in zip(axes[:, 0], indices):
        ax.plot(n, np.abs(responses[i]), lw=0.8)
        _shade_edges(ax, num_samples, int(bank.half_lengths[i]))
        ax.set_ylabel("|Gabor response|")
        ax.set_title(_filter_name(bank, i, sample_rate), fontsize=9)
        ax.set_ylim(bottom=0)
    axes[0, 0].set_xlim(0, num_samples - 1)
    _add_time_us_axis(axes[0, 0], sample_rate)
    axes[-1, 0].set_xlabel("time (samples)")
    fig.suptitle(_title("Gabor response magnitude traces (shaded: edge regions)", label))
    return fig


def plot_f0_zero_constellation(
    responses: np.ndarray,
    bank: GaborFilterBank,
    sample_rate: float,
    samples_per_symbol: float | None = None,
    constellation_size: int | None = None,
    label: str | None = None,
):
    """Constellation of the Gabor response of the filter nearest f0 = 0.

    At f0 = 0 a Gabor filter has no oscillation: it is just a Gaussian, i.e.
    a Gaussian low-pass filter. Its Gabor response is a smoothed copy of the
    I/Q capture, so its constellation can be compared directly with the
    capture's own (shown in the same way: every sample faint, symbol instants
    highlighted for PSK/QAM/ASK/OOK). The response is scaled to unit average
    power so only the shape changes.

    What to look for: smoothing over ~sigma samples blends each symbol with its
    neighbours, which is inter-symbol interference (ISI). When sigma is small
    compared with the samples per symbol (10 at the defaults), the symbol
    clusters stay recognisable. As sigma grows past a symbol period, they smear
    into each other and finally collapse into a blob near the origin: the filter
    passes only the slowly varying average of many symbols. Try sigma = 2, 8,
    16 and 64. Edge regions are excluded.
    """
    i = bank.nearest_index(0.0)
    half = int(bank.half_lengths[i])
    response = responses[i]
    if response.size > 2 * half + 1:
        response = response[half : response.size - half]
    response = response / np.sqrt(np.mean(np.abs(response) ** 2))
    f0, sigma = bank.center_freqs[i], bank.sigmas[i]
    return plot_constellation(
        response,
        sample_rate,
        samples_per_symbol,
        constellation_size,
        label,
        title=f"f0 = {f0:+.3f} Gabor response, σ = {sigma:g}",
    )
