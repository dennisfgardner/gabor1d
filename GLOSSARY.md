# Gabor1D

A learning project for applying 1D Gabor filters to raw complex baseband (I/Q) radio signals and visualizing what they reveal.

## Signals

**I/Q capture**:
A finite sequence of complex baseband samples (in-phase + j·quadrature) of one signal, described in physical units (sample rate in Hz, duration in samples).
_Avoid_: IQ data, recording, waveform, burst

**Modulation type**:
The scheme by which information is mapped onto the carrier (e.g. QPSK, 64-QAM, GFSK); selects which signal an I/Q capture contains.
_Avoid_: signal class, mod, waveform type

**Samples per symbol**:
The number of I/Q samples spanning one transmitted symbol: sample rate divided by symbol rate.
_Avoid_: oversampling factor, sps (in prose)

**Clean signal**:
An I/Q capture with no channel effects, no transmitter hardware impairments, and either no noise or a total-power SNR above 20 dB.
_Avoid_: ideal signal, pristine signal

**Noisy capture**:
An I/Q capture whose total-power SNR is 20 dB or below, or has channel effects and/or hardware impairments; still valid, but not a clean signal.
_Avoid_: degraded signal

**SNR**:
Total signal power divided by total noise power over the whole I/Q capture, in dB (not TorchSig's peak-spectral-bin definition).
_Avoid_: TorchSig SNR (when meaning this)

**LFM pulse**:
A pulsed linear-FM radar waveform: up-chirp pulses of fixed width repeating at a fixed pulse repetition interval, with silence between them.
_Avoid_: lfm-radar (TorchSig's continuous back-to-back chirp, a different thing), chirp (too generic)

**Normalized frequency**:
Frequency expressed in cycles per sample (physical frequency ÷ sample rate), ranging over [−0.5, 0.5).
_Avoid_: digital frequency, relative frequency

## Gabor filtering

**Gabor filter**:
A complex sinusoid of center frequency f₀ under a Gaussian envelope of width σ, defined in normalized units; a band-pass filter localized in both time and frequency.
_Avoid_: Gabor kernel, Gabor wavelet, Gabor atom

**Gabor filter bank**:
An ordered set of one or more Gabor filters at different center frequencies (and possibly widths) applied to the same I/Q capture.
_Avoid_: filter set, kernel bank

**Gabor response**:
The complex output of convolving an I/Q capture with one Gabor filter.
_Avoid_: filtered signal, feature map, activation

**Gabor scalogram**:
The magnitude of every Gabor response in a bank, arranged as a time × center-frequency image.
_Avoid_: spectrogram (reserved for the FFT-based equivalent), heatmap

**Gabor spectrum**:
The time-averaged power of each Gabor response in a bank, plotted against center frequency; a smoothed, sampled power spectrum.
_Avoid_: filter-bank PSD

**Phase equivariance**:
The property that rotating an I/Q capture's phase by φ rotates each Gabor response by exactly φ (so response magnitudes are unchanged).
_Avoid_: phase invariance (that is the property of the magnitude, not the response)
