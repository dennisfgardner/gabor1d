# Gabor1D

A learning project: apply a **Gabor filter bank** to an **I/Q capture** of a
common radio signal and look at what it reveals about where the signal's
energy lives in time and frequency. Every plot and test explains what it
shows; the terms used here are defined in [GLOSSARY.md](GLOSSARY.md).

## Setup

Requires Python 3.14.

```sh
python -m venv venv
venv/bin/pip install -r requirements.txt
```

(On Windows use `venv\Scripts\pip`. Or activate the venv first with
`source venv/bin/activate` and use plain `pip` / `python`.)

## Run

```sh
venv/bin/python main.py
```

One run:

1. generates one I/Q capture of the chosen **modulation type** (default
   `qpsk`, 1 MHz sample rate, 100 kHz bandwidth, 4096 samples) and prints its
   metadata;
2. builds a Gabor filter bank (default 32 filters spaced 1/32 apart across
   [−0.5, 0.5) cycles/sample, always including one at 0 Hz; σ = 16 samples,
   ±4σ taps);
3. convolves the capture with every Gabor filter (centered, same length) to
   get one **Gabor response** per filter;
4. opens all plots together: I/Q time series, constellation, per-filter time
   and frequency response, filter bank overlay, **Gabor scalogram**, **Gabor
   spectrum** vs FFT spectrum, magnitude traces and the f₀ = 0 constellation.

Run the tests (they double as a study guide; read the comments):

```sh
venv/bin/python -m pytest
```

## Configure

Everything is set in [`config.yaml`](config.yaml), which is commented. Only
`main.py` reads it; the other modules take plain arguments, so you can also use
them from a notebook. Things to try:

- `modulation_type`: any name from the table below.
- `pulse_shape: rectangular`: the band in the scalogram widens (sidelobes).
- `snr_db: 10`: add noise; the plot titles then say *noisy capture*.
- `filter_bank.sigma`: 4 vs 64 shows the time–frequency trade-off (try it
  with `lfm-pulse`); with QPSK it also changes the f₀ = 0 constellation.
- `filter_bank.mode: constant-q`: wavelet-style bank instead of STFT-style.
- `filter_bank.num_filters: 1`: study a single Gabor filter (centered at 0 Hz).
- `plots.*`: turn individual plots off. `save_plots: true` writes PNGs to
  `outputs/<modulation_type>/` (git-ignored).

| Module | What it does |
|---|---|
| `gen_iq_data.py` | `generate_iq_capture(...)`: the I/Q capture plus metadata; the modulation table |
| `gen_1d_gabor.py` | `gabor_filter(...)`, `gabor_filter_bank(...)` in normalized units |
| `main.py` | reads the config, `apply_gabor_bank(iq, bank)`, calls the plots |
| `plot_utils.py` | every plot function; each docstring explains how to read the plot |

## Modulation types

| Name | Family | Where you find it |
|---|---|---|
| `bpsk` | PSK | GPS L1 C/A, deep-space telemetry, 802.11a/g lowest rate, RFID backscatter |
| `qpsk` | PSK | Satellite TV (DVB-S), LTE/5G control channels, CDMA, Iridium |
| `16qam` | QAM | LTE/5G data, Wi-Fi 802.11a/g/n mid rates, microwave backhaul |
| `64qam` | QAM | Wi-Fi 802.11a/g/n top rates, DOCSIS cable modems, LTE, digital cable TV |
| `ook` | ASK/OOK | 433/315 MHz key fobs, garage door openers, weather sensors, Morse code |
| `2fsk` | FSK | POCSAG pagers, ISM-band telemetry and remote sensors, early modems (Bell 103) |
| `2gfsk` | FSK | Bluetooth Classic and Bluetooth Low Energy, DECT cordless phones |
| `2gmsk` | FSK | GSM cellular, AIS ship tracking |
| `ofdm-64` | OFDM | Generic 64-subcarrier OFDM, the Wi-Fi 802.11a/g layout (DVB-T, LTE and 5G also use OFDM) |
| `80211a` | OFDM | Wi-Fi 802.11a/g with authentic framing: preamble, header, 52 of 64 subcarriers used |
| `am-dsb` | AM | AM broadcast radio (530–1700 kHz), aviation VHF voice (118–137 MHz) |
| `lfm-pulse` | LFM pulse (radar) | Pulsed radars: air traffic control, weather, marine and automotive radar |

**Samples per symbol** is reported as a float: PSK/QAM/OOK = sample rate ÷
bandwidth (10 at the defaults); FSK family = sample rate · γ ÷ bandwidth, with
TorchSig's empirical γ; OFDM = 64 · sample rate ÷ bandwidth per OFDM symbol
(640, cyclic prefix excluded); none for AM and the LFM pulse. The
`gen_iq_data.py` docstring explains each.

## Where the data comes from

The I/Q capture comes from [TorchSig](https://github.com/TorchDSP/torchsig)
2.2.0's `TorchSigIterableDataset`, pinned so that each capture is predictable:
center frequency 0 Hz, one signal spanning the whole capture, a fixed
bandwidth, no impairments, and a fixed seed (the same seed gives a
bit-identical capture).

TorchSig has some surprises that would teach the wrong lessons if used as-is,
so we use it this way:

- **We take TorchSig's clean signal.** The dataset always adds a noise floor
  to its output, even at its highest SNR setting. It also keeps the noise-free
  signal separately (its clean component), so we use that. A capture with no
  noise really is clean.
- **We normalize to unit average power**, so Gabor response amplitudes and
  scalogram colors are comparable across modulation types. The raw power
  before normalization is kept in the metadata.
- **We add our own, optional, white Gaussian noise.** With `snr_db: null`
  (the default) there is no noise. With a number, we add complex white
  Gaussian noise at that **total-power SNR**: total signal power ÷ total noise
  power over the whole capture. TorchSig's own "SNR" is measured against the
  peak bin of the power spectrum and reads about 13 dB higher for the same
  noise, so we never use it. A capture is a **clean signal** if there is no
  noise or the SNR is above 20 dB, and a **noisy capture** otherwise (it still
  runs; plot titles say so).
- **Our metadata, not TorchSig's estimates.** TorchSig overwrites the signal's
  bandwidth with its own estimate (about 998 kHz for a 100 kHz signal). The
  metadata reports the values we asked for and derived; TorchSig's values are
  kept only under `torchsig_estimated_*` names.
- **A fixed pulse shape.** TorchSig picks SRRC or rectangular pulse shaping
  at random for PSK/QAM/OOK; we choose it (`pulse_shape`, `alpha_rolloff`).
- **Our own LFM pulse.** TorchSig's `lfm-radar` is continuous back-to-back
  chirps of random length, not a pulsed radar. `lfm-pulse` is our own pulsed
  LFM radar built from TorchSig's `chirp()` building block: up-chirps of a set
  pulse width repeating every pulse repetition interval, with silence between.
