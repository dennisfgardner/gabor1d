# Design Questions: 1D Gabor Filters on I/Q Data

Edit the **Answer** line under each question. Leave "Yes" to accept the recommendation, or write your own answer.

## Background: TorchSig facts (verified)

- TorchSig 2.2.0 installs and runs on Python 3.14, so `python -m venv venv` works.
- Calling a signal generator directly gives a clean, noise-free baseband `complex64` numpy array.
- The dataset path always adds a noise floor (the best it can do is about 100 dB SNR).
- There is no samples-per-symbol setting. Oversampling comes from `sample_rate / bandwidth` instead.
- For constellation modulations (PSK, QAM, ASK), TorchSig picks SRRC or rectangular pulse shaping at random, unless you call the lower-level `constellation_modulator` yourself.
- Signal power varies a lot by type (OFDM ≈ 0.001, FSK ≈ 0.16, PSK/QAM ≈ 1).
- 69 modulation names are available:
  - PSK, APSK, QAM, ASK, OOK
  - FSK, GFSK, MSK, GMSK
  - OFDM, AM, FM, chirps, tone
  - Protocols: ADS-B, BTLE, GSM, LoRa, and others

---

## Gabor filters

### Q1: Complex Gabor filter

Should the **Gabor filter** be complex, `g[n] = exp(−n²/2σ²) · exp(j2πf₀n)`, and be convolved directly with the complex I/Q signal? The alternatives are:

- (b) a real cosine/sine Gabor pair applied to I and Q separately
- (c) both, so you can compare them

With complex I/Q, the complex form is the natural choice. It acts as a band-pass at f₀ that can sit on either side of 0, so it can tell positive frequencies from negative ones.

**Recommended:** Yes, complex Gabor applied to complex I/Q.

**Answer:** I think my answer is yes, but I want operation to be phase equivariant. I think, and correct me if I am wrong, that if a complex Gabor is applied to the complex I/Q data then it is phase equivariant. If so, then yes, let's do complex Gabor applied to complex I/Q. If not, let's talk about it.  

### Q2: Single filter or filter bank

Should the Gabor module produce a **Gabor filter bank**, meaning a set of filters across center frequencies (and maybe several widths σ), rather than one filter? A bank gives you a time–frequency "Gabor scalogram", which is where Gabor filters really teach you something. Applying one filter at a time still works as a special case.

**Recommended:** Yes, a bank: N center frequencies spread across [−0.5, 0.5) cycles/sample, plus a single filter as a special case.

**Answer:** Yes, do a filter bank, but if possible, I want N to be able to be 1, so a single filter is possible.

### Q3: Parameterization

Should filters be defined in normalized units?

- f₀ in cycles/sample
- σ in samples
- filter length = ⌈±kσ⌉ taps (e.g. k = 4)

The alternative is physical units (Hz and seconds, derived from the sample rate). A second choice is whether σ stays fixed (constant bandwidth, STFT-like) or is tied to the center frequency (constant-Q, wavelet-like).

**Recommended:** Yes: normalized units, constant σ by default (STFT-like), with an option for constant-Q. Plots label axes in Hz when a sample rate is known.

**Answer:** I definitely want normalized units for the filters. However, I would like the units of the simulated data to have physical units. Then the physical units are converted to normalized units before the Gabor filter is applied. Regarding constant sigma vs constant-Q, I am not sure. I need more of an explanation for both. Perhaps just provide both options and include a docstring explaining the differences and typical use cases.

---

## Visualizations

### Q4: Filter visualizations

Should the plots show the following?

- For each filter: (a) the time-domain real/imaginary parts with the Gaussian envelope overlaid, and (b) the magnitude frequency response
- For the whole bank: one overlay of all the frequency responses, so you can see how the bank tiles the spectrum

**Recommended:** Yes to all three.

**Answer:** Yes, to all three. Also include an explanation for what information is conveyed in the plot. Perhaps put the info in the docstring of the plotting function.

### Q5: Post-filter visualizations

After filtering, should the plots show the following?

- (a) a **Gabor scalogram**: a heatmap of |response| over time × center frequency
- (b) the I/Q time series and magnitude for a few chosen filters
- (c) constellation diagrams of the filtered output, next to the original constellation

**Recommended:** Yes to (a), (b) and (c).

**Answer:** Yes to (a), (b) and (c). Also include an explanation describing each plot. Perhaps the docstring of the plotting function is a good place to put that information.

### Q6: Plotting library and output

Should plots use matplotlib, be saved as PNGs to `outputs/` (gitignored), and also open interactively unless you pass `--no-show`? The alternative is Plotly or interactive HTML.

**Recommended:** Yes, matplotlib with saved PNGs plus an optional interactive display.

**Answer:** Yes, matplotlib. I want interactive displays as the default with the option to save to PNGs. Yes, save to outputs/ and git ignore pngs.

---

## Project structure

### Q7: Layout

Should the project use this flat layout?

- `iq_data.py`: generation
- `gabor.py`: filters and applying them
- `plots.py`: all visuals
- `main.py`: argparse CLI (`--modulation`, `--num-filters`, `--sigma`, …)
- `requirements.txt`

The alternative is a `src/gabor1d/` package with a `pyproject.toml`. You asked for two modules; I'm suggesting a third (`plots.py`) so the visuals don't clutter the math.

**Recommended:** Yes, flat layout with a separate `plots.py`.

**Answer:** Yes, flat layout with a separate `plots.py`. For the generation of data, call it `gen_iq_data.py`. To make the filters call in `gen_1d_gabor.py`. The application of the Gabor filter to the data should happen in `main.py`. All plotting functions in `plot_utils.py`. Calls to the plotting function happen in `main.py`. Instead of argparse CLI, I want a config file. If needed, the config file can be read by main, gen_iq_data, gen_1d_gabor, and plot_utils.

### Q8: Tests

Should there be a small pytest suite for `gabor.py`? It would check that:

- the frequency response peaks at f₀
- the envelope width matches σ
- a pure tone at f₀ lights up the matching filter in the bank

These checks double as learning tools.

**Recommended:** Yes, a small pytest suite for the Gabor module only.

**Answer:** Yes, a add plenty of comments to explain what the test is testing for and what it can teach me about gabor filters and I/Q data.

---

## I/Q data generation

### Q9: Clean-signal source

Should `iq_data.py` call TorchSig's signal generators directly, which gives no noise at all, rather than going through `TorchSigIterableDataset`? The dataset adds a noise floor that you can only push down to about 100 dB SNR, and it would also put the signal at a random frequency offset and time slice.

**Recommended:** Yes, call the generators directly. Keep a `center_freq` option so the signal can be shifted off baseband later. That shift is a useful Gabor experiment, because you'd see the scalogram band move.

**Answer:** I am not ready to decide just yet. We might need to prototype both using TorchSigIterableDataset and calling the generators directly. Right now, I lean towards using TorchSigIterableDataset because that's what I see in the documentation as how to get started. TorchSigIterableDataset seems like the easier way to generate data. However, I hear your point about the random frequency offset and time slice (100 dB noise is fine, anything above 20dB noise is fine). I imagine that we can pass parameters to TorchSigIterableDataset to minimize the amount of frequency shift and time slices. 

### Q10: Default capture parameters

Should these be the defaults, all adjustable from the CLI?

- `sample_rate = 1 MHz`
- `bandwidth = 100 kHz` (10× oversampling, which TorchSig sets in place of samples-per-symbol)
- `num_samples = 4096`

**Recommended:** Yes.

**Answer:** Yes, but I want the ability to change these values in the future. Perhaps these setting belong in the config file.

### Q11: Deterministic pulse shaping

For constellation modulations (PSK, QAM, ASK), should we choose the pulse shape ourselves rather than let TorchSig pick at random? Options:

- (a) A `--pulse-shape {srrc, rectangular}` option with a fixed rolloff (default SRRC, α = 0.35).
- (b) Accept the random choice and fix it only with a seed.

The pulse shape changes how the constellation looks (SRRC blurs it between symbol instants) and how the spectrum looks. Comparing the two under the Gabor bank teaches a lot.

**Recommended:** (a), defaulting to SRRC with α = 0.35, plus a `--seed` option for reproducible data.

**Answer:** Yes, I want the option of both srcc or rectangular. I will need an explanation as to what these two options do to the generated signal. And yes, I want a seed option for reproducibility. But I don't want that seed option to be a command line option. It's either passed into the function or read from the config.

### Q12: Modulation scope

Should `--modulation` accept any of TorchSig's 69 names, with a `--list-modulations` flag that prints them? The alternative is to limit it to a curated set, for example:

- bpsk, qpsk, 8psk, 16qam, 64qam
- 2fsk, 4fsk, gmsk, ook
- ofdm-64, am-dsb, fm-data, lfm-data, tone

I'd document the curated set as "known-good for learning", since some protocol generators ignore the bandwidth setting.

**Recommended:** Yes: accept all names, and highlight the curated set in `--help` and the README.

**Answer:** I don't want all 69 names. Let's just pick about 12 modulation types. Please pick 12 that cover widely used modulation types. Include a description as to where that modulation type is found. For example, let's include a common WiFi modulation.

### Q13: Power normalization

Should every generated signal be scaled to unit average power, so that Gabor response amplitudes and scalogram color scales are comparable across modulations?

**Recommended:** Yes, always normalize, and keep the raw power in the signal's metadata.

**Answer:** Yes, always normalize and scale to unit average power. Keep raw power in metadata.

---

## Anything else?

Add any extra requirements, constraints or questions here: Please explain somewhere how to calculate the number of samples per symbol. It can be in a docstring somewhere or we can include it in the metadata.

---
---

# Round 2

## Responses to your notes

**Q1: phase equivariance.** You're right. Convolving with any fixed filter is linear: if `y = g * x`, then `g * (x·e^{jφ}) = (g * x)·e^{jφ} = y·e^{jφ}`. So a complex Gabor applied to complex I/Q is **phase equivariant**: rotating the input rotates every response by the same φ, and |y| (the scalogram) is **phase invariant**.

- Convolution is also **time-shift equivariant**.
- A *frequency* shift of the input is only approximately equivariant: energy moves to a different filter in the bank, and only lands exactly on one if the shift equals the bank's frequency spacing.
- What would *break* phase equivariance is processing I and Q with *different* real filters (e.g. a cosine filter on I and a sine filter on Q), because a phase rotation mixes I and Q. That's another reason to use the complex form. Settled: complex Gabor on complex I/Q. A test will check this directly by rotating a capture by φ and asserting each response rotates by φ.

**Q3: constant-σ vs constant-Q (short version; the full version goes in the docstring).**

- **Constant-σ:** every filter has the same time width σ, and therefore the same bandwidth (≈ 1/(2πσ) cycles/sample standard deviation). Time and frequency resolution are the same everywhere in the bank, like an STFT/spectrogram. It's the natural fit for baseband radio, where interesting content can sit anywhere in [−0.5, 0.5) and "low" vs "high" frequency means nothing special.
- **Constant-Q:** σ shrinks as |f₀| grows, so every filter spans the same number of cycles. High-frequency filters get sharp time resolution and wide bandwidth; low-frequency filters get the opposite. This is the wavelet/audio/vision idea. At baseband it's awkward: f₀ = 0 would need σ = ∞, so a floor on |f₀| is required.

Both will be implemented. The default is the subject of Q15 below.

**Q11: SRRC vs rectangular (short version).**

- **Rectangular:** each symbol is held constant for its whole symbol period. Transitions are instant, so the spectrum is a sinc with large sidelobes that spread far beyond the nominal bandwidth. The constellation shows tight dots at the symbol values plus straight lines between them.
- **SRRC (square-root raised cosine):** each symbol is a smooth pulse whose spectrum is confined to (1+α)·symbol_rate. The rolloff α (0–1) trades bandwidth for pulse compactness. Between symbol instants the waveform takes in-between values, so plotting *every* sample gives a cloud of curves around the ideal points.
- Under a Gabor bank, rectangular pulses visibly light up many filters far from 0 Hz; SRRC stays in-band.

**Samples per symbol:** I'm reading TorchSig's source to find exactly how it derives symbol rate from `bandwidth` (and how α enters). Once I know, it will be in the metadata and in the `gen_iq_data.py` docstring.

**Q9: dataset vs generators.** I'm running TorchSigIterableDataset now to check whether its parameters can pin center frequency to 0, make the signal span the full capture, fix the pulse shape, and seed it. That will come with Round 3, so Q9 stays open.

---

## Filters and config

### Q14: Where physical units stop and normalized units start

The I/Q samples themselves have no units. Units only matter for *frequencies* (the sample rate links Hz to cycles/sample) and *times* (samples ↔ seconds).

I read your answer as: the **I/Q capture** and its config are in physical units (Hz, sample rate), the **Gabor filter bank** and its config are in normalized units (cycles/sample, σ in samples), and `main.py` passes the sample rate to the plots so every frequency axis shows **both** cycles/sample and Hz (and time axes show both samples and µs). Is that right?

The alternative: you specify the filter bank in Hz in the config, and `main.py` converts it to normalized units using the capture's sample rate before building the filters. The bank then tracks the signal if you change the sample rate.

**Recommended:** Yes: filter config in normalized units, data config in physical units, dual-unit plot axes.

**Answer:** Yes, the I/Q capture and it's config are in physical units. The Gabor filters are in normalized units. Yes, frequeny passed to plots to show both cycles/samples and Hz.

### Q15: Default bank shape

Should the default config be:

- constant-σ
- N = 32 filters, evenly spaced across [−0.5, 0.5) (spacing 1/32 ≈ 0.031 cycles/sample = 31.25 kHz at 1 MHz)
- σ = 16 samples (frequency std ≈ 0.01 cycles/sample, so neighboring filters overlap slightly)
- filter length = ±4σ (129 taps)

With the default 100 kHz signal (0.1 cycles/sample), about 3–4 filters fall inside the signal's band and the rest show what is *outside* it.

**Recommended:** Yes.

**Answer:** Yes, use those defaults. 

### Q16: Config file format and who reads it

Should the config be a single `config.toml` at the repo root, read with Python's built-in `tomllib` (no extra dependency, supports comments)? The alternative is YAML; PyYAML already comes with TorchSig.

Should only `main.py` read it, passing values into `gen_iq_data`, `gen_1d_gabor` and `plot_utils` functions as plain arguments with sensible defaults? Those modules then never touch the config file, so they stay easy to test and reuse from a notebook. The seed is just another function argument / config key.

**Recommended:** Yes to both: TOML, and only `main.py` reads it.

**Answer:** I want the config to be YAML. Okay, only main.py reads it. Put the seed in the config.

### Q17: Applying the filters in `main.py` and testing it

You want the filtering done in `main.py`. Should that be a small pure function there (e.g. `apply_gabor_bank(iq, bank) -> responses`), with the script logic under `if __name__ == "__main__":`, so tests can `import` it? Then the tests cover:

- `tests/test_gen_1d_gabor.py`: filter shape, peak at f₀, envelope width
- `tests/test_main.py`: a tone at f₀ lights up the matching filter, and phase equivariance

**Recommended:** Yes.

**Answer:** Yes.

### Q18: Convolution alignment and edges

Should we use a centered (non-causal) Gabor filter with "same"-length output, so each response is time-aligned with the input and has the same length? The first and last ~4σ samples of each response are corrupted by zero-padding, so plots would shade those edge regions rather than hide them, since seeing edge effects is educational too.

**Recommended:** Yes: centered, same length, shaded edges.

**Answer:** Yes.

---

## Visuals

### Q19: Which filters get the detailed post-filter plots, and how their constellations are drawn

Plots 5(b) (I/Q time series) and 5(c) (constellations) show "a few chosen filters". Should the config list those filter indices, with a default of three that tell a story?

- the filter nearest 0 Hz (in-band: should resemble a smoothed copy of the signal)
- the filter nearest the band edge (+bandwidth/2: partial response)
- one well outside the band (near-zero response for SRRC, visible for rectangular)

Also, the response of a filter at f₀ ≠ 0 oscillates at about f₀, so its raw constellation smears into rings. Should each chosen filter's constellation be shown twice: raw, and **de-rotated** (multiplied by e^{−j2πf₀n}, which brings it back to baseband)? Both views teach something.

In each constellation, every sample is plotted faintly, with the samples at symbol instants highlighted. That needs samples per symbol, which is coming from the TorchSig investigation.

**Recommended:** Yes to all of the above.

**Answer:** Let's revisit this question. I am not sure how to visualize the data after the Gabor filter. Before applying the filter, it makes sense to plot I/Q time series and constellation plots. I am not sure it makes sense to plot I/Q time series or constellation plots after the Gabor filter. 

### Q20: Display behavior

Should the config have `save_plots = false` (default) and `show_plots = true`, with all figures opening together at the end of `main.py`? Saved PNGs would go to `outputs/<modulation>/`, and `.gitignore` would ignore the whole `outputs/` directory (not just `*.png`).

**Recommended:** Yes.

**Answer:** Yes.

---

## Modulations

### Q21: The 12 supported modulation types

I'm checking that each of these produces a signal close to the configured bandwidth. Proposed set, with where you'd find each:

| # | TorchSig name | Family | Where you find it |
|---|---|---|---|
| 1 | `bpsk` | PSK | GPS L1 C/A, deep-space and satellite telemetry, 802.11 low-rate modes and OFDM pilots |
| 2 | `qpsk` | PSK | DVB-S satellite TV, LTE/5G control channels, most satellite links |
| 3 | `8psk` | PSK | DVB-S2 satellite TV, GSM EDGE |
| 4 | `16qam` | QAM | LTE/5G data, Wi-Fi (802.11a/g/n mid rates), microwave backhaul |
| 5 | `64qam` | QAM | Wi-Fi 802.11a/g/n top rates, digital cable TV (DOCSIS), LTE |
| 6 | `256qam` | QAM | Wi-Fi 5 (802.11ac), 5G NR, DOCSIS 3.x cable |
| 7 | `ook` | ASK | 433/315 MHz garage-door openers, car key fobs, remote doorbells, Morse/CW |
| 8 | `2fsk` | FSK | POCSAG pagers, many low-cost ISM telemetry radios, early dial-up modems |
| 9 | `2gfsk` | FSK | Bluetooth Classic (BR) and Bluetooth Low Energy, DECT cordless phones |
| 10 | `2gmsk` | FSK | GSM 2G cellular, AIS ship tracking |
| 11 | `ofdm-64` | OFDM | 64-subcarrier OFDM, the same FFT size as Wi-Fi 802.11a/g (each subcarrier carries PSK/QAM) |
| 12 | `am-dsb` | Analog | AM broadcast radio, aviation VHF voice |

Swaps to consider:

- `fm-data`: FM broadcast radio, two-way radio
- `lfm-radar`: linear-FM chirp radar, LoRa-like chirps
- `32qam_cross`, `16apsk`: DVB-S2X satellite

Would you rather trade any of the 12 for these? For example, swapping `8psk` → `lfm-radar` would add a chirp, which looks great in a Gabor scalogram: a diagonal line.

TorchSig also has a protocol-accurate `80211a` (real Wi-Fi framing). Earlier testing showed that protocol generators may ignore the bandwidth setting, so I'd keep `ofdm-64` as the "Wi-Fi" entry unless the check shows `80211a` behaves.

Note for the constellation plots: FSK, OFDM and AM have no discrete constellation points. FSK draws a circle, OFDM a Gaussian-looking cloud, AM a line on the real axis. That contrast is worth seeing, so they'd still be plotted.

**Recommended:** Yes to the 12 above, but I'd personally swap `8psk` for `lfm-radar`.

**Answer:** Let's include lfm-radar. Swap 8psk for lfm-radar.

---

## Anything else (Round 2)?


---

## Round 2b: TorchSig findings (verified by running TorchSig 2.2.0 and reading its source)

**TorchSigIterableDataset can be pinned.** The settings below give center frequency exactly 0 Hz, a signal spanning the full 4096 samples, a fixed 100 kHz bandwidth, one signal per capture, no impairments, and bit-identical output for a given seed:

```python
signal_center_freq_min = signal_center_freq_max = 0
signal_duration_in_samples_min = signal_duration_in_samples_max = 4096
bandwidth_min = bandwidth_max = 100_000
num_signals_min = num_signals_max = 1
```

Caveats:

1. **Noise is always added.** However, the returned `Signal` keeps the clean signal separately in `component_signals[0].data`, and `data - component_signals[0].data` is exactly the noise. So the dataset path *can* give a truly clean signal.
2. **TorchSig's "SNR" is not ordinary SNR.** It is measured against the peak bin of the power spectrum, not total power. `snr_db = 30` came out as only about 17 dB total-power SNR.
3. **The stored bandwidth is overwritten.** TorchSig replaces the `bandwidth` metadata with its own estimate (998 kHz at 100 dB SNR!), so it can't be trusted.
4. **The pulse shape can't be fixed through dataset settings.** TorchSig picks SRRC or rectangular 50/50, with α drawn from U(0.1, 0.5). A small subclass of TorchSig's constellation generator fixes it, and it was tested working with both the dataset and the direct path.

**Samples per symbol (how TorchSig defines it):**

| Family | Symbol rate | Samples per symbol |
|---|---|---|
| PSK / QAM / ASK / OOK | = `bandwidth` | `sample_rate / bandwidth` (10 with the defaults) |
| FSK / GFSK / GMSK | `bandwidth / γ`, where γ is an empirical factor from TorchSig's code that depends on the modulation index and order | `sample_rate · γ / bandwidth` |
| OFDM-N | Subcarrier spacing = `bandwidth / N` | One OFDM symbol = `N · sample_rate / bandwidth` samples (640 for ofdm-64), plus a random cyclic prefix |

- Samples per symbol is generally *not* an integer. TorchSig resamples from an internal 4 samples per symbol.
- The SRRC rolloff α does not change the symbol rate. It widens the occupied bandwidth to about `bandwidth · (1+α)`.

**Measured bandwidths (100 kHz requested):**

| Modulations | Measured (99% power) | Matches 100 kHz? |
|---|---|---|
| PSK/QAM with SRRC | ≈ 125 kHz | Roughly |
| PSK/QAM with rectangular | ≈ 330 kHz (sinc sidelobes) | No: wider, as expected |
| 2fsk, 2gfsk, 2gmsk | 85–119 kHz | Yes |
| ofdm-64 | 100–107 kHz | Yes, best match |
| am-dsb | 95–103 kHz | Yes, but the spectrum is dominated by the carrier |
| `80211a` | 82 kHz | Lower, because real Wi-Fi uses only 52 of its 64 subcarriers |
| `fm-data` | 22–38 kHz | No: ignores the setting |
| `lfm-radar` | 46–83 kHz | No: ignores the setting |

So I **withdraw my suggestion to swap 8psk for lfm-radar**. It doesn't respect the bandwidth setting, and its chirp length is random.

---

### Q9 (revisited): Data source

Options:

- **(a)** Use the dataset path with the settings above, return the clean component, and add a config `snr_db` option: `none` (the default) means clean, a number means our own total-power AWGN.
- **(b)** Use the dataset path and accept its noisy output with `snr_db = 100`.
- **(c)** Call the generators directly.

Option (a) keeps the documented TorchSigIterableDataset entry point you wanted, gives a truly clean signal, and lets you add noise later with an SNR whose meaning you understand. It's also easy to compare against (c) in a prototype if you still want to.

**Recommended:** (a).

**Answer:** (a).

### Q22: Fixed pulse shape via a small generator subclass

Should `gen_iq_data.py` include a small subclass of TorchSig's constellation generator that uses the configured `pulse_shape` and `alpha_rolloff`? It's the only way to get a deterministic pulse shape, on either the dataset or the direct path. FSK, OFDM and AM have no pulse-shape choice, so the setting is ignored for them, and the docstring would say so.

**Recommended:** Yes.

**Answer:** Yes.

### Q23: Trustworthy metadata

Should our metadata come from *our* inputs plus derived values rather than TorchSig's estimates? It would include:

- modulation, sample rate, bandwidth, pulse shape, α
- symbol rate, samples per symbol (computed with the formulas above, including γ for FSK)
- raw power before normalization
- seed

TorchSig's overwritten `bandwidth` estimate would be dropped, or kept only under a clearly labelled name like `torchsig_estimated_bandwidth`.

**Recommended:** Yes, and drop TorchSig's estimate.

**Answer:** Keep estimates from Torchsig bu label them as estimates. 

### Q24: What "clean signal" means

Should the glossary define a **clean signal** as an I/Q capture with no impairments, no channel effects, and no added noise, and a **noisy capture** as a clean signal plus our own AWGN at a stated total-power SNR? That would mean anything coming out of TorchSig's noise path is never called "clean".

**Recommended:** Yes.

**Answer:** Clean is anything with SNR better than 20dB and no channel effects. 

### Q25: Highlighting symbol instants in constellations

Samples per symbol can be fractional, and the delay through TorchSig's filters and resampler means the first symbol instant isn't at sample 0. Should we highlight symbol instants **only for PSK/QAM/ASK/OOK**, picking the timing offset automatically as the offset (0…samples-per-symbol) that makes the points cluster tightest? The docstring would explain this, since it's essentially what a receiver's timing recovery does. FSK, OFDM and AM would show all samples only.

**Recommended:** Yes.

**Answer:** Yes.

### Q21 (update): The Wi-Fi entry

`80211a` turned out to respect the bandwidth setting (82 kHz, because real Wi-Fi uses only 52 of 64 subcarriers). Your options for the Wi-Fi entry:

- **(a)** Keep `ofdm-64`: generic OFDM with 64 subcarriers and one random constellation shared by all of them.
- **(b)** Use `80211a`: authentic Wi-Fi framing (preamble, pilots, 52 used subcarriers). It's more realistic and makes the scalogram more interesting, but you can't choose the subcarrier constellation.
- **(c)** Include both and drop something else, such as `256qam`.

**Recommended:** (c): keep both and drop `256qam`, since `64qam` already shows the QAM idea.

**Answer:** keep both and drop 246qam. 

---
---

# Round 3

I reviewed all your answers. Settled:

- **Q14, Q15, Q17, Q18, Q20, Q22, Q25:** as recommended.
- **Q9:** (a). Use the pinned dataset and take its clean component; noise is optional and added by us.
- **Q16:** YAML config; only `main.py` reads it; the seed lives in the config.
- **Q23:** metadata from our own inputs, with TorchSig's values kept under an "estimated" label (e.g. `torchsig_estimated_bandwidth`).
- **Q21:** the final 12 are `bpsk`, `qpsk`, `16qam`, `64qam`, `ook`, `2fsk`, `2gfsk`, `2gmsk`, `ofdm-64`, `80211a`, `am-dsb`, `lfm-radar`. That drops `8psk` (swapped for radar) and `256qam`.

Three things are still open: radar (your question), post-filter visuals (Q19), and the details of your "clean" definition (Q24).

---

## Radar: why I flip-flopped, and what I now recommend

The flip-flop was mine. First I suggested a radar chirp because a chirp is the textbook Gabor demo: its frequency sweeps linearly in time, so the **Gabor scalogram** shows a diagonal stripe, which no PSK/QAM signal can show you. Then the measurement showed TorchSig's `lfm-radar` doesn't behave as configured, so I withdrew the suggestion. You still want radar, and I agree it's worth having. The question is just how to get a good one.

I read TorchSig's source (`signals/builders/lfm.py`). Its `lfm-radar` is **not a pulsed radar**:

- It is **continuous back-to-back up-chirps** sweeping −bw/2 → +bw/2, with no off-time between them. A real pulsed radar transmits a short pulse and then listens (silence) until the next pulse.
- The chirp length is **random** (about 320–10,240 output samples at our settings). Since our capture is 4096 samples, you'd often see less than one chirp, or a chirp with no visible start or end.
- **Half the time** (random) it applies a band-limiting filter, which is why the measured bandwidth varied.

### Q26: How to get a radar pulse

Options:

- **(a)** Use TorchSig's `lfm-radar` as-is, and just record which random chirp length and filter it picked.
- **(b)** Write a small **pulsed LFM radar** generator, using the same subclass approach as Q22 and TorchSig's own `chirp()` building block. It would have deterministic, configurable parameters:
  - **pulse width** (default 256 µs = 256 samples)
  - **pulse repetition interval (PRI)** (default 1024 µs = 1024 samples, so 4 pulses in a 4096-sample capture)
  - **sweep bandwidth** = the configured `bandwidth` (100 kHz), up-chirp
  - silence (zeros) between pulses

  It still flows through the same pipeline (normalization, metadata, plots).
- **(c)** Both, as two of the 12. Something else would have to go.

With (b), the scalogram shows four short diagonal stripes separated by gaps. Tuning σ then makes the **time–frequency uncertainty trade-off** visible:

- small σ: crisp pulse edges, but a blurry slope
- large σ: a sharp line, but smeared start and end

Note on normalization (Q13): unit average power is computed over the whole capture, including the silent gaps, so the pulses themselves will have higher-than-unit power. That's fine and correct, and the docstring will say so.

**Recommended:** (b). The name would be `lfm-pulse`, so nobody confuses it with TorchSig's `lfm-radar`.

**Answer:** Yes, do (b). Good name.

---

## Q19 (revisited): What to plot after the Gabor filter

You're right to be suspicious. I/Q time series and constellations are views of *a signal*. Most Gabor responses aren't meaningful signals to read symbols from; they are **measurements of how much of the signal lives near f₀, and when**. So the post-filter plots should answer "where is the energy in time and frequency?". Proposed views:

1. **Gabor scalogram:** |response| as an image, time on the x-axis and filter center frequency on the y-axis. This is the main event.
   - PSK/QAM: a horizontal band about 100 kHz wide around 0 Hz.
   - FSK: energy hopping between two frequencies as symbols change.
   - OOK: the band switching on and off.
   - OFDM: a wide flat band with a mid-capture gap if there's a cyclic prefix/preamble (`80211a`).
   - Radar: diagonal stripes.
2. **Gabor spectrum vs FFT spectrum:** the time-averaged |response|² of each filter, plotted against f₀ on top of an ordinary FFT power spectrum. This shows the bank is a smoothed, sampled spectrum analyzer, and how σ controls the smoothing.
3. **Magnitude traces for chosen filters:** |response(t)| for a few filters (from the config; the default is the filters nearest 0 Hz, the band edge, and out-of-band) as line plots, so you can read exact values that the scalogram's colors hide. Phase-equivariance demos also go here.
4. *(Optional, off by default)* **Constellation of the f₀ = 0 response only.** The 0 Hz Gabor filter is just a Gaussian low-pass, so its output *is* a meaningful signal: a smoothed version of the input. Its constellation shows how smoothing smears symbols into each other (inter-symbol interference) as σ grows. This is the one case where a post-filter constellation teaches something.

What gets dropped: post-filter I/Q time series, and constellations for off-center filters (including the de-rotation idea from the original Q19).

**Recommended:** Yes to 1–3 on by default, 4 available with a config flag and off by default.

**Answer:** Yes to all 1-4 by default. Config can turn them on and off, but default on. 

---

## Q24 (follow-up): Pinning down "clean"

You defined **clean** as SNR better than 20 dB and no channel effects. Three details:

- **(a) Which SNR?** Should "SNR" mean ordinary **total-power SNR** (signal power ÷ noise power over the whole capture), which is what our own optional noise uses? TorchSig's peak-bin SNR reads about 13 dB higher than total-power SNR, so "20 dB" in TorchSig terms would be only about 7 dB real SNR.
- **(b) Hardware impairments.** TorchSig separates *channel effects* (fading, multipath, Doppler) from *transmitter hardware impairments* (IQ imbalance, phase noise, DC offset, nonlinearity). Should clean also exclude hardware impairments?
- **(c) Below 20 dB.** If the config sets `snr_db` below 20, should the program still run but label the capture **noisy** (in plot titles and metadata)? The alternative is refusing to run.

Also, `snr_db: null` (the default) means no noise at all, which counts as clean.

**Recommended:**

- (a) Yes, total-power SNR.
- (b) Yes, clean excludes hardware impairments too. None are applied in this project yet anyway.
- (c) Run, and label it noisy.

**Answer:** Yes, SNR is total power SNR. Yes, clean means no hardward impairments. Yes, still run if the data is not "clean" and you can label it. 

---
---

# Shared understanding: final summary (please confirm)

## Environment

- `python -m venv venv` (Python 3.14; TorchSig 2.2.0 verified working on it)
- `requirements.txt`: torchsig, numpy, scipy, matplotlib, pyyaml, pytest
- `.gitignore`: `venv/`, `outputs/`, `__pycache__/`, `.pytest_cache/`, `.DS_Store`

## Files

| File | Responsibility |
|---|---|
| `config.yaml` | All settings: capture, modulation, pulse shape, SNR, seed, filter bank, plot toggles, show/save |
| `gen_iq_data.py` | Builds one **I/Q capture** via a pinned `TorchSigIterableDataset`: center 0 Hz, full-length, one signal, no impairments. Takes the clean component, normalizes it to unit average power, and optionally adds our own AWGN at a total-power **SNR**. Includes the fixed-pulse-shape constellation subclass and the `lfm-pulse` generator. Returns data plus metadata. |
| `gen_1d_gabor.py` | Builds a single **Gabor filter** or a **Gabor filter bank** in normalized units. Both constant-σ (default) and constant-Q are available, with a docstring explaining the difference. |
| `main.py` | Reads the config, generates data, builds the bank, `apply_gabor_bank(iq, bank)` (centered, same-length convolution), and calls the plots. Script logic sits under `if __name__ == "__main__":`. |
| `plot_utils.py` | All plotting functions. Each docstring explains what the plot shows and how to read it. |
| `tests/test_gen_1d_gabor.py`, `tests/test_main.py` | Heavily commented, teaching-oriented tests: peak at f₀, envelope width, a tone lighting up the matching filter, phase equivariance |

## Data defaults (physical units)

- Sample rate 1 MHz, bandwidth 100 kHz, 4096 samples
- Seed in the config
- `snr_db: null`, meaning no noise
- Pulse shape `srrc`, α = 0.35, with `rectangular` as the alternative (constellation types only)
- `lfm-pulse`: 256 µs pulse width, 1024 µs PRI, sweeping the configured bandwidth

## Metadata

- Our own values: modulation, sample rate, bandwidth, pulse shape, α, symbol rate, **samples per symbol** (family-specific formula, explained in the docstring), raw power before normalization, SNR, a clean/noisy label, seed
- TorchSig's values, kept under `torchsig_estimated_*` names

## Modulations (12)

`bpsk`, `qpsk`, `16qam`, `64qam`, `ook`, `2fsk`, `2gfsk`, `2gmsk`, `ofdm-64`, `80211a`, `am-dsb`, `lfm-pulse`. Each has a "where you find it" description.

## Filter defaults (normalized units)

- Constant-σ: N = 32 center frequencies across [−0.5, 0.5), σ = 16 samples, length ±4σ (129 taps)
- N = 1 gives a single filter

## Plots

All on by default; each can be toggled in the config. Axes show both units: Hz and cycles/sample for frequency, µs and samples for time. Edge regions are shaded.

- **Data:** I/Q time series; constellation, with symbol instants highlighted for PSK/QAM/OOK using automatic timing-offset search
- **Filters:**
  - per filter: real/imaginary parts with the Gaussian envelope, and the magnitude frequency response
  - bank: an overlay of all frequency responses
- **After filtering:**
  - **Gabor scalogram**
  - **Gabor spectrum** vs the FFT spectrum
  - magnitude traces for chosen filters (default: nearest 0 Hz, band edge, out-of-band)
  - constellation of the f₀ = 0 response
- **Display:** shown interactively by default; `save_plots: true` writes PNGs to `outputs/<modulation>/`

## Defaults I picked without asking (change any of these)

- **One modulation per run**, set in the config (default `qpsk`).
- **Constant-Q option:** Q = 4 cycles per σ, with a floor of |f₀| ≥ 0.01 cycles/sample so the f₀ = 0 filter doesn't need an infinite σ.
- **No `center_freq` offset option for now.** The dataset is pinned to 0 Hz; it's easy to add later as a config key.
- **A short `README.md`** covering setup and run instructions, plus the modulation table.

**Confirm (or correct):** I confirm with one correction. Include an explanation in the readme about taking the clean signal and then adding our own, optional, WGN.
Approved, with one change: **no ADR file.** The data-source decision (use the pinned `TorchSigIterableDataset`, take its clean component, and add our own total-power AWGN) is recorded in three places:

- a section of `README.md`
- a code comment where `gen_iq_data.py` pulls out the clean component
- a code comment where it adds noise
