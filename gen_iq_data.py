"""Generate one I/Q capture of a chosen modulation type from TorchSig.

The single public entry point is `generate_iq_capture`. It takes plain
arguments (no config file) and returns the I/Q capture as a complex numpy array
plus a metadata dict.

Where the data comes from
-------------------------
We use TorchSig's `TorchSigIterableDataset`, pinned so that it produces a
predictable capture: center frequency exactly 0 Hz, one signal spanning the
whole capture, a fixed bandwidth, no impairments, and a fixed seed. TorchSig
always adds a noise floor to the dataset output, so we take the *clean
component signal* instead, normalize it to unit average power, and (optionally)
add our own white Gaussian noise at a total-power SNR we control.

Pulse shaping (constellation types: PSK, QAM, ASK/OOK)
-----------------------------------------------------
Each symbol is a constellation point; a pulse-shaping filter turns the stream
of points into a continuous waveform. We choose the pulse shape ourselves
instead of TorchSig's random 50/50 pick:

- **SRRC** (square-root raised cosine, the default, rolloff alpha = 0.35):
  smooth pulses whose spectrum is confined to about bandwidth * (1 + alpha)
  (135 kHz at 100 kHz, alpha = 0.35). In the Gabor scalogram it is a clean
  band around 0 Hz. Between symbol instants the waveform takes in-between
  values, so a constellation of *every* sample shows curved paths between the
  ideal points; only the samples at symbol instants sit on them. alpha trades
  bandwidth for pulse compactness; it does **not** change the symbol rate.
- **Rectangular**: each symbol is held constant for one symbol period. The
  jumps between symbols spread power into sinc-shaped sidelobes far outside the
  nominal bandwidth (about 330 kHz measured), so many more Gabor filters light
  up. The constellation of every sample is tight points joined by straight jumps.

The pulse-shape settings are ignored for FSK, OFDM, AM and LFM pulse, which
have no pulse-shape choice.

Samples per symbol
------------------
Samples per symbol = sample_rate / symbol_rate. For constellation types
TorchSig sets the symbol rate equal to the requested bandwidth, so
samples per symbol = sample_rate / bandwidth (1 MHz / 100 kHz = 10).
It is reported as a float: TorchSig modulates at 4 samples per symbol and then
*resamples* to the requested rate, so it is generally not an integer.

The formula depends on the family:

- PSK / QAM / ASK / OOK: symbol rate = bandwidth, so
  samples per symbol = sample_rate / bandwidth.
- FSK / GFSK / GMSK: the tones are spread apart (by the modulation index), so
  the same bandwidth holds a slower symbol stream. TorchSig sizes it with an
  empirical factor gamma = occupied bandwidth / symbol rate, from
  `torchsig.signals.builders.fsk.fsk_bandwidth_symbol_product` (TorchSig 2.2.0):
      gamma = a * M * h + b * (1 - 1/M)
  with M the number of tones, h the modulation index, and (a, b) = (0.95, 0.70)
  for rectangular frequency pulses (FSK) or a = 0.55 + 0.65 BT, b = 1.10 BT for
  Gaussian ones (GFSK, GMSK; BT floored at 1 / (3 * filter span)). Then
      symbol rate = bandwidth / gamma,
      samples per symbol = sample_rate * gamma / bandwidth.
  h (and BT, span) are drawn at random per capture by TorchSig: FSK h is 1.0 or
  U(0.7, 1.01); GFSK h ~ U(0.1, 0.5); GMSK h = 0.5. They are recorded in the
  metadata (`fsk_modulation_index`, `fsk_bt`, `fsk_gamma`).
- OFDM-N: N subcarriers spaced bandwidth / N apart each carry one slow symbol,
  so one OFDM symbol (one IFFT) lasts N * sample_rate / bandwidth samples
  (640 for N = 64 at the defaults). This *excludes* the cyclic prefix that is
  copied in front of every OFDM symbol (16/64 of a symbol for 802.11a; random
  for TorchSig's generic OFDM), so OFDM symbols actually repeat a little more
  slowly. Both `ofdm-64` and `80211a` use N = 64.
- AM-DSB and LFM pulse: there are no discrete symbols (AM carries an analog
  message; an LFM pulse is a frequency sweep), so samples per symbol and symbol
  rate are not meaningful and are reported as None.

LFM pulse
---------
`lfm-pulse` is our own pulsed linear-FM radar generator (TorchSig's
`lfm-radar` is continuous back-to-back chirps of random length, a different
thing). Each pulse is an up-chirp sweeping -bandwidth/2 -> +bandwidth/2, built
with TorchSig's `chirp()` building block; pulses start every pulse repetition
interval (PRI) and last one pulse width, with silence (zeros) between them. It
is fully deterministic and flows through the same dataset pipeline.

Unit average power is computed over the *whole* capture, including the silent
gaps, so the pulses themselves have power 1 / duty cycle (4 at the defaults,
256 us / 1024 us). In the Gabor scalogram each pulse is a diagonal stripe. The
sigma trade-off is easy to see there: a small sigma gives crisp pulse edges but
a blurry slope; a large sigma gives a sharp sloped line but smeared starts and ends.
"""

import copy

import numpy as np

CLEAN_SNR_THRESHOLD_DB = 20.0
CLEAN_LABEL = "clean signal"
NOISY_LABEL = "noisy capture"
from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.signals.builder import BaseSignalGenerator
from torchsig.signals.builders.chirp import chirp
from torchsig.signals.builders.constellation import ConstellationSignalGenerator, constellation_modulator
from torchsig.signals.builders.fsk import (
    FSKSignalGenerator,
    fsk_bandwidth_symbol_product,
    fsk_modulator,
    fsk_random_params,
)
from torchsig.signals.signal_types import Signal
from torchsig.utils.defaults import TorchSigDefaults
from torchsig.utils.signal_building import lookup_signal_generator_by_string


# The curated modulation types. "family" is the textbook family; "kind" picks
# how the capture is generated and how samples per symbol is computed;
# "constellation_size" is the number of constellation points (constellation kinds only).
MODULATION_TABLE = {
    "bpsk": {
        "constellation_size": 2,
        "family": "PSK",
        "kind": "constellation",
        "where_you_find_it": "GPS L1 C/A, deep-space telemetry, 802.11a/g lowest rate, RFID backscatter",
    },
    "qpsk": {
        "constellation_size": 4,
        "family": "PSK",
        "kind": "constellation",
        "where_you_find_it": "Satellite TV (DVB-S), LTE/5G control channels, CDMA, Iridium",
    },
    "16qam": {
        "constellation_size": 16,
        "family": "QAM",
        "kind": "constellation",
        "where_you_find_it": "LTE/5G data, Wi-Fi 802.11a/g/n mid rates, microwave backhaul",
    },
    "64qam": {
        "constellation_size": 64,
        "family": "QAM",
        "kind": "constellation",
        "where_you_find_it": "Wi-Fi 802.11a/g/n top rates, DOCSIS cable modems, LTE, digital cable TV",
    },
    "ook": {
        "constellation_size": 2,
        "family": "ASK/OOK",
        "kind": "constellation",
        "where_you_find_it": "433/315 MHz key fobs, garage door openers, weather sensors, Morse code",
    },
    "2fsk": {
        "family": "FSK",
        "kind": "fsk",
        "where_you_find_it": "POCSAG pagers, ISM-band telemetry and remote sensors, early modems (Bell 103)",
    },
    "2gfsk": {
        "family": "FSK",
        "kind": "fsk",
        "where_you_find_it": "Bluetooth Classic and Bluetooth Low Energy, DECT cordless phones",
    },
    "2gmsk": {
        "family": "FSK",
        "kind": "fsk",
        "where_you_find_it": "GSM cellular, AIS ship tracking",
    },
    "ofdm-64": {
        "family": "OFDM",
        "kind": "ofdm",
        "num_subcarriers": 64,
        "where_you_find_it": "Generic 64-subcarrier OFDM, the Wi-Fi 802.11a/g layout (also DVB-T, LTE and 5G use OFDM)",
    },
    "80211a": {
        "family": "OFDM",
        "kind": "ofdm",
        "num_subcarriers": 64,
        "where_you_find_it": "Wi-Fi 802.11a/g with authentic framing: preamble, header, 52 of 64 subcarriers used",
    },
    "am-dsb": {
        "family": "AM",
        "kind": "analog",
        "where_you_find_it": "AM broadcast radio (530-1700 kHz), aviation VHF voice (118-137 MHz)",
    },
    "lfm-pulse": {
        "family": "LFM pulse (radar)",
        "kind": "lfm-pulse",
        "where_you_find_it": "Pulsed radars: air traffic control, weather, marine and automotive radar (pulse compression)",
    },
}


def _check_modulation_type(modulation_type: str) -> dict:
    """Return the table entry for a modulation type, or fail listing the supported ones."""
    if modulation_type not in MODULATION_TABLE:
        supported = ", ".join(MODULATION_TABLE)
        raise ValueError(f"unsupported modulation type {modulation_type!r}; supported: {supported}")
    return MODULATION_TABLE[modulation_type]


class FixedPulseShapeConstellationGenerator(ConstellationSignalGenerator):
    """TorchSig's constellation generator, with a configured (not random) pulse shape.

    Extra metadata: `pulse_shape_name` ("srrc" or "rectangular") and
    `alpha_rolloff` (used for SRRC only).
    """

    def generate(self) -> Signal:
        num_samples = self.random_generator.integers(
            low=self["signal_duration_in_samples_min"], high=self["signal_duration_in_samples_max"] + 1
        )
        bandwidth = self.random_generator.integers(low=self["bandwidth_min"], high=self["bandwidth_max"] + 1)
        pulse_shape = self["pulse_shape_name"]
        alpha = self["alpha_rolloff"] if pulse_shape == "srrc" else None
        data = constellation_modulator(
            self["constellation_name"], pulse_shape, bandwidth, self["sample_rate"], num_samples, alpha, self.random_generator
        )
        # Pulse shape and alpha are our own settings, reported in our metadata,
        # so they are not attached to the TorchSig Signal (whose fields end up
        # under torchsig_estimated_* names).
        return Signal(data=data, center_freq=0, bandwidth=bandwidth)


class RecordedParamsFSKGenerator(FSKSignalGenerator):
    """TorchSig's FSK generator, recording the random parameters it draws.

    `fsk_modulator` draws (modulation index, BT, filter span) from the random
    generator as its first step but does not return them. We preview those
    draws on an identical copy of the generator's random state, so the
    metadata can report the exact gamma used. The capture itself is unchanged.
    """

    def generate(self) -> Signal:
        num_samples = self.random_generator.integers(
            low=self["signal_duration_in_samples_min"], high=self["signal_duration_in_samples_max"] + 1
        )
        bandwidth = self.random_generator.integers(low=self["bandwidth_min"], high=self["bandwidth_max"] + 1)
        size, fsk_type = self["constellation_size"], self["fsk_type"]
        modulation_index, bt, span = fsk_random_params(fsk_type, copy.deepcopy(self.random_generator))
        gamma = fsk_bandwidth_symbol_product(size, modulation_index, bt, span)
        data = fsk_modulator(size, fsk_type, bandwidth, self["sample_rate"], num_samples, self.random_generator)
        return Signal(
            data=data, center_freq=0, bandwidth=bandwidth, fsk_modulation_index=modulation_index, fsk_bt=bt, fsk_gamma=gamma
        )


class LFMPulseGenerator(BaseSignalGenerator):
    """Pulsed LFM radar: up-chirp pulses every PRI with silence between them.

    Metadata: `pulse_width_samples`, `pri_samples`, plus the dataset's
    sample rate, bandwidth and duration. No randomness is used.
    """

    def generate(self) -> Signal:
        num_samples = int(self["signal_duration_in_samples_max"])
        bandwidth = self["bandwidth_max"]
        width, pri = int(self["pulse_width_samples"]), int(self["pri_samples"])
        half_sweep = bandwidth / 2 / self["sample_rate"]  # cycles/sample
        pulse = chirp(-half_sweep, half_sweep, width)
        data = np.zeros(num_samples, dtype=np.complex64)
        for start in range(0, num_samples, pri):
            stop = min(start + width, num_samples)
            data[start:stop] = pulse[: stop - start]
        return Signal(data=data, center_freq=0, bandwidth=bandwidth)


def _make_generator(modulation_type, pulse_shape, alpha, pulse_width_samples=None, pri_samples=None):
    """The TorchSig signal generator for one curated modulation type."""
    kind = MODULATION_TABLE[modulation_type]["kind"]
    if kind == "constellation":
        return FixedPulseShapeConstellationGenerator(
            metadata={"constellation_name": modulation_type, "pulse_shape_name": pulse_shape, "alpha_rolloff": alpha}
        )
    if kind == "fsk":
        size = int(modulation_type[0])
        return RecordedParamsFSKGenerator(metadata={"constellation_size": size, "fsk_type": modulation_type[1:]})
    if kind in ("ofdm", "analog"):
        return lookup_signal_generator_by_string(modulation_type)
    if kind == "lfm-pulse":
        return LFMPulseGenerator(metadata={"pulse_width_samples": pulse_width_samples, "pri_samples": pri_samples})
    raise AssertionError(f"no generator for kind {kind!r}")


def _symbol_metadata(modulation_type, sample_rate, bandwidth, component):
    """Symbol rate, samples per symbol and family-specific values (see module docstring)."""
    kind = MODULATION_TABLE[modulation_type]["kind"]
    if kind == "constellation":
        return {"symbol_rate": bandwidth, "samples_per_symbol": sample_rate / bandwidth}
    if kind == "fsk":
        gamma = float(component["fsk_gamma"])
        return {
            "symbol_rate": bandwidth / gamma,
            "samples_per_symbol": sample_rate * gamma / bandwidth,
            "fsk_modulation_index": float(component["fsk_modulation_index"]),
            "fsk_bt": None if component["fsk_bt"] is None else float(component["fsk_bt"]),
            "fsk_gamma": gamma,
        }
    if kind == "ofdm":
        n = MODULATION_TABLE[modulation_type]["num_subcarriers"]
        return {"symbol_rate": bandwidth / n, "samples_per_symbol": n * sample_rate / bandwidth}
    if kind in ("analog", "lfm-pulse"):
        return {"symbol_rate": None, "samples_per_symbol": None}
    raise AssertionError(f"no symbol metadata for kind {kind!r}")


def _pinned_dataset(signal_generator, sample_rate, bandwidth, num_samples, seed):
    """A TorchSigIterableDataset pinned to one predictable signal.

    - center frequency min = max = 0 Hz: the signal sits in the middle of
      baseband (and of the Gabor scalogram);
    - signal duration min = max = num_samples: the signal spans the full capture;
    - bandwidth min = max = bandwidth;
    - exactly one signal; no transforms, so no impairments;
    - seeded, so the same seed gives a bit-identical capture.

    TorchSig's SNR range is set very high, but that only affects the noisy
    `data` field, which we do not use (see `generate_iq_capture`).
    """
    metadata = TorchSigDefaults().default_dataset_metadata
    metadata.update(
        num_iq_samples_dataset=num_samples,
        sample_rate=sample_rate,
        fft_size=256,
        fft_stride=256,
        num_signals_min=1,
        num_signals_max=1,
        signal_center_freq_min=0,
        signal_center_freq_max=0,
        frequency_min=-sample_rate / 2,
        frequency_max=sample_rate / 2 - 1,
        signal_duration_in_samples_min=num_samples,
        signal_duration_in_samples_max=num_samples,
        bandwidth_min=bandwidth,
        bandwidth_max=bandwidth,
        snr_db_min=100.0,
        snr_db_max=100.0,
    )
    return TorchSigIterableDataset(signal_generators=[signal_generator], metadata=metadata, seed=seed)


def generate_iq_capture(
    modulation_type: str = "qpsk",
    sample_rate: float = 1e6,
    bandwidth: float = 100e3,
    num_samples: int = 4096,
    seed: int = 0,
    pulse_shape: str = "srrc",
    alpha_rolloff: float = 0.35,
    pulse_width_us: float = 256.0,
    pri_us: float = 1024.0,
    snr_db: float | None = None,
):
    """Generate one I/Q capture and the metadata that describes it.

    Args:
        modulation_type: which signal to generate; a key of MODULATION_TABLE.
        sample_rate: Hz.
        bandwidth: Hz; the signal bandwidth passed to TorchSig.
        num_samples: capture length in samples.
        seed: random seed; the same seed gives a bit-identical capture.
        pulse_shape: "srrc" or "rectangular". Constellation types only; ignored
            (and reported as None) for FSK, OFDM, AM and LFM pulse.
        alpha_rolloff: SRRC rolloff in (0, 1); ignored for rectangular.
        pulse_width_us: LFM pulse width in microseconds (lfm-pulse only).
        pri_us: LFM pulse repetition interval in microseconds (lfm-pulse only).
        snr_db: None for no noise, or the total-power SNR in dB at which to add
            complex white Gaussian noise. A capture is labeled a clean signal if
            there is no noise or SNR > 20 dB, otherwise a noisy capture.

    Returns:
        (iq, metadata): `iq` is a complex128 array of `num_samples` samples; the
        clean signal has unit average power (noise, if any, is added on top);
        `metadata` is a dict of our own values, with TorchSig's under
        `torchsig_estimated_*` keys.
    """
    entry = _check_modulation_type(modulation_type)
    if pulse_shape not in ("srrc", "rectangular"):
        raise ValueError(f"pulse_shape must be 'srrc' or 'rectangular', got {pulse_shape!r}")
    if entry["kind"] == "constellation":
        alpha = alpha_rolloff if pulse_shape == "srrc" else None
    else:
        pulse_shape = alpha = None
    pulse_width_samples = round(pulse_width_us * 1e-6 * sample_rate)
    pri_samples = round(pri_us * 1e-6 * sample_rate)
    if entry["kind"] == "lfm-pulse" and not 0 < pulse_width_samples <= pri_samples:
        raise ValueError("lfm-pulse needs 0 < pulse width <= PRI (each at least one sample)")
    generator = _make_generator(modulation_type, pulse_shape, alpha, pulse_width_samples, pri_samples)
    dataset = _pinned_dataset(generator, sample_rate, bandwidth, num_samples, seed)
    sample = next(dataset)

    # Data-source decision: TorchSig *always* adds a noise floor to
    # `sample.data`, even at its highest SNR setting. The Signal it returns
    # keeps the clean signal separately in `component_signals[0].data`
    # (sample.data - component.data is exactly the noise). We use the clean
    # component so that a capture with no noise is truly clean, and add our own
    # noise later at a total-power SNR whose meaning we control. TorchSig's
    # own SNR is measured against the peak spectral bin, not total power.
    component = sample.component_signals[0]
    clean = np.asarray(component.data, dtype=np.complex128)

    # Unit average power: mean(|x|^2) = 1.
    raw_power = float(np.mean(np.abs(clean) ** 2))
    iq = clean / np.sqrt(raw_power)

    if snr_db is not None:
        # Our own noise, added after normalization. SNR here is total-power
        # SNR: signal power / noise power over the whole capture. The signal
        # has unit power, so the noise power is 10^(-SNR/10), split equally
        # between I and Q. We never use TorchSig's SNR, which is measured
        # against the peak spectral bin and reads ~13 dB higher for the same
        # noise. Seeded from the same seed, so noisy captures are reproducible.
        noise_power = 10 ** (-snr_db / 10)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
        iq = iq + np.sqrt(noise_power / 2) * noise

    # No channel effects or hardware impairments are ever applied, so the label
    # depends on noise alone.
    is_clean = snr_db is None or snr_db > CLEAN_SNR_THRESHOLD_DB

    metadata = {
        "modulation_type": modulation_type,
        "sample_rate": sample_rate,
        "bandwidth": bandwidth,
        "num_samples": num_samples,
        "raw_power": raw_power,
        "seed": seed,
        "snr_db": snr_db,
        "label": CLEAN_LABEL if is_clean else NOISY_LABEL,
        "pulse_shape": pulse_shape,
        "alpha_rolloff": alpha,
        **_symbol_metadata(modulation_type, sample_rate, bandwidth, component),
    }
    if entry["kind"] == "lfm-pulse":
        metadata["pulse_width_us"] = pulse_width_us
        metadata["pri_us"] = pri_us
    # TorchSig's own values (including its overwritten bandwidth estimate) are
    # kept only under torchsig_estimated_* names, never as ground truth. The
    # exact values our FSK subclass recorded are already in `metadata`.
    for key in component.keys():
        if key.startswith("fsk_"):
            continue
        metadata[f"torchsig_estimated_{key}"] = component[key]
    return iq, metadata
