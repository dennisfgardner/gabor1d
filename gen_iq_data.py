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
"""

import numpy as np
from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.signals.builders.constellation import ConstellationSignalGenerator, constellation_modulator
from torchsig.signals.signal_types import Signal
from torchsig.utils.defaults import TorchSigDefaults


# The curated modulation types. "family" is the textbook family; "kind" picks
# how the capture is generated and how samples per symbol is computed.
MODULATION_TABLE = {
    "bpsk": {
        "family": "PSK",
        "kind": "constellation",
        "where_you_find_it": "GPS L1 C/A, deep-space telemetry, 802.11a/g lowest rate, RFID backscatter",
    },
    "qpsk": {
        "family": "PSK",
        "kind": "constellation",
        "where_you_find_it": "Satellite TV (DVB-S), LTE/5G control channels, CDMA, Iridium",
    },
    "16qam": {
        "family": "QAM",
        "kind": "constellation",
        "where_you_find_it": "LTE/5G data, Wi-Fi 802.11a/g/n mid rates, microwave backhaul",
    },
    "64qam": {
        "family": "QAM",
        "kind": "constellation",
        "where_you_find_it": "Wi-Fi 802.11a/g/n top rates, DOCSIS cable modems, LTE, digital cable TV",
    },
    "ook": {
        "family": "ASK/OOK",
        "kind": "constellation",
        "where_you_find_it": "433/315 MHz key fobs, garage door openers, weather sensors, Morse code",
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
        return Signal(data=data, center_freq=0, bandwidth=bandwidth, pulse_shape_name=pulse_shape, alpha_rolloff=alpha)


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
):
    """Generate one I/Q capture and the metadata that describes it.

    Args:
        modulation_type: which signal to generate; a key of MODULATION_TABLE.
        sample_rate: Hz.
        bandwidth: Hz; the signal bandwidth passed to TorchSig.
        num_samples: capture length in samples.
        seed: random seed; the same seed gives a bit-identical capture.
        pulse_shape: "srrc" or "rectangular" (constellation types only).
        alpha_rolloff: SRRC rolloff in (0, 1); ignored for rectangular.

    Returns:
        (iq, metadata): `iq` is a complex128 array of `num_samples` samples with
        unit average power; `metadata` is a dict of our own values.
    """
    _check_modulation_type(modulation_type)
    if pulse_shape not in ("srrc", "rectangular"):
        raise ValueError(f"pulse_shape must be 'srrc' or 'rectangular', got {pulse_shape!r}")
    alpha = alpha_rolloff if pulse_shape == "srrc" else None
    generator = FixedPulseShapeConstellationGenerator(
        metadata={"constellation_name": modulation_type, "pulse_shape_name": pulse_shape, "alpha_rolloff": alpha}
    )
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

    metadata = {
        "modulation_type": modulation_type,
        "sample_rate": sample_rate,
        "bandwidth": bandwidth,
        "num_samples": num_samples,
        "raw_power": raw_power,
        "seed": seed,
        "pulse_shape": pulse_shape,
        "alpha_rolloff": alpha,
        "symbol_rate": bandwidth,
        "samples_per_symbol": sample_rate / bandwidth,
    }
    # TorchSig's own values (including its overwritten bandwidth estimate) are
    # kept only under torchsig_estimated_* names, never as ground truth.
    for key in component.keys():
        metadata[f"torchsig_estimated_{key}"] = component[key]
    return iq, metadata
