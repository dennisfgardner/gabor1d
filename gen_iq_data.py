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
"""

import numpy as np
from torchsig.datasets.datasets import TorchSigIterableDataset
from torchsig.utils.defaults import TorchSigDefaults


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
):
    """Generate one I/Q capture and the metadata that describes it.

    Args:
        modulation_type: which signal to generate (e.g. "qpsk").
        sample_rate: Hz.
        bandwidth: Hz; the signal bandwidth passed to TorchSig.
        num_samples: capture length in samples.
        seed: random seed; the same seed gives a bit-identical capture.

    Returns:
        (iq, metadata): `iq` is a complex128 array of `num_samples` samples with
        unit average power; `metadata` is a dict of our own values.
    """
    dataset = _pinned_dataset(modulation_type, sample_rate, bandwidth, num_samples, seed)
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
    }
    return iq, metadata
