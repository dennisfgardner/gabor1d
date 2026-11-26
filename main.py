"""Run one Gabor1D experiment: build a Gabor filter bank, apply it, and plot.

Only this file reads `config.yaml`. Every other module takes plain arguments,
so it can be reused from a notebook or a test.
"""

from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from gen_1d_gabor import GaborFilterBank


def apply_gabor_bank(iq: np.ndarray, bank: GaborFilterBank) -> np.ndarray:
    """Convolve an I/Q capture with every Gabor filter in a bank.

    The complex Gabor filter is applied directly to the complex I/Q samples
    (no splitting into I and Q), which makes the operation phase equivariant:
    rotating the capture by phi rotates every Gabor response by phi.

    The convolution is centered (non-causal) and same-length: filter tap n = 0
    lines up with the current sample, so each Gabor response is time-aligned
    with the capture and has the same number of samples. The capture is
    implicitly zero-padded, so the first and last `bank.half_lengths[i]`
    samples of response i are edge regions affected by that padding.

    Args:
        iq: complex I/Q capture, shape (num_samples,).
        bank: the Gabor filter bank.

    Returns:
        Complex array of Gabor responses, shape (len(bank), num_samples).
    """
    iq = np.asarray(iq, dtype=complex)
    responses = np.empty((len(bank), iq.size), dtype=complex)
    for i, taps in enumerate(bank.taps):
        # Every Gabor filter has an odd number of taps, so mode="same" keeps
        # the output exactly centered on the input.
        responses[i] = fftconvolve(iq, taps, mode="same")
    return responses


def default_chosen_filters(bank: GaborFilterBank, bandwidth: float, sample_rate: float) -> list[int]:
    """Bank indices of the filters nearest 0 Hz, the band edge and well out of band.

    In normalized frequency the signal occupies about [-B/2, +B/2] with
    B = bandwidth / sample_rate. The three filters are the ones nearest
    f = 0 (center of the signal), f = +B/2 (its upper band edge) and
    f = 1.5 B (well outside it), with the last one capped inside [-0.5, 0.5).
    Duplicates (possible in small banks) are dropped, keeping order.
    """
    b = bandwidth / sample_rate
    targets = [0.0, b / 2, min(1.5 * b, 0.45)]
    indices = [bank.nearest_index(f) for f in targets]
    return list(dict.fromkeys(indices))


def capture_label(meta: dict) -> str:
    """Short description of an I/Q capture for plot titles, e.g. "qpsk, noisy capture, SNR 10 dB"."""
    parts = [meta["modulation_type"], meta["label"]]
    if meta["snr_db"] is not None:
        parts.append(f"SNR {meta['snr_db']:g} dB")
    return ", ".join(parts)


def load_config(path):
    """Read the YAML config file into a dict."""
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def run(config: dict, output_root="outputs"):
    """Run the experiment described by `config`; return {plot name: Figure}."""
    import plot_utils
    from gen_1d_gabor import gabor_filter_bank
    from gen_iq_data import MODULATION_TABLE, generate_iq_capture

    sample_rate = config["sample_rate"]
    iq, meta = generate_iq_capture(
        modulation_type=config["modulation_type"],
        sample_rate=sample_rate,
        bandwidth=config["bandwidth"],
        num_samples=config["num_samples"],
        seed=config["seed"],
        pulse_shape=config["pulse_shape"],
        alpha_rolloff=config["alpha_rolloff"],
        pulse_width_us=config["pulse_width_us"],
        pri_us=config["pri_us"],
        snr_db=config.get("snr_db"),
    )
    name = meta["modulation_type"]
    label = capture_label(meta)
    print(f"I/Q capture: {label}")
    for key, value in meta.items():
        if not key.startswith("torchsig_estimated_"):
            print(f"  {key}: {value}")
    # Only constellation types (PSK/QAM/ASK/OOK) have discrete symbol points to highlight.
    constellation_size = MODULATION_TABLE[name].get("constellation_size")
    symbol_spacing = meta["samples_per_symbol"] if constellation_size else None

    fb = config["filter_bank"]
    bank = gabor_filter_bank(
        num_filters=fb["num_filters"],
        sigma=fb["sigma"],
        k=fb["k"],
        mode=fb["mode"],
        q=fb["q"],
        min_abs_f0=fb["min_abs_f0"],
    )
    responses = apply_gabor_bank(iq, bank)

    chosen = config.get("chosen_filters")
    if chosen is None:
        chosen = default_chosen_filters(bank, config["bandwidth"], sample_rate)

    # Each entry builds one figure; config["plots"] toggles them by name.
    plot_builders = {
        "iq_time_series": lambda: plot_utils.plot_iq_time_series(iq, sample_rate, label),
        "constellation": lambda: plot_utils.plot_constellation(
            iq, sample_rate, symbol_spacing, constellation_size, label
        ),
        "filter_responses": lambda: plot_utils.plot_filter_responses(bank, chosen, sample_rate),
        "bank_overlay": lambda: plot_utils.plot_bank_overlay(bank, sample_rate),
        "gabor_scalogram": lambda: plot_utils.plot_gabor_scalogram(responses, bank, sample_rate, label),
        "gabor_spectrum": lambda: plot_utils.plot_gabor_spectrum(iq, responses, bank, sample_rate, label),
        "magnitude_traces": lambda: plot_utils.plot_magnitude_traces(responses, bank, chosen, sample_rate, label),
        "f0_zero_constellation": lambda: plot_utils.plot_f0_zero_constellation(
            responses, bank, sample_rate, symbol_spacing, constellation_size, label
        ),
    }
    toggles = config.get("plots", {})
    figures = {plot_name: build() for plot_name, build in plot_builders.items() if toggles.get(plot_name, True)}

    if config.get("save_plots", False):
        out_dir = Path(output_root) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for plot_name, fig in figures.items():
            fig.savefig(out_dir / f"{plot_name}.png", dpi=120)
    return figures


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    config = load_config(Path(__file__).with_name("config.yaml"))
    run(config)
    if config.get("show_plots", True):
        plt.show()
