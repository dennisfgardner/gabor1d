"""Lessons about the I/Q capture generator.

`generate_iq_capture(...)` is the single public entry point. It returns a
complex I/Q capture (numpy array) plus a metadata dict describing it in our
own terms. These tests check that the data you learn from is what it claims
to be.
"""

import numpy as np
import pytest

from gen_iq_data import MODULATION_TABLE, generate_iq_capture

DEFAULTS = dict(
    modulation_type="qpsk",
    sample_rate=1e6,
    bandwidth=100e3,
    num_samples=4096,
    seed=1234,
)


def capture(**overrides):
    return generate_iq_capture(**{**DEFAULTS, **overrides})


@pytest.fixture(scope="module")
def qpsk():
    return capture()


def test_capture_is_complex_and_has_the_requested_length(qpsk):
    # An I/Q capture is one complex number per sample: I is the real part,
    # Q the imaginary part. 4096 samples at 1 MHz is 4.096 ms of signal.
    iq, _ = qpsk
    assert iq.shape == (4096,)
    assert np.iscomplexobj(iq)


def test_capture_has_unit_average_power(qpsk):
    # Average power is mean(|x|^2) = mean(I^2 + Q^2). Normalizing every capture
    # to 1 makes Gabor response amplitudes and scalogram colors comparable
    # across modulation types, whatever scale TorchSig produced.
    iq, _ = qpsk
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)


def test_raw_power_before_normalization_is_recorded(qpsk):
    # TorchSig's generators scale their output differently. We keep the power
    # *before* normalization so that difference stays visible.
    _, meta = qpsk
    assert meta["raw_power"] > 0
    assert meta["raw_power"] != pytest.approx(1.0)


def test_metadata_describes_the_capture_in_our_own_terms(qpsk):
    # These are the values we asked for, not TorchSig's estimates of them.
    _, meta = qpsk
    assert meta["modulation_type"] == "qpsk"
    assert meta["sample_rate"] == 1e6
    assert meta["bandwidth"] == 100e3
    assert meta["num_samples"] == 4096
    assert meta["seed"] == 1234


def test_same_seed_gives_a_bit_identical_capture(qpsk):
    # Reproducibility: comparing two filter settings is only fair if they see
    # exactly the same I/Q capture. Same seed -> same random symbols.
    iq, _ = qpsk
    iq_again, _ = capture()
    assert np.array_equal(iq, iq_again)


def test_different_seed_gives_a_different_capture(qpsk):
    iq, _ = qpsk
    iq_other, _ = capture(seed=99)
    assert not np.allclose(iq, iq_other)


def out_of_band_power_fraction(iq, sample_rate, half_width_hz):
    """Fraction of a capture's power at |f| > half_width_hz (from its FFT)."""
    power = np.abs(np.fft.fft(iq)) ** 2
    freqs = np.fft.fftfreq(iq.size, d=1 / sample_rate)
    return power[np.abs(freqs) > half_width_hz].sum() / power.sum()


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_srrc_pulse_shape_is_used_every_time(seed):
    # Left alone, TorchSig flips a coin for each capture: SRRC or rectangular
    # pulses. We pin it. An SRRC-shaped signal keeps essentially all its power
    # within the occupied bandwidth bandwidth * (1 + alpha) = 135 kHz, i.e.
    # |f| < 67.5 kHz. Six seeds would almost surely include a rectangular pick
    # if the choice were still random.
    iq, meta = capture(seed=seed, pulse_shape="srrc", alpha_rolloff=0.35)
    assert meta["pulse_shape"] == "srrc"
    assert meta["alpha_rolloff"] == 0.35
    assert out_of_band_power_fraction(iq, 1e6, 1.2 * 67.5e3) < 0.01


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6])
def test_rectangular_pulse_shape_is_used_every_time(seed):
    # Rectangular pulses jump between symbols. Those sharp edges spread power
    # far outside the nominal bandwidth (sinc-shaped sidelobes), so several
    # percent of the power lands outside the SRRC occupied band.
    iq, meta = capture(seed=seed, pulse_shape="rectangular")
    assert meta["pulse_shape"] == "rectangular"
    assert meta["alpha_rolloff"] is None
    assert out_of_band_power_fraction(iq, 1e6, 1.2 * 67.5e3) > 0.03


def test_samples_per_symbol_for_constellation_types(qpsk):
    # For PSK/QAM/ASK/OOK, TorchSig sets the symbol rate equal to the requested
    # bandwidth, so samples per symbol = sample_rate / bandwidth
    # = 1 MHz / 100 kHz = 10 at the defaults.
    _, meta = qpsk
    assert meta["symbol_rate"] == pytest.approx(100e3)
    assert meta["samples_per_symbol"] == pytest.approx(10.0)


OUR_KEYS = {
    "modulation_type", "sample_rate", "bandwidth", "num_samples", "raw_power",
    "seed", "pulse_shape", "alpha_rolloff", "symbol_rate", "samples_per_symbol",
    "snr_db", "label", "pulse_width_us", "pri_us",
    "fsk_modulation_index", "fsk_bt", "fsk_gamma",
}


def test_torchsig_values_appear_only_under_estimated_keys(qpsk):
    # TorchSig overwrites the signal's "bandwidth" with its own estimate
    # (about 998 kHz for a 100 kHz signal!). Its values are kept, but only
    # under torchsig_estimated_* names, so they are never mistaken for the
    # ground truth we asked for.
    _, meta = qpsk
    foreign = {k for k in meta if k not in OUR_KEYS and not k.startswith("torchsig_estimated_")}
    assert foreign == set()
    # And the reverse: values we set ourselves are never relabeled as estimates.
    assert "torchsig_estimated_pulse_shape_name" not in meta
    assert "torchsig_estimated_alpha_rolloff" not in meta
    assert "torchsig_estimated_bandwidth" in meta
    assert meta["bandwidth"] == 100e3


CONSTELLATION_TYPES = ["bpsk", "qpsk", "16qam", "64qam", "ook"]


@pytest.mark.parametrize("modulation_type", CONSTELLATION_TYPES)
def test_constellation_types_have_unit_power_and_ten_samples_per_symbol(modulation_type):
    # Every constellation modulation type (PSK, QAM, OOK) shares one recipe:
    # symbol rate = bandwidth, so samples per symbol = 1 MHz / 100 kHz = 10,
    # whatever the constellation. And every capture is normalized to unit power.
    iq, meta = capture(modulation_type=modulation_type)
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)
    assert meta["samples_per_symbol"] == pytest.approx(10.0)
    assert meta["modulation_type"] == modulation_type


@pytest.mark.parametrize("modulation_type", CONSTELLATION_TYPES)
def test_modulation_table_says_family_and_where_you_find_it(modulation_type):
    # The modulation table connects each signal to real systems.
    entry = MODULATION_TABLE[modulation_type]
    assert entry["family"]
    assert entry["where_you_find_it"]


def test_unknown_modulation_type_raises_a_clear_error():
    # TorchSig knows 69 names; this project uses a curated 12. A name outside
    # that set fails fast and tells you which names are supported.
    with pytest.raises(ValueError, match="qpsk") as excinfo:
        capture(modulation_type="8psk")
    assert "8psk" in str(excinfo.value)


FSK_TYPES = ["2fsk", "2gfsk", "2gmsk"]


@pytest.mark.parametrize("modulation_type", FSK_TYPES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fsk_types_have_unit_power_and_gamma_samples_per_symbol(modulation_type, seed):
    # For the FSK family TorchSig does not set symbol rate = bandwidth. The
    # tones are spread apart by the modulation index, so the same bandwidth
    # holds a *slower* symbol stream. TorchSig sizes it with an empirical
    # factor gamma (occupied bandwidth / symbol rate):
    #     symbol rate        = bandwidth / gamma
    #     samples per symbol = sample_rate * gamma / bandwidth
    # gamma depends on the (randomly drawn) modulation index and, for Gaussian
    # types, the BT product, so the generator reports them all.
    iq, meta = capture(modulation_type=modulation_type, seed=seed)
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)
    assert 0 < meta["fsk_gamma"] < 3
    assert meta["symbol_rate"] == pytest.approx(100e3 / meta["fsk_gamma"])
    assert meta["samples_per_symbol"] == pytest.approx(1e6 * meta["fsk_gamma"] / 100e3)
    # Pulse-shape settings do not apply to FSK.
    assert meta["pulse_shape"] is None
    assert meta["alpha_rolloff"] is None


def test_gmsk_has_modulation_index_one_half():
    # MSK and GMSK are FSK with modulation index exactly 0.5: the tones are
    # half a symbol rate apart, the closest spacing that keeps them orthogonal.
    # gamma for 2gmsk = (0.55 + 0.65 BT) * 2 * 0.5 + 1.10 BT * 0.5 (TorchSig's fit).
    _, meta = capture(modulation_type="2gmsk")
    bt = max(meta["fsk_bt"], 1 / 12)  # TorchSig floors BT by the filter span; 1/12 is the loosest floor
    assert meta["fsk_modulation_index"] == 0.5
    assert meta["fsk_gamma"] >= (0.55 + 0.65 * bt) + 0.55 * bt - 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_2fsk_samples_per_symbol_matches_the_capture(seed):
    # Check samples per symbol against the signal itself. In 2FSK the
    # instantaneous frequency (the phase step between consecutive samples) is
    # either positive or negative, flipping only at symbol boundaries. So the
    # shortest run of same-sign frequency is one symbol long. TorchSig resamples
    # to a fractional rate, so runs are whole numbers within a sample of the
    # true (fractional) samples per symbol.
    iq, meta = capture(modulation_type="2fsk", seed=seed)
    inst_freq = np.angle(iq[1:] * np.conj(iq[:-1]))
    flips = np.flatnonzero(np.diff(np.sign(inst_freq[100:-100])) != 0)
    shortest_run = np.diff(flips).min()
    assert abs(shortest_run - meta["samples_per_symbol"]) <= 1.0


@pytest.mark.parametrize("modulation_type", ["ofdm-64", "80211a"])
def test_ofdm_types_report_samples_per_ofdm_symbol(modulation_type):
    # OFDM sends N slow symbols in parallel on N subcarriers spaced
    # bandwidth / N apart. One OFDM symbol (one IFFT of N subcarrier values)
    # therefore lasts N / bandwidth seconds, i.e.
    #     N * sample_rate / bandwidth = 64 * 1 MHz / 100 kHz = 640 samples,
    # *excluding* the cyclic prefix copied in front of each OFDM symbol.
    # 802.11a also uses a 64-point FFT (only 52 subcarriers carry energy).
    iq, meta = capture(modulation_type=modulation_type)
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)
    assert meta["samples_per_symbol"] == pytest.approx(640.0)
    assert meta["symbol_rate"] == pytest.approx(100e3 / 64)
    assert meta["pulse_shape"] is None


def test_am_dsb_has_no_samples_per_symbol():
    # AM-DSB carries an analog message (TorchSig uses band-limited noise) on
    # the amplitude of a carrier. There are no discrete symbols, so samples per
    # symbol and symbol rate are not meaningful: reported as None.
    iq, meta = capture(modulation_type="am-dsb")
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)
    assert meta["samples_per_symbol"] is None
    assert meta["symbol_rate"] is None
    assert meta["pulse_shape"] is None
    assert MODULATION_TABLE["am-dsb"]["where_you_find_it"]


@pytest.fixture(scope="module")
def lfm_pulse():
    return capture(modulation_type="lfm-pulse", pulse_width_us=256, pri_us=1024)


def test_lfm_pulses_start_every_pri_and_last_one_pulse_width(lfm_pulse):
    # A pulsed radar transmits a short pulse, then listens in silence until the
    # next pulse. At 1 MHz, 1 us = 1 sample: 256 us pulses every 1024 us gives
    # 4 pulses in 4096 samples, each followed by 768 samples of silence.
    iq, meta = lfm_pulse
    assert meta["pulse_width_us"] == 256
    assert meta["pri_us"] == 1024
    on = np.abs(iq) > 0
    for start in (0, 1024, 2048, 3072):
        assert on[start : start + 256].all()
        assert not on[start + 256 : start + 1024].any()


def test_lfm_pulse_sweeps_the_bandwidth_upwards(lfm_pulse):
    # Each pulse is an up-chirp: its instantaneous frequency (phase step per
    # sample) rises linearly from -bandwidth/2 to +bandwidth/2, i.e. from
    # -0.05 to +0.05 cycles/sample at 100 kHz / 1 MHz.
    iq, _ = lfm_pulse
    pulse = iq[:256]
    inst_freq = np.angle(pulse[1:] * np.conj(pulse[:-1])) / (2 * np.pi)
    assert inst_freq[0] == pytest.approx(-0.05, abs=1e-3)
    assert inst_freq[-1] == pytest.approx(0.05, abs=1e-3)
    assert np.all(np.diff(inst_freq) > 0)


def test_lfm_pulse_unit_power_is_averaged_over_the_silent_gaps(lfm_pulse):
    # Unit average power is computed over the whole capture, *including* the
    # silence. With a 25 % duty cycle the pulses themselves therefore carry
    # power 1 / 0.25 = 4 (6 dB above unit).
    iq, meta = lfm_pulse
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)
    assert np.mean(np.abs(iq[:256]) ** 2) == pytest.approx(4.0, rel=1e-6)
    assert meta["samples_per_symbol"] is None


def test_lfm_pulse_is_deterministic(lfm_pulse):
    # Nothing about the LFM pulse is random: any seed gives the same capture.
    iq, _ = lfm_pulse
    iq_other, _ = capture(modulation_type="lfm-pulse", pulse_width_us=256, pri_us=1024, seed=99)
    assert np.array_equal(iq, iq_other)


@pytest.mark.parametrize("snr_db", [30.0, 10.0, 0.0])
def test_added_noise_has_the_requested_total_power_snr(snr_db):
    # Our SNR is total signal power / total noise power over the whole I/Q
    # capture (not TorchSig's peak-spectral-bin SNR). The clean signal has unit
    # power, so noise power = 10^(-SNR/10). Subtracting the clean capture from
    # the noisy one leaves exactly the noise we added, so we can measure it.
    clean, _ = capture()
    noisy, meta = capture(snr_db=snr_db)
    noise = noisy - clean
    measured_snr_db = 10 * np.log10(np.mean(np.abs(clean) ** 2) / np.mean(np.abs(noise) ** 2))
    assert measured_snr_db == pytest.approx(snr_db, abs=0.3)
    assert meta["snr_db"] == snr_db


@pytest.mark.parametrize(
    "snr_db, label",
    [(None, "clean signal"), (30.0, "clean signal"), (20.0, "noisy capture"), (10.0, "noisy capture")],
)
def test_clean_or_noisy_label(snr_db, label):
    # Glossary: a clean signal has no channel effects, no hardware impairments
    # (none are ever applied here) and either no noise or SNR above 20 dB.
    # Exactly 20 dB or below is a noisy capture: still valid, just labeled.
    _, meta = capture(snr_db=snr_db)
    assert meta["label"] == label


def test_no_snr_means_no_noise(qpsk):
    # snr_db = None (YAML null) adds nothing: the capture stays exactly clean.
    iq, meta = qpsk
    assert meta["snr_db"] is None
    assert np.mean(np.abs(iq) ** 2) == pytest.approx(1.0, rel=1e-9)


def test_noise_is_seeded():
    # The noise comes from the same seed, so noisy captures are reproducible too.
    a, _ = capture(snr_db=10.0)
    b, _ = capture(snr_db=10.0)
    c, _ = capture(snr_db=10.0, seed=99)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)
