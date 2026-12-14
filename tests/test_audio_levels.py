import numpy as np


def check_levels(x, expected_rms, expected_power, expected_dbfs):

    power = np.mean(x**2)
    rms = np.sqrt(power)

    rms_dbfs = 20 * np.log10(max(rms, 1e-6))
    power_dbfs = 10 * np.log10(max(power, 1e-12))

    assert np.isclose(rms, expected_rms, rtol=0, atol=1e-10)

    assert np.isclose(power, expected_power, rtol=0, atol=1e-10)

    assert np.isclose(rms_dbfs, expected_dbfs, rtol=0, atol=1e-10)

    assert np.isclose(power_dbfs, expected_dbfs, rtol=0, atol=1e-10)


def test_silence():

    x = np.zeros(22050)

    check_levels(x, 0, 0, -120)


def test_constant_signal():

    x = np.full(22050, 0.5)

    check_levels(x, 0.5, 0.25, -6.02059991328)


def test_sine_amplitude_one():

    Fs = 16000
    t = np.arange(Fs) / Fs

    x = np.sin(2 * np.pi * 1000 * t)

    check_levels(x, 1 / np.sqrt(2), 0.5, -3.01029995664)


def test_sine_amplitude_half():

    Fs = 16000
    t = np.arange(Fs) / Fs

    x = 0.5 * np.sin(2 * np.pi * 1000 * t)

    check_levels(x, 0.5 / np.sqrt(2), 0.125, -9.03089986992)


def test_time_axis():

    Fs = 22050
    N = 22050

    t = np.arange(N) / Fs

    assert len(t) == N
    assert t[0] == 0
    assert N / Fs == 1.0
    assert np.isclose(t[-1], (N - 1) / Fs)