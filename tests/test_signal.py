import numpy as np


def test_signal_duration():
    Fs = 22050
    N = 22050

    duration = N / Fs

    assert duration == 1.0


def test_sine_rms():
    Fs = 22050
    N = 22050
    f = 440

    t = np.arange(N) / Fs
    x = np.sin(2 * np.pi * f * t)

    measured_rms = np.sqrt(np.mean(x**2))
    expected_rms = 1 / np.sqrt(2)

    assert np.isclose(
        measured_rms,
        expected_rms,
        rtol=0,
        atol=1e-12
    )