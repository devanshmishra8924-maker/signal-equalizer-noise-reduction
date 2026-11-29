"""DSP building blocks: signal generation, filters, equalizer, LMS, metrics."""
import numpy as np
from scipy import signal

FS = 16000  # sampling frequency (Hz)

# 5-band equalizer: (low, high) edges in Hz
BANDS = [(20, 250), (250, 1000), (1000, 2500), (2500, 5000), (5000, 7900)]


def make_signals(duration=4.0, fs=FS, seed=1):
    """Return (clean, noisy, hum, hiss). Clean = voice-like harmonics + tone."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * fs)) / fs
    f0 = 180 + 60 * np.sin(2 * np.pi * 0.5 * t)            # gliding pitch
    phase = 2 * np.pi * np.cumsum(f0) / fs
    voice = sum((1 / k) * np.sin(k * phase) for k in range(1, 12))
    voice *= 0.5 * (1 + np.sin(2 * np.pi * 2 * t)) / 2      # syllable-like AM
    tone = 0.25 * np.sin(2 * np.pi * 1200 * t) * (t > 2)    # instrument note
    clean = voice + tone
    clean /= np.max(np.abs(clean))
    hum = 0.4 * np.sin(2 * np.pi * 50 * t) + 0.2 * np.sin(2 * np.pi * 100 * t)
    hiss = 0.08 * rng.standard_normal(len(t))
    return clean, clean + hum + hiss, hum, hiss


def snr_db(clean, test):
    """SNR of 'test' against reference 'clean' in dB."""
    noise = test - clean
    return 10 * np.log10(np.sum(clean ** 2) / np.sum(noise ** 2))


def notch(x, f0=50.0, q=30.0, fs=FS):
    b, a = signal.iirnotch(f0, q, fs)
    return signal.filtfilt(b, a, x)


def lowpass_iir(x, fc=4000, order=6, fs=FS):
    sos = signal.butter(order, fc, "low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def equalizer(x, gains_db, fs=FS):
    """Split into 5 bands (Butterworth band-pass), scale, and sum."""
    y = np.zeros_like(x)
    for (lo, hi), g in zip(BANDS, gains_db):
        sos = signal.butter(4, [lo, hi], "bandpass", fs=fs, output="sos")
        y += signal.sosfiltfilt(sos, x) * 10 ** (g / 20)
    return y


def lms_hum_canceller(d, f_hum=50.0, mu=0.001, fs=FS):
    """2-weight adaptive noise canceller. d = signal + hum.
    Reference inputs are sin & cos at the hum frequency; LMS learns the
    amplitude/phase and subtracts it. Returns (e, weight history)."""
    n = np.arange(len(d))
    x1 = np.sin(2 * np.pi * f_hum * n / fs)
    x2 = np.cos(2 * np.pi * f_hum * n / fs)
    w = np.zeros(2)
    e = np.zeros_like(d)
    wh = np.zeros((len(d), 2))
    for i in range(len(d)):
        xv = np.array([x1[i], x2[i]])
        y = w @ xv
        e[i] = d[i] - y
        w = w + 2 * mu * e[i] * xv
        wh[i] = w
    return e, wh


def full_chain(noisy, gains_db=(0, 0, 0, 0, 0)):
    y = notch(noisy, 50)
    y = notch(y, 100)
    y = lowpass_iir(y, 4000)
    return equalizer(y, gains_db)
