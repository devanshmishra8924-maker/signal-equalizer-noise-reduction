"""Runs the complete project: generates audio, filters it, saves figures/WAVs."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from dsp_utils import *

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, AUD = os.path.join(ROOT, "results"), os.path.join(ROOT, "audio")


def save_wav(name, x):
    wavfile.write(os.path.join(AUD, name), FS, (x / np.max(np.abs(x)) * 32000).astype(np.int16))


clean, noisy, hum, hiss = make_signals()
t = np.arange(len(clean)) / FS

# ---- processing ----
step1 = notch(notch(noisy, 50), 100)                  # remove hum only
step2 = lowpass_iir(step1, 4000)                      # remove hiss
eq_gains = (0, 3, 6, 0, -6)                           # example EQ setting (dB)
final = equalizer(step2, eq_gains)
lms_out, wh = lms_hum_canceller(noisy, 50, 0.001)
lms_out, _ = lms_hum_canceller(lms_out, 100, 0.001)   # 2nd canceller for harmonic
lms_out = lowpass_iir(lms_out, 4000)

save_wav("clean.wav", clean); save_wav("noisy.wav", noisy)
save_wav("denoised.wav", step2); save_wav("equalized.wav", final)

# ---- metrics ----
rows = [("Noisy input", noisy), ("After notch (50/100 Hz)", step1),
        ("After notch + low-pass", step2), ("LMS (50+100 Hz) + low-pass", lms_out)]
with open(os.path.join(RES, "metrics.txt"), "w") as f:
    for name, x in rows:
        line = f"{name:30s} SNR = {snr_db(clean, x):6.2f} dB"
        print(line); f.write(line + "\n")

# ---- Fig 1: time domain ----
fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
for a, x, ttl in zip(ax, [clean, noisy, step2], ["Clean (reference)", "Noisy (hum + hiss)", "After notch + low-pass"]):
    a.plot(t[:8000], x[:8000], lw=0.7); a.set_title(ttl); a.set_ylabel("Amplitude")
ax[-1].set_xlabel("Time (s)"); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig1_time.png"), dpi=150); plt.close()

# ---- Fig 2: spectrum ----
def spec(x):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) / len(x)
    return np.fft.rfftfreq(len(x), 1 / FS), 20 * np.log10(X + 1e-9)
plt.figure(figsize=(9, 4))
for x, lab in [(noisy, "Noisy"), (step2, "Filtered")]:
    f, X = spec(x); plt.plot(f, X, lw=0.8, label=lab)
plt.xlabel("Frequency (Hz)"); plt.ylabel("Magnitude (dB)"); plt.title("FFT spectrum before / after")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig2_spectrum.png"), dpi=150); plt.close()

# ---- Fig 3: spectrograms ----
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for a, x, ttl in zip(ax, [noisy, step2], ["Noisy", "Filtered"]):
    a.specgram(x, NFFT=512, Fs=FS, noverlap=256, cmap="magma", vmin=-110, vmax=-20)
    a.set_title(ttl); a.set_xlabel("Time (s)")
ax[0].set_ylabel("Frequency (Hz)"); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig3_spectrogram.png"), dpi=150); plt.close()

# ---- Fig 4: equalizer + notch responses ----
plt.figure(figsize=(9, 4))
for (lo, hi) in BANDS:
    sos = signal.butter(4, [lo, hi], "bandpass", fs=FS, output="sos")
    w, h = signal.sosfreqz(sos, 4096, fs=FS); plt.semilogx(w, 20 * np.log10(np.abs(h) + 1e-9), label=f"{lo}-{hi} Hz")
plt.ylim(-60, 5); plt.xlim(20, 8000); plt.xlabel("Frequency (Hz)"); plt.ylabel("Gain (dB)")
plt.title("5-band equalizer filter bank"); plt.legend(fontsize=7); plt.grid(alpha=.3, which="both")
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig4_eq_bands.png"), dpi=150); plt.close()

# ---- Fig 5: FIR vs IIR ----
fir = signal.firwin(101, 4000, fs=FS)
sos = signal.butter(6, 4000, "low", fs=FS, output="sos")
bI, aI = signal.butter(6, 4000, "low", fs=FS)
wF, hF = signal.freqz(fir, 1, 2048, fs=FS); wI, hI = signal.freqz(bI, aI, 2048, fs=FS)
gF = signal.group_delay((fir, [1]), w=2048, fs=FS)[1]; gI = signal.group_delay((bI, aI), w=2048, fs=FS)[1]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(wF, 20 * np.log10(abs(hF) + 1e-9), label="FIR (101 taps)"); ax[0].plot(wI, 20 * np.log10(abs(hI) + 1e-9), label="IIR Butterworth (order 6)")
ax[0].set_ylim(-80, 5); ax[0].set_title("Magnitude response"); ax[0].set_xlabel("Frequency (Hz)"); ax[0].set_ylabel("dB"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
fw = np.linspace(0, FS / 2, 2048)
ax[1].plot(fw, gF, label="FIR"); ax[1].plot(fw, gI, label="IIR"); ax[1].set_ylim(0, 120)
ax[1].set_title("Group delay (samples)"); ax[1].set_xlabel("Frequency (Hz)"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(RES, "fig5_fir_vs_iir.png"), dpi=150); plt.close()
with open(os.path.join(RES, "metrics.txt"), "a") as f:
    f.write(f"FIR group delay (const) = {np.mean(gF):.1f} samples; IIR group delay @1 kHz = {gI[int(1000/(FS/2)*2047)]:.2f} samples\n")
    f.write("FIR multiplications/sample = 101; IIR (order 6) = 3 biquads = 15\n")
print("FIR gd", np.mean(gF), "IIR gd 1k", gI[int(1000/(FS/2)*2047)])

# ---- Fig 6: LMS convergence ----
true_w = None
plt.figure(figsize=(9, 4))
plt.plot(t[:16000], wh[:16000, 0], label="w1 (sin)"); plt.plot(t[:16000], wh[:16000, 1], label="w2 (cos)")
plt.xlabel("Time (s)"); plt.ylabel("Weight"); plt.title("LMS weights converging to hum amplitude/phase (50 Hz)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(RES, "fig6_lms.png"), dpi=150); plt.close()
print("done")
