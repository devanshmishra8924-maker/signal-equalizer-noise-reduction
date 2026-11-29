"""Interactive 5-band equalizer with sliders (matplotlib). Run: python gui.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from dsp_utils import *

clean, noisy, _, _ = make_signals()
base = lowpass_iir(notch(notch(noisy, 50), 100), 4000)
labels = ["20-250", "250-1k", "1k-2.5k", "2.5k-5k", "5k-7.9k"]

fig, ax = plt.subplots(figsize=(9, 6))
plt.subplots_adjust(bottom=0.35)
f = np.fft.rfftfreq(len(base), 1 / FS)
line, = ax.plot(f, 20 * np.log10(np.abs(np.fft.rfft(base)) / len(base) + 1e-9), lw=.8)
ax.set_xlim(0, 8000); ax.set_ylim(-110, -20)
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("dB"); ax.set_title("Equalized spectrum")
sliders = []
for i, lab in enumerate(labels):
    s = Slider(plt.axes([0.15, 0.25 - i * 0.045, 0.7, 0.03]), lab + " Hz", -12, 12, valinit=0)
    sliders.append(s)

def update(_):
    y = equalizer(base, [s.val for s in sliders])
    line.set_ydata(20 * np.log10(np.abs(np.fft.rfft(y)) / len(y) + 1e-9)); fig.canvas.draw_idle()
for s in sliders: s.on_changed(update)
plt.show()
