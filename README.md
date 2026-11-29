# Audio Equalizer with Noise Reduction

Signals and Systems Innovative Assessment Project, Shri Ramswaroop Memorial University

**Team:** Devansh Mishra (202410101150175), Ambrish Singh (202410101150163)

Removes 50/100 Hz hum and hiss from an audio signal using FFT analysis, IIR notch and
low-pass filters, a 5-band equalizer, and an adaptive LMS noise canceller. Also compares FIR vs IIR filters.

## Results (SNR)
| Stage | SNR (dB) |
|---|---|
| Noisy input | -1.69 |
| Notch filters | 10.21 |
| Notch + low-pass | 13.15 |
| LMS (50+100 Hz) + low-pass | 12.37 |

## Run
```
pip install -r requirements.txt
cd src
python main.py   # generates audio/ and results/
python gui.py    # interactive equalizer sliders
```

## Structure
- `src/dsp_utils.py` - filters, equalizer, LMS, SNR
- `src/main.py` - runs the experiment, saves figures and WAV files
- `src/gui.py` - slider-based equalizer
- `audio/` - clean, noisy, denoised, equalized WAV files
- `results/` - figures and metrics
- `report/` - project report (Word)
