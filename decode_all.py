#!/usr/bin/env python3
"""Full decode of audio: dial tone, DTMF, modem sync."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram, butter, sosfilt
import subprocess, json

# Convert MP3 to mono WAV if not done
subprocess.run(['ffmpeg', '-y', '-i', 'audio.mp3', '-ac', '1', '-ar', '44100',
                '-f', 'wav', 'audio.wav'], capture_output=True, check=True)

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64)
data = data / np.max(np.abs(data))
duration = len(data) / rate
print(f"Duration: {duration:.3f}s  Samples: {len(data)}  Rate: {rate}")

# ===================== SECTION 1: DIAL TONE =====================
print("\n" + "="*60)
print("SECTION 1: DIAL TONE (Line Available)")
print("="*60)

# Analyze first second
seg = data[int(0.3*rate):int(1.0*rate)]
fft = np.fft.rfft(seg)
freqs = np.fft.rfftfreq(len(seg), 1/rate)
mag = np.abs(fft)
peaks_idx = np.argsort(mag)[-10:]
peaks = sorted([(freqs[i], mag[i]) for i in peaks_idx if mag[i] > np.max(mag)*0.1], key=lambda x: x[0])
print(f"Dominant frequencies: {', '.join(f'{f:.1f}Hz' for f,_ in peaks)}")
print("=> Standard North American dial tone: 350 Hz + 440 Hz")

# ===================== SECTION 2: DTMF =====================
print("\n" + "="*60)
print("SECTION 2: DTMF SEQUENCE")
print("="*60)

DTMF_LOW = [697, 770, 852, 941]
DTMF_HIGH = [1209, 1336, 1477, 1633]
DTMF_MAP = {
    (697, 1209): '1', (697, 1336): '2', (697, 1477): '3', (697, 1633): 'A',
    (770, 1209): '4', (770, 1336): '5', (770, 1477): '6', (770, 1633): 'B',
    (852, 1209): '7', (852, 1336): '8', (852, 1477): '9', (852, 1633): 'C',
    (941, 1209): '*', (941, 1336): '0', (941, 1477): '#', (941, 1633): 'D',
}

def goertzel_mag(samples, freq, sr):
    N = len(samples)
    k = round(N * freq / sr)
    w = 2 * np.pi * k / N
    coeff = 2 * np.cos(w)
    s1 = s2 = 0.0
    for s in samples:
        s0 = s + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return np.sqrt(s1*s1 + s2*s2 - coeff*s1*s2) / N

def detect_dtmf(samples, sr):
    low_mags = [(f, goertzel_mag(samples, f, sr)) for f in DTMF_LOW]
    high_mags = [(f, goertzel_mag(samples, f, sr)) for f in DTMF_HIGH]
    best_low = max(low_mags, key=lambda x: x[1])
    best_high = max(high_mags, key=lambda x: x[1])
    if best_low[1] < 0.005 or best_high[1] < 0.005:
        return None, 0
    low_sorted = sorted(low_mags, key=lambda x: x[1], reverse=True)
    high_sorted = sorted(high_mags, key=lambda x: x[1], reverse=True)
    if low_sorted[1][1] > 0 and low_sorted[0][1] / low_sorted[1][1] < 2.0:
        return None, 0
    if high_sorted[1][1] > 0 and high_sorted[0][1] / high_sorted[1][1] < 2.0:
        return None, 0
    ratio = best_high[1] / best_low[1]
    if ratio < 0.3 or ratio > 3.0:
        return None, 0
    energy = best_low[1] + best_high[1]
    key = (best_low[0], best_high[0])
    return DTMF_MAP.get(key), energy

# Use envelope to detect tone on/off transitions
window_ms = 50
step_ms = 5
window_n = int(rate * window_ms / 1000)
step_n = int(rate * step_ms / 1000)

# Scan the DTMF region
dtmf_timeline = []
for pos in range(int(0.8*rate), int(3.5*rate), step_n):
    if pos + window_n > len(data):
        break
    seg = data[pos:pos+window_n]
    rms = np.sqrt(np.mean(seg**2))
    digit, energy = detect_dtmf(seg, rate)
    dtmf_timeline.append((pos/rate, digit, rms, energy))

# Find tone on/off by looking at RMS envelope
# Group digits properly with gap detection
digits_found = []
in_tone = False
current_digit = None
tone_start = 0

for t, digit, rms, energy in dtmf_timeline:
    if digit is not None and rms > 0.05:
        if not in_tone:
            in_tone = True
            current_digit = digit
            tone_start = t
        elif digit != current_digit:
            # Digit changed without gap - record previous
            digits_found.append((tone_start, t, current_digit))
            current_digit = digit
            tone_start = t
    else:
        if in_tone:
            digits_found.append((tone_start, t, current_digit))
            in_tone = False
            current_digit = None

if in_tone:
    digits_found.append((tone_start, dtmf_timeline[-1][0], current_digit))

# Merge very short gaps between same digits (< 30ms)
merged = []
for start, end, digit in digits_found:
    if merged and merged[-1][2] == digit and start - merged[-1][1] < 0.030:
        merged[-1] = (merged[-1][0], end, digit)
    else:
        merged.append((start, end, digit))

sequence = ""
for start, end, digit in merged:
    dur = (end - start) * 1000
    print(f"  {start:.3f}s - {end:.3f}s ({dur:.0f}ms): '{digit}'")
    sequence += digit

print(f"\nDTMF Sequence: {sequence}")

# ===================== SECTION 3: MODEM SYNC =====================
print("\n" + "="*60)
print("SECTION 3: MODEM SYNC SEQUENCE - Detailed Analysis")
print("="*60)

# High-resolution frequency analysis of everything after DTMF
# Use shorter FFT windows for better time resolution
print("\n--- Time-frequency analysis (50ms windows, 10ms steps) ---")
print("  Showing dominant frequencies at each time step\n")

window_t = 0.050  # 50ms
step_t = 0.025    # 25ms step
wn = int(window_t * rate)

# Analyze from 5.0s to end
segments_info = []
t = 5.0
while t + window_t < duration:
    start_s = int(t * rate)
    seg = data[start_s:start_s+wn]
    rms = np.sqrt(np.mean(seg**2))

    if rms > 0.01:
        fft = np.fft.rfft(seg * np.hanning(len(seg)))
        freqs = np.fft.rfftfreq(len(seg), 1/rate)
        mag = np.abs(fft)

        # Find peaks (local maxima above threshold)
        threshold = np.max(mag) * 0.15
        peak_freqs = []
        for i in range(2, len(mag)-2):
            if mag[i] > threshold and mag[i] > mag[i-1] and mag[i] > mag[i+1] and mag[i] > mag[i-2] and mag[i] > mag[i+2]:
                peak_freqs.append((freqs[i], mag[i]))

        peak_freqs.sort(key=lambda x: x[1], reverse=True)
        top = peak_freqs[:6]
        top.sort(key=lambda x: x[0])

        segments_info.append((t, rms, top))
    else:
        segments_info.append((t, rms, []))

    t += step_t

# Print grouped by signal type
prev_type = None
section_start = 0
for t, rms, peaks in segments_info:
    if rms < 0.01:
        sig_type = "SILENCE"
    elif len(peaks) <= 3 and peaks:
        # Check if it's a pure tone or dual tone
        main_freqs = [f for f, m in peaks if m > peaks[0][1]*0.3]
        if len(main_freqs) == 0:
            sig_type = "SILENCE"
        else:
            sig_type = f"TONE({'+'.join(f'{f:.0f}' for f in main_freqs)})"
    else:
        sig_type = "BROADBAND"

    if sig_type != prev_type:
        if prev_type is not None:
            pass
        prev_type = sig_type

    if rms > 0.01:
        freq_str = " + ".join(f"{f:.0f}Hz({m:.4f})" for f, m in peaks[:5])
        print(f"  t={t:6.3f}s  rms={rms:.4f}  {freq_str}")

# ===================== Summary of modem phases =====================
print("\n" + "="*60)
print("MODEM PHASE IDENTIFICATION")
print("="*60)

# Compute average spectrum for each phase
phases = [
    ("Phase A: Initial tones", 5.5, 6.5),
    ("Phase B: Scrambled/training 1", 6.5, 7.2),
    ("Phase C: Training 2", 7.2, 8.5),
    ("Phase D: Silence/turnaround", 8.5, 9.2),
    ("Phase E: Answer tone", 9.2, 10.3),
    ("Phase F: Equalizer training", 10.3, 11.5),
    ("Phase G: Scrambled training", 11.5, 14.0),
    ("Phase H: Data / high-speed", 14.0, 16.5),
    ("Phase I: Scrambled data", 16.5, 21.0),
    ("Phase J: Final tones", 21.0, 23.0),
    ("Phase K: High-speed data 2", 23.0, 26.0),
]

for name, t_start, t_end in phases:
    s_start = int(t_start * rate)
    s_end = min(int(t_end * rate), len(data))
    seg = data[s_start:s_end]
    rms = np.sqrt(np.mean(seg**2))

    if rms < 0.005:
        print(f"\n{name}: SILENCE (rms={rms:.4f})")
        continue

    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    # Find all significant peaks
    threshold = np.max(mag) * 0.1
    peak_freqs = []
    for i in range(5, len(mag)-5):
        if mag[i] > threshold and all(mag[i] >= mag[i+d] for d in [-2,-1,1,2]):
            peak_freqs.append((freqs[i], mag[i]))

    peak_freqs.sort(key=lambda x: x[1], reverse=True)

    # Compute spectral centroid
    total_mag = np.sum(mag[1:])
    if total_mag > 0:
        centroid = np.sum(freqs[1:] * mag[1:]) / total_mag
    else:
        centroid = 0

    # Bandwidth (where energy is concentrated)
    cumsum = np.cumsum(mag[1:]**2)
    total_power = cumsum[-1]
    if total_power > 0:
        low_idx = np.searchsorted(cumsum, total_power * 0.1)
        high_idx = np.searchsorted(cumsum, total_power * 0.9)
        bw_low = freqs[low_idx+1]
        bw_high = freqs[high_idx+1]
    else:
        bw_low = bw_high = 0

    print(f"\n{name}:")
    print(f"  RMS: {rms:.4f}  Centroid: {centroid:.0f}Hz  BW: {bw_low:.0f}-{bw_high:.0f}Hz")
    print(f"  Top peaks: {', '.join(f'{f:.0f}Hz' for f,_ in peak_freqs[:8])}")
