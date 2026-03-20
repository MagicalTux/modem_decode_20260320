#!/usr/bin/env python3
"""Refined analysis of V.34 probing and carrier frequencies."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64) / np.max(np.abs(data))

def extract(t_start, t_end):
    return data[int(t_start*rate):int(t_end*rate)]

# ================================================================
# Better probing analysis - analyze sub-sections separately
# ================================================================
print("=" * 70)
print("REFINED V.34 LINE PROBING ANALYSIS")
print("=" * 70)

# The probing region has two distinct parts
probe_sections = [
    ("Probe A (high-freq emphasis)", 12.55, 12.80),
    ("Probe B (broadband)", 12.85, 13.15),
    ("Probe C (low-freq emphasis)", 13.25, 13.55),
    ("Probe D (low-freq)", 13.55, 13.85),
    ("Full probe region", 12.55, 13.85),
]

v34_freqs = list(range(150, 3900, 150))

for section_name, t_start, t_end in probe_sections:
    seg = extract(t_start, t_end)
    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    print(f"\n--- {section_name} ({t_start:.2f}-{t_end:.2f}s) ---")

    # For each V.34 test frequency, find the peak magnitude
    results = []
    for target_f in v34_freqs:
        # Find the closest FFT bin
        idx = np.argmin(np.abs(freqs - target_f))
        # Check a few bins around it for the actual peak
        search_range = 5
        local_start = max(0, idx - search_range)
        local_end = min(len(mag), idx + search_range + 1)
        local_peak_idx = local_start + np.argmax(mag[local_start:local_end])
        local_peak_mag = mag[local_peak_idx]
        local_peak_freq = freqs[local_peak_idx]
        results.append((target_f, local_peak_freq, local_peak_mag))

    max_m = max(m for _, _, m in results)

    # Show results sorted by frequency
    strong = [(tf, pf, m) for tf, pf, m in results if m/max_m > 0.05]
    if strong:
        print(f"  {'Target':>6}  {'Actual':>8}  {'Rel':>5}  Bar")
        for tf, pf, m in strong:
            rel = m / max_m
            bar = '#' * int(rel * 40)
            print(f"  {tf:5d}Hz  {pf:7.1f}Hz  {rel:4.0%}  {bar}")

# ================================================================
# Aggregate probing: combine info from all sub-sections
# ================================================================
print("\n" + "=" * 70)
print("AGGREGATE FREQUENCY RESPONSE (combining all probe sections)")
print("=" * 70)

# Use the full region but with finer analysis
full_seg = extract(12.55, 13.85)
full_fft = np.fft.rfft(full_seg * np.hanning(len(full_seg)))
full_freqs = np.fft.rfftfreq(len(full_seg), 1/rate)
full_mag = np.abs(full_fft)

# Also compute per-sub-section and take the maximum at each frequency
# This handles the case where different probe phases emphasize different bands
combined = {}
for t_start, t_end in [(12.55, 12.80), (12.85, 13.15), (13.25, 13.55), (13.55, 13.85)]:
    seg = extract(t_start, t_end)
    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    for target_f in v34_freqs:
        idx = np.argmin(np.abs(freqs - target_f))
        search_range = 5
        local_start = max(0, idx - search_range)
        local_end = min(len(mag), idx + search_range + 1)
        peak_mag = np.max(mag[local_start:local_end])

        if target_f not in combined or peak_mag > combined[target_f]:
            combined[target_f] = peak_mag

max_combined = max(combined.values())
print(f"\n  {'Freq':>6}  {'Rel':>5}  {'Quality':>10}  Response")
print(f"  {'-'*6}  {'-'*5}  {'-'*10}  {'-'*40}")

for f in sorted(combined.keys()):
    m = combined[f]
    rel = m / max_combined
    if rel > 0.7: q = "EXCELLENT"
    elif rel > 0.4: q = "GOOD"
    elif rel > 0.15: q = "FAIR"
    elif rel > 0.05: q = "WEAK"
    else: q = "-"
    if rel > 0.03:
        bar = '#' * int(rel * 40)
        print(f"  {f:5d}Hz  {rel:4.0%}  {q:>10s}  {bar}")

# Determine usable range
usable = [f for f in sorted(combined.keys()) if combined[f]/max_combined > 0.15]
if usable:
    print(f"\n  Usable freq range (>15% response): {usable[0]} - {usable[-1]} Hz")
    print(f"  Usable bandwidth: {usable[-1] - usable[0]} Hz")
    good = [f for f in sorted(combined.keys()) if combined[f]/max_combined > 0.4]
    if good:
        print(f"  Good freq range (>40% response): {good[0]} - {good[-1]} Hz")

# ================================================================
# Better carrier analysis
# ================================================================
print("\n" + "=" * 70)
print("REFINED CARRIER / CENTER FREQUENCY")
print("=" * 70)

# Look at the S/S-bar training signal more carefully
# Use a very narrow window right at the start of training
for label, t_s, t_e in [
    ("Pre-training", 14.08, 14.15),
    ("Training start", 14.15, 14.25),
    ("Training mid", 14.25, 14.50),
    ("Training 1s", 14.5, 15.5),
]:
    seg = extract(t_s, t_e)
    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    # Find peaks
    peaks = []
    for i in range(5, len(mag)-5):
        if mag[i] > np.max(mag)*0.08 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
            peaks.append((freqs[i], mag[i]))
    peaks.sort(key=lambda x: x[1], reverse=True)

    print(f"\n  {label} ({t_s}-{t_e}s):")
    for f, m in peaks[:8]:
        rel = m / peaks[0][1] if peaks else 0
        print(f"    {f:7.1f} Hz  (rel: {rel:.0%})")

# ================================================================
# Analyze the 1520+2200 Hz dual tone (V.8 CM)
# ================================================================
print("\n" + "=" * 70)
print("V.8 CM/JM SIGNAL ANALYSIS (1520 + 2200 Hz)")
print("=" * 70)

seg = extract(5.85, 6.20)
fft = np.fft.rfft(seg * np.hanning(len(seg)))
freqs = np.fft.rfftfreq(len(seg), 1/rate)
mag = np.abs(fft)

peaks = []
for i in range(5, len(mag)-5):
    if mag[i] > np.max(mag)*0.1 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
        peaks.append((freqs[i], mag[i]))
peaks.sort(key=lambda x: x[1], reverse=True)

print(f"\n  Tones detected:")
for f, m in peaks[:5]:
    print(f"    {f:.1f} Hz")

# V.8 CM signal uses specific modulation
# The CM signal modulates at 1/2400 symbol rate on a 1200Hz carrier
# Alternatively, could be V.25 calling tone + something else
# 1520 Hz and 2200 Hz: difference = 680 Hz, sum/2 = 1860 Hz
# Or: center = 1860, deviation = 340 Hz
# Bell 202: mark=1200, space=2200 → the 2200 matches!
# But 1520 doesn't match Bell 202 mark (1200)
#
# Actually in V.8, CM uses DPSK at 300 baud on a 1200Hz carrier
# The call function (CF) tones are at specific frequencies:
# CF for V.34: 1520 Hz or similar

print(f"\n  Tone 1: {peaks[0][0]:.0f} Hz")
print(f"  Tone 2: {peaks[1][0]:.0f} Hz")
print(f"  Center: {(peaks[0][0]+peaks[1][0])/2:.0f} Hz")
print(f"  Separation: {abs(peaks[0][0]-peaks[1][0]):.0f} Hz")

# ================================================================
# Check 1360+1980 Hz tone (V.8 CI)
# ================================================================
print("\n" + "=" * 70)
print("V.8 CI SIGNAL ANALYSIS (1360 + 1980 Hz)")
print("=" * 70)

seg = extract(5.45, 5.70)
fft = np.fft.rfft(seg * np.hanning(len(seg)))
freqs = np.fft.rfftfreq(len(seg), 1/rate)
mag = np.abs(fft)

peaks = []
for i in range(5, len(mag)-5):
    if mag[i] > np.max(mag)*0.1 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
        peaks.append((freqs[i], mag[i]))
peaks.sort(key=lambda x: x[1], reverse=True)

print(f"\n  Tones detected:")
for f, m in peaks[:5]:
    print(f"    {f:.1f} Hz")
if len(peaks) >= 2:
    print(f"\n  Center: {(peaks[0][0]+peaks[1][0])/2:.0f} Hz")
    print(f"  Separation: {abs(peaks[0][0]-peaks[1][0]):.0f} Hz")

# ================================================================
# Phase-reversal detection on 2100 Hz answer tone (ANSam)
# ================================================================
print("\n" + "=" * 70)
print("ANSWER TONE ANALYSIS (ANS/ANSam)")
print("=" * 70)

ans_seg = extract(9.25, 10.35)
fft = np.fft.rfft(ans_seg * np.hanning(len(ans_seg)))
freqs = np.fft.rfftfreq(len(ans_seg), 1/rate)
mag = np.abs(fft)

peaks = []
for i in range(5, len(mag)-5):
    if mag[i] > np.max(mag)*0.1 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
        peaks.append((freqs[i], mag[i]))
peaks.sort(key=lambda x: x[1], reverse=True)

print(f"\n  Main frequency: {peaks[0][0]:.1f} Hz")
if peaks[0][0] > 2050 and peaks[0][0] < 2150:
    print(f"  => V.25 Answer Tone (2100 Hz)")

# Check for phase modulation (ANSam has 15Hz AM modulation)
# Also check for phase reversals every 450ms
# Compute envelope
from scipy.signal import hilbert
analytic = hilbert(ans_seg)
envelope = np.abs(analytic)

# Look for AM modulation on the envelope
env_fft = np.fft.rfft(envelope - np.mean(envelope))
env_freqs = np.fft.rfftfreq(len(envelope), 1/rate)
env_mag = np.abs(env_fft)

# Find AM frequency
env_peaks = []
for i in range(2, len(env_mag)-2):
    if env_mag[i] > np.max(env_mag[2:])*0.2 and env_mag[i] > env_mag[i-1] and env_mag[i] > env_mag[i+1]:
        env_peaks.append((env_freqs[i], env_mag[i]))
env_peaks.sort(key=lambda x: x[1], reverse=True)

if env_peaks and env_peaks[0][0] > 10 and env_peaks[0][0] < 20:
    print(f"  AM modulation detected at: {env_peaks[0][0]:.1f} Hz")
    print(f"  => ANSam (Answer with AM modulation) - V.8 compatible")
elif env_peaks:
    print(f"  Envelope modulation: {env_peaks[0][0]:.1f} Hz")
    print(f"  (Standard ANS if no 15Hz AM, ANSam if ~15Hz AM present)")
else:
    print(f"  No AM modulation detected → standard ANS tone")

# ================================================================
# Analyze the transition from tones to broadband around 16.5s
# What happens at 20.8s (retrain region)?
# ================================================================
print("\n" + "=" * 70)
print("DATA REGION ANALYSIS")
print("=" * 70)

for label, t_s, t_e in [
    ("Modem data phase 1", 16.6, 20.7),
    ("Retrain/transition", 20.7, 21.2),
    ("Tone signal at 21s", 21.0, 21.7),
    ("Post-retrain data", 23.2, 25.8),
]:
    seg = extract(t_s, t_e)
    rms = np.sqrt(np.mean(seg**2))

    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    # Spectral centroid
    total = np.sum(mag[10:])
    centroid = np.sum(freqs[10:] * mag[10:]) / total if total > 0 else 0

    # Top peaks
    peaks = []
    for i in range(10, len(mag)-5):
        if mag[i] > np.max(mag)*0.05 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
            peaks.append((freqs[i], mag[i]))
    peaks.sort(key=lambda x: x[1], reverse=True)

    print(f"\n  {label} ({t_s}-{t_e}s):")
    print(f"    RMS: {rms:.4f}  Centroid: {centroid:.0f} Hz")
    print(f"    Top peaks: {', '.join(f'{f:.0f}Hz' for f,_ in peaks[:8])}")

# Check the tone at 21s more closely
print("\n  Detailed tone analysis at 21.0-21.7s:")
seg = extract(21.0, 21.7)
fft = np.fft.rfft(seg * np.hanning(len(seg)))
freqs = np.fft.rfftfreq(len(seg), 1/rate)
mag = np.abs(fft)

# Find ALL significant peaks
threshold = np.max(mag) * 0.05
peaks = []
for i in range(5, len(mag)-5):
    if mag[i] > threshold and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
        peaks.append((freqs[i], mag[i]))
peaks.sort(key=lambda x: x[0])

print(f"    All significant tones:")
for f, m in peaks:
    if f < 4000:
        rel = m / max(p[1] for p in peaks)
        bar = '#' * int(rel * 30)
        print(f"      {f:7.1f} Hz  ({rel:4.0%}) {bar}")
