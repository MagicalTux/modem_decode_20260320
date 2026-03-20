#!/usr/bin/env python3
"""Analyze audio.mp3 for dial tone, DTMF, and modem signals."""

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
import subprocess
import sys

# Convert MP3 to WAV (mono, 44100Hz)
subprocess.run([
    'ffmpeg', '-y', '-i', 'audio.mp3', '-ac', '1', '-ar', '44100', '-f', 'wav', 'audio.wav'
], capture_output=True, check=True)

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64)
duration = len(data) / rate
print(f"Sample rate: {rate}, Duration: {duration:.3f}s, Samples: {len(data)}")

# Normalize
data = data / np.max(np.abs(data))

# Compute spectrogram for overview
f, t, Sxx = spectrogram(data, fs=rate, nperseg=2048, noverlap=1024)

# Find energy over time
energy = np.sum(Sxx, axis=0)
print(f"\nTime range: {t[0]:.3f} - {t[-1]:.3f}s")

# Look at energy profile to find segments
# Print energy at regular intervals
print("\n=== Energy profile (every 0.5s) ===")
for sec in np.arange(0, duration, 0.25):
    idx = np.argmin(np.abs(t - sec))
    # Get dominant frequencies at this time
    spectrum = Sxx[:, idx]
    top_freqs_idx = np.argsort(spectrum)[-10:]
    top_freqs = f[top_freqs_idx]
    top_powers = spectrum[top_freqs_idx]
    # Filter to significant ones
    threshold = np.max(spectrum) * 0.1
    significant = [(freq, pwr) for freq, pwr in zip(top_freqs, top_powers) if pwr > threshold]
    significant.sort(key=lambda x: x[0])
    freq_str = ", ".join(f"{freq:.0f}Hz({pwr:.2e})" for freq, pwr in significant)
    print(f"  t={sec:6.2f}s  energy={energy[idx]:.2e}  freqs: {freq_str}")

print("\n=== DTMF Detection ===")

# DTMF frequency pairs
DTMF_FREQS_LOW = [697, 770, 852, 941]
DTMF_FREQS_HIGH = [1209, 1336, 1477, 1633]
DTMF_MAP = {
    (697, 1209): '1', (697, 1336): '2', (697, 1477): '3', (697, 1633): 'A',
    (770, 1209): '4', (770, 1336): '5', (770, 1477): '6', (770, 1633): 'B',
    (852, 1209): '7', (852, 1336): '8', (852, 1477): '9', (852, 1633): 'C',
    (941, 1209): '*', (941, 1336): '0', (941, 1477): '#', (941, 1633): 'D',
}

def detect_dtmf_at(samples, sample_rate):
    """Detect DTMF tone using Goertzel algorithm."""
    N = len(samples)

    def goertzel(freq):
        k = int(0.5 + N * freq / sample_rate)
        w = 2 * np.pi * k / N
        coeff = 2 * np.cos(w)
        s0 = s1 = s2 = 0.0
        for sample in samples:
            s0 = sample + coeff * s1 - s2
            s2 = s1
            s1 = s0
        power = s1*s1 + s2*s2 - coeff*s1*s2
        return power

    # Compute power at each DTMF frequency
    low_powers = [(freq, goertzel(freq)) for freq in DTMF_FREQS_LOW]
    high_powers = [(freq, goertzel(freq)) for freq in DTMF_FREQS_HIGH]

    # Find best low and high
    best_low = max(low_powers, key=lambda x: x[1])
    best_high = max(high_powers, key=lambda x: x[1])

    # Check if there's actually a tone (power threshold)
    all_powers = [p for _, p in low_powers + high_powers]
    avg_power = np.mean(all_powers)

    if best_low[1] < avg_power * 1.5 or best_high[1] < avg_power * 1.5:
        return None, best_low, best_high

    key = (best_low[0], best_high[0])
    return DTMF_MAP.get(key, '?'), best_low, best_high

# Scan for DTMF tones with small windows
window_ms = 40  # 40ms windows
step_ms = 10    # 10ms steps
window_samples = int(rate * window_ms / 1000)
step_samples = int(rate * step_ms / 1000)

dtmf_results = []
pos = 0
while pos + window_samples < len(data):
    segment = data[pos:pos+window_samples]
    digit, low, high = detect_dtmf_at(segment, rate)
    time_s = pos / rate
    if digit:
        dtmf_results.append((time_s, digit, low, high))
    pos += step_samples

# Group consecutive same digits
if dtmf_results:
    grouped = []
    current_digit = dtmf_results[0][1]
    current_start = dtmf_results[0][0]
    current_end = dtmf_results[0][0]

    for time_s, digit, low, high in dtmf_results[1:]:
        if digit == current_digit and time_s - current_end < 0.1:
            current_end = time_s
        else:
            grouped.append((current_start, current_end, current_digit))
            current_digit = digit
            current_start = time_s
            current_end = time_s
    grouped.append((current_start, current_end, current_digit))

    print("Detected DTMF digits:")
    dtmf_sequence = ""
    for start, end, digit in grouped:
        dur = end - start + window_ms/1000
        print(f"  {start:.3f}s - {end:.3f}s ({dur:.3f}s): {digit}")
        dtmf_sequence += digit
    print(f"\nFull DTMF sequence: {dtmf_sequence}")
else:
    print("No DTMF tones detected")

print("\n=== Detailed frequency analysis of each segment ===")
# Analyze each 0.1s segment for frequency content
for sec in np.arange(0, duration, 0.1):
    start_sample = int(sec * rate)
    end_sample = min(start_sample + int(0.1 * rate), len(data))
    segment = data[start_sample:end_sample]

    if len(segment) < 1024:
        continue

    # FFT
    fft = np.fft.rfft(segment)
    freqs = np.fft.rfftfreq(len(segment), 1/rate)
    magnitude = np.abs(fft)

    # Find peaks
    peak_indices = np.argsort(magnitude)[-5:]
    peaks = [(freqs[i], magnitude[i]) for i in peak_indices if magnitude[i] > np.max(magnitude) * 0.2]
    peaks.sort(key=lambda x: x[0])

    rms = np.sqrt(np.mean(segment**2))
    if rms > 0.01:  # Only show segments with some energy
        peak_str = ", ".join(f"{freq:.1f}Hz" for freq, mag in peaks)
        print(f"  t={sec:6.2f}s  rms={rms:.4f}  peaks: {peak_str}")
