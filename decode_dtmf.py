#!/usr/bin/env python3
"""Properly decode DTMF tones from the audio file."""

import numpy as np
from scipy.io import wavfile

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64) / np.max(np.abs(data))

DTMF_LOW = [697, 770, 852, 941]
DTMF_HIGH = [1209, 1336, 1477, 1633]
DTMF_MAP = {
    (697, 1209): '1', (697, 1336): '2', (697, 1477): '3', (697, 1633): 'A',
    (770, 1209): '4', (770, 1336): '5', (770, 1477): '6', (770, 1633): 'B',
    (852, 1209): '7', (852, 1336): '8', (852, 1477): '9', (852, 1633): 'C',
    (941, 1209): '*', (941, 1336): '0', (941, 1477): '#', (941, 1633): 'D',
}

def goertzel_mag(samples, freq, sample_rate):
    """Compute magnitude at a specific frequency using Goertzel algorithm."""
    N = len(samples)
    k = round(N * freq / sample_rate)
    w = 2 * np.pi * k / N
    coeff = 2 * np.cos(w)
    s1 = s2 = 0.0
    for s in samples:
        s0 = s + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return np.sqrt(s1*s1 + s2*s2 - coeff*s1*s2) / N

def detect_dtmf(samples, sample_rate):
    """Detect DTMF digit in a sample window."""
    # Compute energy at each DTMF frequency
    low_mags = [(f, goertzel_mag(samples, f, sample_rate)) for f in DTMF_LOW]
    high_mags = [(f, goertzel_mag(samples, f, sample_rate)) for f in DTMF_HIGH]

    best_low = max(low_mags, key=lambda x: x[1])
    best_high = max(high_mags, key=lambda x: x[1])

    # Check if best frequencies are dominant enough
    # Compare best to second-best in each group
    low_sorted = sorted(low_mags, key=lambda x: x[1], reverse=True)
    high_sorted = sorted(high_mags, key=lambda x: x[1], reverse=True)

    # Twist ratio: low and high should have similar magnitudes
    if best_low[1] < 0.005 or best_high[1] < 0.005:
        return None

    # The best should be at least 3x the second best
    if low_sorted[1][1] > 0 and low_sorted[0][1] / low_sorted[1][1] < 2.0:
        return None
    if high_sorted[1][1] > 0 and high_sorted[0][1] / high_sorted[1][1] < 2.0:
        return None

    # Twist ratio (difference between low and high magnitudes)
    ratio = best_high[1] / best_low[1] if best_low[1] > 0 else 999
    if ratio < 0.3 or ratio > 3.0:
        return None

    # Check that DTMF energy dominates total energy
    total_energy = np.sqrt(np.mean(samples**2))
    dtmf_energy = (best_low[1] + best_high[1]) / 2
    if total_energy > 0 and dtmf_energy / total_energy < 0.1:
        return None

    key = (best_low[0], best_high[0])
    return DTMF_MAP.get(key)

# Use 80ms windows with 20ms steps (only scan DTMF region: 0.5s to 4.0s)
window_ms = 80
step_ms = 20
window_samples = int(rate * window_ms / 1000)
step_samples = int(rate * step_ms / 1000)

print("=== DTMF Detection (0.5s - 4.0s) ===\n")

results = []
start_sample = int(0.5 * rate)
end_sample = int(4.0 * rate)

pos = start_sample
while pos + window_samples < end_sample:
    segment = data[pos:pos+window_samples]
    digit = detect_dtmf(segment, rate)
    time_s = pos / rate
    if digit:
        results.append((time_s, digit))
    pos += step_samples

# Group consecutive identical digits
if results:
    groups = []
    curr_digit = results[0][1]
    curr_start = results[0][0]
    curr_end = results[0][0]

    for t, d in results[1:]:
        if d == curr_digit and t - curr_end < 0.15:
            curr_end = t
        else:
            groups.append((curr_start, curr_end + window_ms/1000, curr_digit))
            curr_digit = d
            curr_start = t
            curr_end = t
    groups.append((curr_start, curr_end + window_ms/1000, curr_digit))

    sequence = ""
    for start, end, digit in groups:
        duration = end - start
        print(f"  {start:.3f}s - {end:.3f}s ({duration*1000:.0f}ms): '{digit}'")
        sequence += digit

    print(f"\nDTMF Sequence: {sequence}")
    print(f"Length: {len(sequence)} digits")

    # Try to parse as phone number
    if len(sequence) >= 10:
        if sequence[0] == '1' and len(sequence) >= 11:
            print(f"Phone number: {sequence[0]}-{sequence[1:4]}-{sequence[4:7]}-{sequence[7:]}")
        else:
            print(f"Phone number: {sequence[:3]}-{sequence[3:6]}-{sequence[6:]}")
