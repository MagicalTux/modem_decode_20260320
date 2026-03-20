#!/usr/bin/env python3
"""
Decode modem sync sequence from audio.
Based on frequency analysis, the modem section contains:
- V.21 FSK at 300 baud (ch1: 980/1180Hz, ch2: 1650/1850Hz)
- V.25 answer tone at 2100Hz
- Possible V.34 training/probing signals
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, hilbert
import subprocess, struct

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64)
data = data / np.max(np.abs(data))

def bandpass(data, low, high, sr, order=5):
    sos = butter(order, [low, high], btype='band', fs=sr, output='sos')
    return sosfilt(sos, data)

def extract_segment(data, t_start, t_end, sr):
    return data[int(t_start*sr):int(t_end*sr)]

# Extract segments and save as WAV for minimodem
def save_wav(filename, samples, sr):
    samples_16 = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    wavfile.write(filename, sr, samples_16)

# ===================== Identify signal sections =====================
print("="*60)
print("SIGNAL STRUCTURE ANALYSIS")
print("="*60)

# Compute RMS in 25ms windows
window = int(0.025 * rate)
rms_timeline = []
for i in range(0, len(data) - window, window):
    rms = np.sqrt(np.mean(data[i:i+window]**2))
    rms_timeline.append((i/rate, rms))

# Find silence/signal boundaries
in_signal = False
segments = []
sig_start = 0
for t, rms in rms_timeline:
    if rms > 0.008 and not in_signal:
        in_signal = True
        sig_start = t
    elif rms < 0.005 and in_signal:
        in_signal = False
        segments.append((sig_start, t))
if in_signal:
    segments.append((sig_start, rms_timeline[-1][0]))

print("\nSignal segments (separated by silence):")
for i, (start, end) in enumerate(segments):
    dur = end - start
    seg = extract_segment(data, start, end, rate)
    peak_rms = np.sqrt(np.mean(seg**2))

    # Find dominant frequency
    fft = np.fft.rfft(seg[:min(len(seg), rate)])
    freqs = np.fft.rfftfreq(min(len(seg), len(seg)), 1/rate)
    mag = np.abs(fft)
    dom_idx = np.argmax(mag[10:]) + 10  # skip DC

    print(f"  Segment {i}: {start:.3f}s - {end:.3f}s ({dur:.3f}s) rms={peak_rms:.4f} dominant={freqs[dom_idx]:.0f}Hz")

# ===================== FSK Demodulation =====================
print("\n" + "="*60)
print("FSK DEMODULATION (V.21 300 baud)")
print("="*60)

def fsk_demodulate(samples, sr, f_mark, f_space, baud_rate):
    """Demodulate FSK signal using frequency discrimination."""
    # Bandpass around the FSK frequencies
    center = (f_mark + f_space) / 2
    bw = abs(f_space - f_mark) * 2
    filtered = bandpass(samples, center - bw, center + bw, sr)

    # Compute instantaneous frequency via analytic signal
    analytic = hilbert(filtered)
    inst_phase = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(inst_phase) * sr / (2 * np.pi)

    # Smooth the frequency estimate
    smooth_n = int(sr / baud_rate / 4)
    if smooth_n > 1:
        kernel = np.ones(smooth_n) / smooth_n
        inst_freq = np.convolve(inst_freq, kernel, mode='same')

    # Sample at bit centers
    samples_per_bit = sr / baud_rate
    threshold = center

    bits = []
    bit_times = []
    n_bits = int(len(inst_freq) / samples_per_bit)

    for i in range(n_bits):
        center_sample = int((i + 0.5) * samples_per_bit)
        # Average over middle 50% of bit
        half_bit = int(samples_per_bit * 0.25)
        start_s = max(0, center_sample - half_bit)
        end_s = min(len(inst_freq), center_sample + half_bit)

        if end_s > start_s:
            avg_freq = np.mean(inst_freq[start_s:end_s])
            # Mark = 1 (lower freq in V.21), Space = 0 (higher freq)
            bit = 1 if avg_freq < threshold else 0
            bits.append(bit)
            bit_times.append(center_sample / sr)

    return bits, bit_times, inst_freq

def decode_uart(bits, start_idx=0):
    """Decode async serial data (8N1) from bit stream."""
    chars = []
    i = start_idx
    while i < len(bits) - 10:
        # Look for start bit (0)
        if bits[i] == 0:
            # Extract 8 data bits (LSB first)
            byte_val = 0
            for b in range(8):
                if i + 1 + b < len(bits):
                    byte_val |= (bits[i + 1 + b] << b)
            # Check stop bit
            if i + 9 < len(bits) and bits[i + 9] == 1:
                chars.append(byte_val)
                i += 10
            else:
                i += 1
        else:
            i += 1
    return chars

# Try V.21 channel 1 (980/1180 Hz) on various segments
# The modem signal appears to be in segments after the dial/DTMF
modem_sections = [
    ("Calling modem initial (ch1)", 5.5, 7.2, 980, 1180, 300),
    ("Calling modem initial (ch2)", 5.5, 8.5, 1650, 1850, 300),
    ("Answer tone region", 9.2, 10.4, 2025, 2225, 300),
    ("Post-answer ch1", 10.3, 11.5, 980, 1180, 300),
    ("Post-answer ch2", 10.3, 12.5, 1650, 1850, 300),
    ("Full calling side", 5.5, 14.0, 980, 1180, 300),
    ("Full answer side", 5.5, 14.0, 1650, 1850, 300),
]

for name, t_start, t_end, f_mark, f_space, baud in modem_sections:
    seg = extract_segment(data, t_start, t_end, rate)
    if len(seg) < 100:
        continue

    bits, times, freqs = fsk_demodulate(seg, rate, f_mark, f_space, baud)
    chars = decode_uart(bits)

    # Also show raw bits for analysis
    bit_str = ''.join(str(b) for b in bits[:200])

    print(f"\n--- {name} ({t_start:.1f}s-{t_end:.1f}s, {f_mark}/{f_space}Hz @ {baud} baud) ---")
    print(f"  Raw bits ({len(bits)} total): {bit_str}...")
    if chars:
        hex_str = ' '.join(f'{c:02x}' for c in chars[:50])
        ascii_str = ''.join(chr(c) if 32 <= c < 127 else '.' for c in chars[:50])
        print(f"  Decoded bytes: {hex_str}")
        print(f"  ASCII: {ascii_str}")
    else:
        print("  No valid UART frames found")

# ===================== Try minimodem =====================
print("\n" + "="*60)
print("MINIMODEM DECODING ATTEMPTS")
print("="*60)

# Save various segments for minimodem
test_segments = [
    ("modem_full", 5.0, 14.0),
    ("modem_pre_answer", 5.5, 8.5),
    ("modem_post_answer", 9.0, 14.0),
    ("modem_calling", 5.5, 7.2),
    ("modem_answering", 7.2, 8.5),
    ("modem_v21_phase", 10.3, 12.5),
    ("modem_broadband", 14.0, 26.0),
    ("modem_tones1", 5.5, 6.5),
    ("modem_late", 16.5, 26.0),
]

for name, t_start, t_end in test_segments:
    seg = extract_segment(data, t_start, t_end, rate)
    save_wav(f'{name}.wav', seg, rate)

# Try minimodem with different settings
configs = [
    ("Bell103", "--rx 300"),
    ("Bell202", "--rx 1200"),
    ("V.21", "--rx 300 --mark 980 --space 1180"),
    ("V.21-ch2", "--rx 300 --mark 1650 --space 1850"),
    ("1200-custom", "--rx 1200 --mark 1200 --space 2200"),
    ("FSK-2100", "--rx 300 --mark 2025 --space 2225"),
]

wav_files = [f"{name}.wav" for name, _, _ in test_segments]

for config_name, config_args in configs:
    print(f"\n--- minimodem {config_name} ---")
    for wav_file in wav_files:
        try:
            result = subprocess.run(
                f"minimodem {config_args} -f {wav_file} --rx-one 2>&1",
                shell=True, capture_output=True, text=True, timeout=10
            )
            output = result.stdout.strip()
            err = result.stderr.strip()
            if output:
                hex_out = ' '.join(f'{ord(c):02x}' for c in output[:100])
                printable = ''.join(c if 32 <= ord(c) < 127 else '.' for c in output[:100])
                print(f"  {wav_file}: [{len(output)} chars] hex={hex_out}")
                print(f"  {wav_file}: ascii={printable}")
            # Show confidence info from stderr if available
            if err and 'confidence' in err.lower():
                for line in err.split('\n'):
                    if 'confidence' in line.lower():
                        print(f"  {wav_file}: {line.strip()}")
        except subprocess.TimeoutExpired:
            print(f"  {wav_file}: timeout")
        except Exception as e:
            print(f"  {wav_file}: error: {e}")

# ===================== Spectral analysis of V.34 probing =====================
print("\n" + "="*60)
print("V.34 PROBING / LINE QUALITY SIGNALS")
print("="*60)

# The section 14.1s onwards contains broadband data
# V.34 uses probing signals at specific frequencies to test the line
# Standard V.34 probe frequencies: 150Hz increments from 150Hz to 3750Hz

# Check for V.34 INFO tones at 12.5-14s region
print("\nAnalyzing potential V.34 INFO / probing signals:")
for t_start, t_end, label in [(12.5, 13.2, "Transition/INFO"), (13.2, 13.9, "Harmonic tones"), (14.1, 14.2, "Pre-data")]:
    seg = extract_segment(data, t_start, t_end, rate)
    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    # Find peaks
    threshold = np.max(mag) * 0.08
    peaks = []
    for i in range(5, len(mag)-5):
        if mag[i] > threshold and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
            peaks.append((freqs[i], mag[i]))
    peaks.sort(key=lambda x: x[1], reverse=True)

    print(f"\n  {label} ({t_start:.1f}-{t_end:.1f}s):")
    for f, m in peaks[:15]:
        print(f"    {f:.1f} Hz (magnitude: {m:.1f})")

# ===================== Analyze center frequency of data carrier =====================
print("\n" + "="*60)
print("DATA CARRIER ANALYSIS")
print("="*60)

# Analyze the main data section for carrier center frequency
for t_start, t_end, label in [(14.0, 16.5, "Initial data"), (16.5, 21.0, "Mid data"), (21.0, 23.0, "Pre-final"), (23.0, 26.0, "Final data")]:
    seg = extract_segment(data, t_start, t_end, rate)
    fft = np.fft.rfft(seg * np.hanning(len(seg)))
    freqs = np.fft.rfftfreq(len(seg), 1/rate)
    mag = np.abs(fft)

    # Spectral centroid
    total_mag = np.sum(mag[10:])
    centroid = np.sum(freqs[10:] * mag[10:]) / total_mag if total_mag > 0 else 0

    # Bandwidth
    cumsum = np.cumsum(mag[10:]**2)
    total_pwr = cumsum[-1]
    if total_pwr > 0:
        bw_10 = freqs[np.searchsorted(cumsum, total_pwr * 0.05) + 10]
        bw_90 = freqs[np.searchsorted(cumsum, total_pwr * 0.95) + 10]
    else:
        bw_10 = bw_90 = 0

    rms = np.sqrt(np.mean(seg**2))
    print(f"\n  {label} ({t_start:.1f}-{t_end:.1f}s):")
    print(f"    RMS: {rms:.4f}")
    print(f"    Spectral centroid: {centroid:.0f} Hz")
    print(f"    90% energy band: {bw_10:.0f} - {bw_90:.0f} Hz")

    # Find carrier (strongest single peak)
    peaks = []
    for i in range(20, len(mag)-5):
        if mag[i] > mag[i-1] and mag[i] > mag[i+1] and mag[i] > mag[i-2] and mag[i] > mag[i+2]:
            peaks.append((freqs[i], mag[i]))
    peaks.sort(key=lambda x: x[1], reverse=True)
    print(f"    Top frequencies: {', '.join(f'{f:.0f}Hz' for f, _ in peaks[:10])}")
