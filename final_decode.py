#!/usr/bin/env python3
"""
Final comprehensive decoder for the audio signal.
Structure: Dial tone → DTMF → V.34 modem handshake (with V.21 FSK + line probing)
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, hilbert
import subprocess

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64) / np.max(np.abs(data))
duration = len(data) / rate

def bandpass(data, low, high, sr, order=5):
    sos = butter(order, [low, high], btype='band', fs=sr, output='sos')
    return sosfilt(sos, data)

def extract(t_start, t_end):
    return data[int(t_start*rate):int(t_end*rate)]

def save_wav(filename, samples, sr=44100):
    samples_16 = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    wavfile.write(filename, sr, samples_16)

# ================================================================
print("=" * 70)
print("COMPLETE SIGNAL DECODE: audio.mp3")
print("=" * 70)

# ================================================================
# SECTION 1: DIAL TONE
# ================================================================
print("\n" + "=" * 70)
print("1. LINE AVAILABLE SIGNAL (Dial Tone)")
print("=" * 70)

seg = extract(0.35, 1.05)
fft = np.fft.rfft(seg * np.hanning(len(seg)))
freqs = np.fft.rfftfreq(len(seg), 1/rate)
mag = np.abs(fft)

# Find the two main peaks
peaks = []
for i in range(5, len(mag)-5):
    if mag[i] > np.max(mag)*0.3 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
        peaks.append((freqs[i], mag[i]))
peaks.sort(key=lambda x: x[1], reverse=True)

print(f"  Duration: 0.35s - 1.05s (~0.7s)")
print(f"  Frequencies: {peaks[0][0]:.1f} Hz + {peaks[1][0]:.1f} Hz")
print(f"  => North American dial tone (350 Hz + 440 Hz)")
print(f"  Meaning: Line is available, ready for dialing")

# ================================================================
# SECTION 2: DTMF (refined with per-segment analysis)
# ================================================================
print("\n" + "=" * 70)
print("2. DTMF DIALING SEQUENCE")
print("=" * 70)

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

# Detect each DTMF tone by finding tone ON/OFF transitions using energy envelope
# Use 20ms analysis windows with 5ms steps
win_n = int(0.020 * rate)
step_n = int(0.005 * rate)

# Build a timeline of DTMF energy vs time
dtmf_timeline = []
for pos in range(int(0.8*rate), int(3.5*rate), step_n):
    if pos + win_n > len(data):
        break
    seg = data[pos:pos+win_n]

    # Goertzel at each DTMF frequency
    low_mags = {f: goertzel_mag(seg, f, rate) for f in DTMF_LOW}
    high_mags = {f: goertzel_mag(seg, f, rate) for f in DTMF_HIGH}

    best_low_f = max(low_mags, key=low_mags.get)
    best_high_f = max(high_mags, key=high_mags.get)
    best_low_m = low_mags[best_low_f]
    best_high_m = high_mags[best_high_f]

    # Total signal RMS
    rms = np.sqrt(np.mean(seg**2))

    dtmf_timeline.append({
        't': pos/rate,
        'rms': rms,
        'low_f': best_low_f,
        'low_m': best_low_m,
        'high_f': best_high_f,
        'high_m': best_high_m,
    })

# Find tone-on periods (where both low and high DTMF frequencies are strong)
tone_on = []
for entry in dtmf_timeline:
    is_on = (entry['low_m'] > 0.003 and entry['high_m'] > 0.003 and
             entry['rms'] > 0.03)
    if is_on:
        key = (entry['low_f'], entry['high_f'])
        digit = DTMF_MAP.get(key, '?')
        tone_on.append((entry['t'], digit, entry['low_f'], entry['high_f']))

# Group into digits (merge consecutive same digits, detect gaps)
digits = []
if tone_on:
    curr_start = tone_on[0][0]
    curr_digit = tone_on[0][1]
    curr_end = tone_on[0][0]
    curr_low = tone_on[0][2]
    curr_high = tone_on[0][3]

    for t, d, lf, hf in tone_on[1:]:
        if d == curr_digit and t - curr_end < 0.060:
            curr_end = t
        else:
            digits.append((curr_start, curr_end, curr_digit, curr_low, curr_high))
            curr_start = t
            curr_end = t
            curr_digit = d
            curr_low = lf
            curr_high = hf
    digits.append((curr_start, curr_end, curr_digit, curr_low, curr_high))

# Filter out very short detections (< 30ms) that are likely false
digits = [d for d in digits if (d[1] - d[0]) > 0.025]

# Print results
sequence = ""
for start, end, digit, low_f, high_f in digits:
    dur = (end - start + 0.020) * 1000  # add one window width
    print(f"  {start:.3f}s - {end+0.020:.3f}s ({dur:.0f}ms): '{digit}'  [{low_f}Hz + {high_f}Hz]")
    sequence += digit

print(f"\n  DTMF Sequence: {sequence}")
if sequence.startswith('1') and len(sequence) >= 11:
    print(f"  Phone Number: {sequence[0]}-{sequence[1:4]}-{sequence[4:7]}-{sequence[7:]}")

# ================================================================
# SECTION 3: MODEM SYNC
# ================================================================
print("\n" + "=" * 70)
print("3. MODEM SYNCHRONIZATION SEQUENCE")
print("=" * 70)

# ---- Phase map ----
print("\n  Signal Phase Map:")
print("  -" * 35)

phases = [
    (3.3, 5.4, "Silence", "Post-dial pause / Ring"),
    (5.45, 5.70, "V.8 CI", "Call Indicator (1360 + 1980 Hz dual tone)"),
    (5.72, 5.83, "Tone", "400 Hz brief tone"),
    (5.85, 6.23, "V.8 CM/JM", "Call Menu / Joint Menu (1520 + 2200 Hz)"),
    (6.25, 6.40, "ANSam preamble", "1880 Hz tone"),
    (6.40, 7.15, "V.21 ch1 TX", "FSK data (mark=980, space=1180 Hz, 300 baud)"),
    (7.15, 7.27, "Guard/turnaround", "Brief pause"),
    (7.28, 8.05, "V.21 ch2 TX", "FSK data (mark=1650, space=1850 Hz, 300 baud)"),
    (8.05, 8.35, "V.21 ch1 cont", "More FSK ch1 data (980/1180 Hz)"),
    (8.35, 9.22, "Silence", "Turnaround delay"),
    (9.22, 10.40, "ANS/ANSam", "Answer tone 2100 Hz (phase-reversing)"),
    (10.40, 11.38, "V.21 ch1 + ANS", "FSK ch1 data overlaid on 2100Hz carrier"),
    (11.38, 12.48, "V.21 ch1+ch2", "Both V.21 channels: INFO exchange (HDLC)"),
    (12.50, 13.18, "Transition", "Tones at ~150Hz intervals (pre-probing)"),
    (13.20, 13.90, "V.34 L1 Probing", "Line probing signal (150 Hz harmonic comb)"),
    (13.90, 14.10, "Transition", "Post-probing tones"),
    (14.10, 14.20, "S/S-bar signal", "Training carrier (1820 Hz + 3400 Hz 2nd harmonic)"),
    (14.20, 16.50, "V.34 Training", "Equalizer training, high-frequency emphasis"),
    (16.50, 20.80, "V.34 Data", "Broadband QAM data (spectral centroid ~1600 Hz)"),
    (20.80, 23.20, "V.34 Retrain/Rate", "Rate renegotiation or retrain sequence"),
    (23.20, 25.90, "V.34 Data (high)", "Broadband QAM data (higher power, centroid ~1850 Hz)"),
]

for start, end, name, desc in phases:
    dur = end - start
    print(f"  {start:6.2f}s - {end:5.2f}s ({dur:5.2f}s): {name}")
    print(f"  {'':28s}  {desc}")

# ================================================================
# LINE PROBING ANALYSIS (the key "sync" info about usable frequencies)
# ================================================================
print("\n" + "=" * 70)
print("4. V.34 LINE PROBING - USABLE FREQUENCY MAP")
print("=" * 70)
print("\n  The L1 probing signal tests the line at 150 Hz intervals.")
print("  Stronger tones = better line response at that frequency.\n")

# Analyze the L1 probing signal (13.2 - 13.9s)
l1_seg = extract(13.25, 13.85)
l1_fft = np.fft.rfft(l1_seg * np.hanning(len(l1_seg)))
l1_freqs = np.fft.rfftfreq(len(l1_seg), 1/rate)
l1_mag = np.abs(l1_fft)

# Check at each 150Hz interval
print(f"  {'Freq':>6s}  {'Magnitude':>10s}  {'Relative':>8s}  {'Quality':>10s}  Bar")
print(f"  {'-'*6}  {'-'*10}  {'-'*8}  {'-'*10}  {'-'*40}")

v34_test_freqs = list(range(150, 3900, 150))
probe_results = []

for target_f in v34_test_freqs:
    # Find the FFT bin closest to this frequency
    idx = np.argmin(np.abs(l1_freqs - target_f))
    # Average magnitude in a small window around the target
    window = 3
    local_mag = np.mean(l1_mag[max(0,idx-window):idx+window+1])
    probe_results.append((target_f, local_mag))

max_mag = max(m for _, m in probe_results)

for freq, mag in probe_results:
    rel = mag / max_mag if max_mag > 0 else 0
    if rel > 0.7:
        quality = "EXCELLENT"
    elif rel > 0.4:
        quality = "GOOD"
    elif rel > 0.15:
        quality = "FAIR"
    elif rel > 0.05:
        quality = "WEAK"
    else:
        quality = "UNUSABLE"

    bar_len = int(rel * 40)
    bar = '#' * bar_len

    if rel > 0.05:  # Only show frequencies with measurable response
        print(f"  {freq:5d}Hz  {mag:10.1f}  {rel:7.1%}  {quality:>10s}  {bar}")

# Determine usable bandwidth
usable = [(f, m) for f, m in probe_results if m/max_mag > 0.15]
if usable:
    low_edge = min(f for f, _ in usable)
    high_edge = max(f for f, _ in usable)
    print(f"\n  Usable frequency range: {low_edge} Hz - {high_edge} Hz")
    print(f"  Usable bandwidth: {high_edge - low_edge} Hz")

# ================================================================
# CARRIER / CENTER FREQUENCY
# ================================================================
print("\n" + "=" * 70)
print("5. CARRIER / CENTER FREQUENCY ANALYSIS")
print("=" * 70)

# The pre-data signal at 14.1-14.2s reveals the chosen carrier
pre_data = extract(14.10, 14.18)
fft2 = np.fft.rfft(pre_data * np.hanning(len(pre_data)))
freqs2 = np.fft.rfftfreq(len(pre_data), 1/rate)
mag2 = np.abs(fft2)

# Find the carrier peak (strongest below 2500Hz, excluding harmonics)
peaks2 = []
for i in range(10, len(mag2)-5):
    if mag2[i] > np.max(mag2)*0.1 and mag2[i] > mag2[i-1] and mag2[i] > mag2[i+1]:
        peaks2.append((freqs2[i], mag2[i]))
peaks2.sort(key=lambda x: x[1], reverse=True)

print(f"\n  Training signal tones:")
for f, m in peaks2[:5]:
    print(f"    {f:.0f} Hz (magnitude: {m:.1f})")

# V.34 carrier options: 1600, 1646, 1680, 1800, 1829, 1867, 1920, 1959
carrier_options = {
    1600: "Low carrier",
    1646: "Asymmetric low",
    1680: "Low-mid carrier",
    1800: "Symmetric (standard)",
    1829: "Asymmetric high",
    1867: "High-mid carrier",
    1920: "High carrier",
    1959: "Asymmetric highest",
}

if peaks2:
    main_carrier = peaks2[0][0]
    # Find closest V.34 carrier
    best_match = min(carrier_options.keys(), key=lambda x: abs(x - main_carrier))
    print(f"\n  Detected primary carrier: {main_carrier:.0f} Hz")
    print(f"  Closest V.34 carrier: {best_match} Hz ({carrier_options[best_match]})")

    if len(peaks2) > 1:
        second = peaks2[1][0]
        if second > 2 * main_carrier * 0.9:
            print(f"  Second harmonic at: {second:.0f} Hz (confirms carrier at {second/2:.0f} Hz)")

# Analyze data section spectral centroid for confirmation
data_seg = extract(14.5, 16.0)
fft3 = np.fft.rfft(data_seg * np.hanning(len(data_seg)))
freqs3 = np.fft.rfftfreq(len(data_seg), 1/rate)
mag3 = np.abs(fft3)
centroid = np.sum(freqs3[10:] * mag3[10:]) / np.sum(mag3[10:])

print(f"\n  Data section spectral centroid: {centroid:.0f} Hz")
print(f"  (V.34 data modulated around the carrier frequency)")

# ================================================================
# V.21 HDLC FRAME DECODE
# ================================================================
print("\n" + "=" * 70)
print("6. V.21 CONTROL CHANNEL DATA (HDLC Frames)")
print("=" * 70)

# Try to decode V.21 FSK using minimodem with binary output
# Filter the audio to isolate each channel first
for ch_name, f_mark, f_space, t_start, t_end in [
    ("V.21 ch1 (calling)", 980, 1180, 5.5, 8.5),
    ("V.21 ch2 (answering)", 1650, 1850, 7.0, 8.5),
    ("V.21 ch1 (post-ANS)", 980, 1180, 10.3, 12.5),
    ("V.21 ch2 (post-ANS)", 1650, 1850, 10.3, 12.5),
]:
    seg = extract(t_start, t_end)
    # Bandpass filter to isolate the channel
    filtered = bandpass(seg, f_mark - 150, f_space + 150, rate)
    save_wav(f'v21_{ch_name.replace(" ", "_").replace("(","").replace(")","")}.wav', filtered)

    # Try minimodem
    try:
        result = subprocess.run(
            ['minimodem', '--rx', '300', '--mark', str(f_mark), '--space', str(f_space),
             '-f', f'v21_{ch_name.replace(" ", "_").replace("(","").replace(")","")}.wav',
             '--rx-one', '--binary-raw'],
            capture_output=True, timeout=10
        )
        raw_bytes = result.stdout
        if raw_bytes:
            hex_str = ' '.join(f'{b:02x}' for b in raw_bytes[:80])
            ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in raw_bytes[:80])
            print(f"\n  {ch_name}:")
            print(f"    Hex: {hex_str}")
            print(f"    ASCII: {ascii_str}")

            # Check for HDLC flag (0x7E)
            if b'\x7e' in raw_bytes:
                print(f"    >> HDLC flag (0x7E) detected - T.30/V.8 protocol framing")
                # Find all HDLC frames
                frames = []
                i = 0
                while i < len(raw_bytes):
                    if raw_bytes[i] == 0x7e:
                        # Find end of frame
                        j = i + 1
                        while j < len(raw_bytes) and raw_bytes[j] == 0x7e:
                            j += 1  # skip multiple flags
                        frame_start = j
                        while j < len(raw_bytes) and raw_bytes[j] != 0x7e:
                            j += 1
                        if j > frame_start:
                            frame = raw_bytes[frame_start:j]
                            frames.append(frame)
                        i = j
                    else:
                        i += 1
                for fi, frame in enumerate(frames):
                    hex_f = ' '.join(f'{b:02x}' for b in frame[:40])
                    print(f"    Frame {fi}: {hex_f}")
        else:
            print(f"\n  {ch_name}: No data decoded")
    except Exception as e:
        print(f"\n  {ch_name}: Error: {e}")

# ================================================================
# Also try custom FSK demodulator for V.21
# ================================================================
print("\n" + "=" * 70)
print("7. CUSTOM FSK DEMODULATION")
print("=" * 70)

def fsk_demod_goertzel(samples, sr, f_mark, f_space, baud):
    """FSK demodulation using Goertzel energy comparison."""
    samples_per_bit = sr / baud
    n_bits = int(len(samples) / samples_per_bit)
    bits = []

    # Window size for Goertzel (about 1 bit period)
    win = int(samples_per_bit)

    for i in range(n_bits):
        center = int((i + 0.5) * samples_per_bit)
        start = max(0, center - win // 2)
        end = min(len(samples), center + win // 2)
        seg = samples[start:end]

        if len(seg) < 10:
            continue

        mark_power = goertzel_mag(seg, f_mark, sr)
        space_power = goertzel_mag(seg, f_space, sr)

        # Mark = 1, Space = 0
        bits.append(1 if mark_power > space_power else 0)

    return bits

def bits_to_uart_bytes(bits):
    """Convert bit stream to bytes assuming 8N1 UART framing."""
    bytes_out = []
    i = 0
    while i < len(bits) - 10:
        if bits[i] == 0:  # Start bit
            byte_val = 0
            valid = True
            for b in range(8):
                if i + 1 + b < len(bits):
                    byte_val |= (bits[i + 1 + b] << b)
                else:
                    valid = False
            if valid and i + 9 < len(bits) and bits[i + 9] == 1:  # Stop bit
                bytes_out.append(byte_val)
                i += 10
                continue
        i += 1
    return bytes_out

def find_hdlc_frames(byte_stream):
    """Find HDLC frames (flag=0x7E) in byte stream."""
    frames = []
    in_frame = False
    current_frame = []

    for b in byte_stream:
        if b == 0x7E:
            if in_frame and current_frame:
                frames.append(bytes(current_frame))
                current_frame = []
            in_frame = True
        elif in_frame:
            current_frame.append(b)

    if current_frame:
        frames.append(bytes(current_frame))

    return frames

for ch_name, f_mark, f_space, t_start, t_end in [
    ("V.21 ch1 (6.4-7.1s)", 980, 1180, 6.4, 7.1),
    ("V.21 ch2 (7.3-8.0s)", 1650, 1850, 7.3, 8.0),
    ("V.21 ch1 (8.0-8.3s)", 980, 1180, 8.0, 8.35),
    ("V.21 ch1+ANS (10.4-11.4s)", 980, 1180, 10.4, 11.4),
    ("V.21 ch2 (11.4-12.5s)", 1650, 1850, 11.4, 12.5),
]:
    seg = extract(t_start, t_end)
    filtered = bandpass(seg, f_mark - 100, f_space + 100, rate)

    bits = fsk_demod_goertzel(filtered, rate, f_mark, f_space, 300)
    decoded_bytes = bits_to_uart_bytes(bits)

    bit_str = ''.join(str(b) for b in bits[:120])

    print(f"\n  {ch_name} ({f_mark}/{f_space} Hz):")
    print(f"    Bits ({len(bits)}): {bit_str}...")

    if decoded_bytes:
        hex_str = ' '.join(f'{b:02x}' for b in decoded_bytes[:40])
        ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in decoded_bytes[:40])
        print(f"    Bytes: {hex_str}")
        print(f"    ASCII: {ascii_str}")

        # Look for HDLC frames
        frames = find_hdlc_frames(decoded_bytes)
        if frames:
            print(f"    HDLC frames found: {len(frames)}")
            for fi, frame in enumerate(frames):
                hex_f = ' '.join(f'{b:02x}' for b in frame)
                print(f"      Frame {fi}: {hex_f}")
    else:
        print(f"    No UART bytes decoded")

# ================================================================
# SUMMARY
# ================================================================
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"""
  Signal Type: V.34 Modem Call

  1. DIAL TONE: 350 Hz + 440 Hz (North American standard)
     Duration: ~0.7s, indicates line is available

  2. DTMF SEQUENCE: {sequence}
     {'Phone: ' + sequence[0] + '-' + sequence[1:4] + '-' + sequence[4:7] + '-' + sequence[7:] if len(sequence) >= 11 else 'Dialed number: ' + sequence}

  3. MODEM SYNC PHASES:
     a) V.8 negotiation (5.5-6.2s): Call indicator + menu exchange
        - CI tones: 1360 + 1980 Hz
        - CM/JM tones: 1520 + 2200 Hz
     b) V.21 FSK control (6.4-8.3s): 300 baud HDLC capability exchange
        - Channel 1: 980/1180 Hz (calling modem)
        - Channel 2: 1650/1850 Hz (answering modem)
     c) Answer tone (9.2-10.4s): 2100 Hz (ANSam)
     d) V.21 INFO exchange (10.4-12.5s): Modem parameters
     e) V.34 Line Probing (13.2-13.9s): 150 Hz harmonic comb
""")

if usable:
    print(f"  4. USABLE FREQUENCIES (from line probing):")
    print(f"     Range: {low_edge} Hz - {high_edge} Hz")
    print(f"     Bandwidth: {high_edge - low_edge} Hz")
    print(f"     Frequencies with good/excellent response:")
    good_freqs = [f for f, m in probe_results if m/max_mag > 0.4]
    print(f"     {', '.join(f'{f}Hz' for f in good_freqs)}")

if peaks2:
    print(f"""
  5. CENTER/CARRIER FREQUENCY: ~{main_carrier:.0f} Hz
     Closest V.34 standard: {best_match} Hz ({carrier_options[best_match]})
     Data spectral centroid: {centroid:.0f} Hz
""")

print(f"  6. DATA TRANSMISSION (14.2-25.9s):")
print(f"     Modulation: V.34 QAM (broadband)")
print(f"     Duration: ~11.7s of data")
