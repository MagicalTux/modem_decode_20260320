#!/usr/bin/env python3
"""
Properly decode V.21 HDLC frames from the modem handshake.
V.34 INFO sequences carry modem capabilities.
Also analyze V.8 CM/JM signals.
"""

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, hilbert
import subprocess

rate, data = wavfile.read('audio.wav')
data = data.astype(np.float64) / np.max(np.abs(data))

def bandpass(data, low, high, sr, order=5):
    sos = butter(order, [low, high], btype='band', fs=sr, output='sos')
    return sosfilt(sos, data)

def extract(t_start, t_end):
    return data[int(t_start*rate):int(t_end*rate)]

def save_wav(filename, samples, sr=44100):
    samples_16 = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    wavfile.write(filename, sr, samples_16)

# ================================================================
# FSK demodulation using instantaneous frequency (better method)
# ================================================================
def fsk_demod_inst_freq(samples, sr, f_mark, f_space, baud):
    """FSK demodulation using instantaneous frequency from Hilbert transform."""
    center = (f_mark + f_space) / 2
    bw = abs(f_space - f_mark) * 2.5

    # Bandpass filter
    filtered = bandpass(samples, center - bw/2, center + bw/2, sr, order=4)

    # Analytic signal
    analytic = hilbert(filtered)
    inst_phase = np.unwrap(np.angle(analytic))

    # Instantaneous frequency
    inst_freq = np.diff(inst_phase) * sr / (2 * np.pi)

    # Low-pass filter the frequency estimate
    smooth_n = max(1, int(sr / baud / 3))
    kernel = np.ones(smooth_n) / smooth_n
    inst_freq = np.convolve(inst_freq, kernel, mode='same')

    # Sample at bit centers
    samples_per_bit = sr / baud
    n_bits = int(len(inst_freq) / samples_per_bit)

    bits = []
    confidences = []

    for i in range(n_bits):
        center_sample = int((i + 0.5) * samples_per_bit)
        # Average over middle portion of bit
        quarter = int(samples_per_bit * 0.2)
        s = max(0, center_sample - quarter)
        e = min(len(inst_freq), center_sample + quarter)

        if e > s:
            avg_freq = np.mean(inst_freq[s:e])
            threshold = (f_mark + f_space) / 2

            # In V.21: mark (1) = lower freq, space (0) = higher freq
            if f_mark < f_space:
                bit = 1 if avg_freq < threshold else 0
            else:
                bit = 0 if avg_freq < threshold else 1

            confidence = abs(avg_freq - threshold) / (abs(f_space - f_mark) / 2)
            bits.append(bit)
            confidences.append(min(confidence, 2.0))

    return bits, confidences

# ================================================================
# HDLC processing
# ================================================================
def hdlc_unstuff(bits):
    """Remove bit stuffing from HDLC bit stream (remove 0 after five 1s)."""
    result = []
    consecutive_ones = 0
    for bit in bits:
        if consecutive_ones == 5:
            if bit == 0:
                # Stuffed bit, skip it
                consecutive_ones = 0
                continue
            else:
                # Six ones = flag or abort
                consecutive_ones += 1
                result.append(bit)
                continue
        result.append(bit)
        if bit == 1:
            consecutive_ones += 1
        else:
            consecutive_ones = 0
    return result

def find_hdlc_frames(bits):
    """Find HDLC frames delimited by 0x7E flags (01111110)."""
    flag = [0, 1, 1, 1, 1, 1, 1, 0]
    frames = []

    # Find all flag positions
    flag_positions = []
    for i in range(len(bits) - 7):
        if bits[i:i+8] == flag:
            flag_positions.append(i)

    # Extract frames between consecutive flags
    for idx in range(len(flag_positions) - 1):
        start = flag_positions[idx] + 8
        end = flag_positions[idx + 1]
        if end - start >= 16:  # At least 2 bytes
            frame_bits = bits[start:end]
            # Unstuff
            unstuffed = hdlc_unstuff(frame_bits)
            # Convert to bytes
            frame_bytes = []
            for j in range(0, len(unstuffed) - 7, 8):
                byte_val = 0
                for b in range(8):
                    if j + b < len(unstuffed):
                        byte_val |= (unstuffed[j + b] << b)  # LSB first
                frame_bytes.append(byte_val)
            if frame_bytes:
                frames.append(bytes(frame_bytes))

    return frames, flag_positions

def bits_to_bytes_lsb(bits):
    """Convert bit stream to bytes, LSB first."""
    result = []
    for i in range(0, len(bits) - 7, 8):
        byte_val = 0
        for b in range(8):
            byte_val |= (bits[i + b] << b)
        result.append(byte_val)
    return bytes(result)

# ================================================================
# Decode V.34 INFO fields
# ================================================================
def parse_v34_info(frame_bytes, direction="unknown"):
    """Parse V.34 INFO0/INFOc/INFOa fields."""
    print(f"    Parsing V.34 INFO ({direction}):")

    if len(frame_bytes) < 3:
        print(f"    Frame too short ({len(frame_bytes)} bytes)")
        return

    # V.34 INFO0 format (from answering modem):
    # Byte 0: Address (usually 0xFF for broadcast)
    # Byte 1: Control (usually 0x03 for UI)
    # Remaining: INFO fields

    addr = frame_bytes[0]
    ctrl = frame_bytes[1] if len(frame_bytes) > 1 else 0

    print(f"      Address: 0x{addr:02X}")
    print(f"      Control: 0x{ctrl:02X}", end="")
    if ctrl == 0x03:
        print(" (UI - Unnumbered Information)")
    elif ctrl == 0x13:
        print(" (UI with P/F=1)")
    else:
        print()

    if len(frame_bytes) > 2:
        info = frame_bytes[2:]
        # The info field contains capability bits
        # V.34 INFO0 bit fields (ITU-T V.34 Table 2):
        info_bits = []
        for byte in info:
            for b in range(8):
                info_bits.append((byte >> b) & 1)

        print(f"      Info field ({len(info)} bytes): {' '.join(f'{b:02x}' for b in info)}")
        print(f"      Info bits: {''.join(str(b) for b in info_bits[:64])}")

        # Try to parse known fields
        if len(info_bits) >= 32:
            # Symbol rate capabilities (bits vary by INFO type)
            # Common V.34 data rates
            rates = {0: "2400", 1: "4800", 2: "7200", 3: "9600",
                     4: "12000", 5: "14400", 6: "16800", 7: "19200",
                     8: "21600", 9: "24000", 10: "26400", 11: "28800",
                     12: "31200", 13: "33600"}

            print(f"      (Raw capability bits - structure depends on INFO type)")

# ================================================================
# Main decoding
# ================================================================
print("=" * 70)
print("V.21 HDLC FRAME ANALYSIS")
print("=" * 70)

# Decode each V.21 section with improved FSK
sections = [
    ("Calling modem (V.21 ch1)", 980, 1180, 6.30, 7.20, "calling"),
    ("Answering modem (V.21 ch2)", 1650, 1850, 7.20, 8.10, "answering"),
    ("Calling cont (V.21 ch1)", 980, 1180, 7.95, 8.40, "calling_cont"),
    ("Post-ANS calling (V.21 ch1)", 980, 1180, 10.30, 11.45, "post_ans_calling"),
    ("Post-ANS answer (V.21 ch2)", 1650, 1850, 11.30, 12.55, "post_ans_answering"),
    ("Full calling ch1", 980, 1180, 6.30, 8.40, "full_calling"),
    ("Full post-ANS ch1", 980, 1180, 10.30, 12.55, "full_post_ch1"),
    ("Full post-ANS ch2", 1650, 1850, 10.30, 12.55, "full_post_ch2"),
]

all_frames = {}

for name, f_mark, f_space, t_start, t_end, label in sections:
    seg = extract(t_start, t_end)

    bits, conf = fsk_demod_inst_freq(seg, rate, f_mark, f_space, 300)

    # Show bit stream
    bit_str = ''.join(str(b) for b in bits)
    avg_conf = np.mean(conf) if conf else 0

    print(f"\n{'='*60}")
    print(f"  {name} ({t_start:.2f}s - {t_end:.2f}s)")
    print(f"  {f_mark}/{f_space} Hz, 300 baud, {len(bits)} bits")
    print(f"  Average demod confidence: {avg_conf:.2f}")
    print(f"  Bits: {bit_str[:160]}...")

    # Find HDLC frames
    frames, flag_pos = find_hdlc_frames(bits)

    if flag_pos:
        print(f"\n  HDLC flags found at bit positions: {flag_pos}")

    if frames:
        print(f"  HDLC frames found: {len(frames)}")
        for fi, frame in enumerate(frames):
            hex_str = ' '.join(f'{b:02x}' for b in frame)
            ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in frame)
            print(f"\n    Frame {fi} ({len(frame)} bytes):")
            print(f"      Hex: {hex_str}")
            print(f"      ASCII: {ascii_str}")

            # Try to identify frame type
            if len(frame) >= 2:
                if frame[0] == 0xFF and frame[1] == 0x03:
                    print(f"      Type: HDLC UI frame (broadcast)")
                    if len(frame) > 2:
                        parse_v34_info(frame, label)
                elif frame[0] == 0xFF and frame[1] == 0x13:
                    print(f"      Type: HDLC UI frame (P/F=1)")
                    if len(frame) > 2:
                        parse_v34_info(frame, label)

                # Check for T.30 fax frames
                if len(frame) >= 3:
                    fcf = frame[2] if len(frame) > 2 else 0
                    t30_frames = {
                        0x01: "DIS (Digital Identification Signal)",
                        0x41: "DCS (Digital Command Signal)",
                        0x21: "CFR (Confirmation to Receive)",
                        0x04: "CSI (Called Subscriber Identification)",
                        0x44: "TSI (Transmitting Subscriber Identification)",
                        0x05: "NSF (Non-Standard Facilities)",
                        0x45: "NSS (Non-Standard Setup)",
                        0x85: "NSC (Non-Standard Command)",
                        0x71: "EOP (End of Procedure)",
                        0x31: "MCF (Message Confirmation)",
                        0x5F: "DCN (Disconnect)",
                    }
                    if fcf in t30_frames:
                        print(f"      T.30 FCF: 0x{fcf:02X} = {t30_frames[fcf]}")

            all_frames[f"{label}_{fi}"] = frame
    else:
        print(f"  No complete HDLC frames found")

        # Try raw byte interpretation
        raw_bytes = bits_to_bytes_lsb(bits)
        hex_str = ' '.join(f'{b:02x}' for b in raw_bytes[:60])
        ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in raw_bytes[:60])
        print(f"  Raw bytes: {hex_str}")
        print(f"  ASCII: {ascii_str}")

        # Look for any recognizable patterns
        # Check for 0xFF (HDLC broadcast address) or 0x7E (flags)
        for i, b in enumerate(raw_bytes):
            if b == 0x7E:
                context = raw_bytes[max(0,i-2):min(len(raw_bytes),i+10)]
                hex_c = ' '.join(f'{x:02x}' for x in context)
                print(f"  Flag 0x7E at byte {i}: {hex_c}")
            elif b == 0xFF and i+1 < len(raw_bytes) and raw_bytes[i+1] in (0x03, 0x13):
                context = raw_bytes[i:min(len(raw_bytes),i+20)]
                hex_c = ' '.join(f'{x:02x}' for x in context)
                print(f"  HDLC header at byte {i}: {hex_c}")

# ================================================================
# Also try minimodem with binary output and analyze
# ================================================================
print("\n" + "=" * 70)
print("MINIMODEM BINARY DECODE")
print("=" * 70)

for name, f_mark, f_space, t_start, t_end in [
    ("calling_ch1", 980, 1180, 6.3, 7.2),
    ("answering_ch2", 1650, 1850, 7.2, 8.1),
    ("post_ans_ch1", 980, 1180, 10.3, 11.5),
    ("post_ans_ch2", 1650, 1850, 11.3, 12.5),
    ("full_pre_ans", 980, 1180, 6.3, 8.4),
    ("full_post_ans_both", 980, 1180, 10.3, 12.5),
]:
    seg = extract(t_start, t_end)
    filtered = bandpass(seg, f_mark - 200, f_space + 200, rate, order=4)
    save_wav(f'mm_{name}.wav', filtered)

    try:
        result = subprocess.run(
            ['minimodem', '--rx', '300', '--mark', str(f_mark), '--space', str(f_space),
             '-f', f'mm_{name}.wav', '--binary-raw'],
            capture_output=True, timeout=10
        )
        raw = result.stdout
        if raw:
            hex_str = ' '.join(f'{b:02x}' for b in raw[:80])
            print(f"\n  {name}: {len(raw)} bytes")
            print(f"    Hex: {hex_str}")

            # Look for HDLC patterns
            for i in range(len(raw)):
                if raw[i] == 0x7E:
                    end = min(len(raw), i+20)
                    context = ' '.join(f'{b:02x}' for b in raw[i:end])
                    print(f"    HDLC flag at [{i}]: {context}")
                if raw[i] == 0xFF and i+1 < len(raw) and raw[i+1] in (0x03, 0x13):
                    end = min(len(raw), i+20)
                    context = ' '.join(f'{b:02x}' for b in raw[i:end])
                    print(f"    HDLC header at [{i}]: {context}")

            # Check for any ASCII strings
            ascii_runs = []
            run = ""
            for b in raw:
                if 32 <= b < 127:
                    run += chr(b)
                else:
                    if len(run) >= 3:
                        ascii_runs.append(run)
                    run = ""
            if len(run) >= 3:
                ascii_runs.append(run)
            if ascii_runs:
                print(f"    ASCII strings: {ascii_runs}")
        else:
            print(f"\n  {name}: no data")
    except Exception as e:
        print(f"\n  {name}: error: {e}")

# ================================================================
# Analyze V.8 CM/JM more carefully
# ================================================================
print("\n" + "=" * 70)
print("V.8 SIGNAL IDENTIFICATION")
print("=" * 70)

# V.8 Call Function (CF) frequencies:
# Each protocol has an assigned frequency for the CM/JM signal
v8_cf_freqs = {
    1122: "V.21/V.23 (low-speed data/fax)",
    1306: "V.23 (1200/75 baud)",
    1530: "V.26bis/V.26ter",
    1714: "V.32/V.32bis",
    1897: "V.34 (high-speed)",
    2085: "V.90/V.92 (56k)",
}

print("\n  V.8 CI signal (5.45-5.70s): 1364 Hz + 1988 Hz")
print("    These tones identify the calling modem's initial capability advertisement")

# Check which CF frequencies are closest
for tone in [1364, 1988]:
    closest = min(v8_cf_freqs.keys(), key=lambda x: abs(x - tone))
    print(f"    {tone} Hz → closest CF: {closest} Hz = {v8_cf_freqs[closest]}")

print(f"\n  V.8 CM signal (5.85-6.23s): 1520 Hz + 2211 Hz")
for tone in [1520, 2211]:
    closest = min(v8_cf_freqs.keys(), key=lambda x: abs(x - tone))
    print(f"    {tone} Hz → closest CF: {closest} Hz = {v8_cf_freqs[closest]}")

# The dual tones suggest the modem supports multiple protocols
print("\n  Interpretation:")
print("    The calling modem advertises support for:")
ci_matches = []
cm_matches = []
for tone in [1364, 1988]:
    closest = min(v8_cf_freqs.keys(), key=lambda x: abs(x - tone))
    ci_matches.append(v8_cf_freqs[closest])
for tone in [1520, 2211]:
    closest = min(v8_cf_freqs.keys(), key=lambda x: abs(x - tone))
    cm_matches.append(v8_cf_freqs[closest])

for m in set(ci_matches + cm_matches):
    print(f"      - {m}")

# ================================================================
# Check the 1520+2200 Hz signal more carefully - could be V.8 bis
# or could be CNG + something
# ================================================================
print("\n" + "=" * 70)
print("SIGNAL AT 1520 + 2200 Hz - DETAILED")
print("=" * 70)

seg = extract(5.85, 6.20)
# Check if this is modulated or pure tones
# If it's pure dual tone, it's a signaling indicator
# If it's modulated, it carries data

# Check amplitude envelope for modulation
analytic = hilbert(seg)
envelope = np.abs(analytic)
env_std = np.std(envelope) / np.mean(envelope) if np.mean(envelope) > 0 else 0
print(f"\n  Envelope coefficient of variation: {env_std:.3f}")
if env_std < 0.15:
    print("  → Steady amplitude = pure dual tone (signaling)")
else:
    print("  → Modulated amplitude = data-carrying signal")

# V.8 ANSam detection (already found 15Hz AM on 2100Hz)
# The 1520+2200 could be the V.8 CM signal modulated with protocol info
# V.8 CM uses V.21 ch2 modulation (1650/1850 Hz) - not matching
# OR it could be two separate tonal segments

# Check time evolution
for t in np.arange(5.80, 6.30, 0.05):
    s = extract(t, t+0.05)
    if np.sqrt(np.mean(s**2)) > 0.01:
        fft = np.fft.rfft(s * np.hanning(len(s)))
        freqs = np.fft.rfftfreq(len(s), 1/rate)
        mag = np.abs(fft)
        peaks = []
        for i in range(5, len(mag)-5):
            if mag[i] > np.max(mag)*0.2 and mag[i] > mag[i-1] and mag[i] > mag[i+1]:
                peaks.append(freqs[i])
        print(f"  t={t:.2f}s: {', '.join(f'{f:.0f}Hz' for f in sorted(peaks)[:5])}")

# ================================================================
# Special: Check if the 1880 Hz tone maps to anything
# ================================================================
print("\n" + "=" * 70)
print("TONE IDENTIFICATION SUMMARY")
print("=" * 70)

tones = [
    (1364, 1988, "5.45-5.70s", "CI"),
    (400, None, "5.72-5.83s", "Brief tone"),
    (1520, 2211, "5.85-6.23s", "CM/JM"),
    (1880, None, "6.25-6.40s", "Preamble"),
    (2087, None, "9.22-10.40s", "ANSam"),
    (1814, 3400, "14.10-14.18s", "S signal"),
]

print("\n  Known modem signaling tones:")
print(f"  {'Time':15s}  {'Tones':20s}  {'ID':8s}  {'Meaning'}")
print(f"  {'-'*15}  {'-'*20}  {'-'*8}  {'-'*40}")

for t1, t2, time_range, sig_id in tones:
    tone_str = f"{t1} Hz" + (f" + {t2} Hz" if t2 else "")
    meanings = {
        "CI": "V.8 Call Indicator",
        "Brief tone": "Possibly V.25 CT (calling tone) or ringback",
        "CM/JM": "V.8 Call/Joint Menu (protocol negotiation)",
        "Preamble": "V.21 ch2 mark freq (preamble)",
        "ANSam": "V.25 Answer + 15Hz AM (V.8 mode)",
        "S signal": "V.34 carrier training (1800Hz carrier)",
    }
    print(f"  {time_range:15s}  {tone_str:20s}  {sig_id:8s}  {meanings.get(sig_id, '')}")

# ================================================================
# Can we identify the modem?
# ================================================================
print("\n" + "=" * 70)
print("MODEM IDENTIFICATION CLUES")
print("=" * 70)

print("""
  From the handshake signals, we can determine:

  1. PROTOCOL: V.34 modem (confirmed by V.8 negotiation + L1 probing +
     QAM broadband data)

  2. V.8 CAPABLE: Yes (ANSam with 15 Hz AM modulation detected)
     → Modem supports ITU-T V.8 capability exchange

  3. CALLING MODEM CAPABILITIES (from V.8 CI/CM tones):
     - Closest CF matches suggest V.26bis/ter and V.90/V.92 support
     - Using V.34 for this connection

  4. CARRIER: ~1800 Hz symmetric (V.34 standard)
     → Both upstream and downstream share same carrier (echo-cancelled)

  5. LINE QUALITY (from L1 probing):
     - Usable bandwidth: 150-3150 Hz (~3000 Hz)
     - Best response: 150-750 Hz
     - Good response extends to ~2700 Hz
     → Sufficient for V.34 at moderate data rates

  6. DATA CHARACTERISTICS:
     - Phase 1 data centroid: ~1614 Hz → lower symbol rate initially
     - Phase 2 data centroid: ~1840 Hz → rate renegotiation to higher rate
     - Power increase after retrain at ~20.8s
     → Adaptive rate modem (typical V.34 behavior)

  7. TIMING:
     - V.8 negotiation: ~1s
     - V.21 HDLC exchange: ~2s
     - Answer tone: ~1.2s
     - INFO exchange: ~2s
     - Line probing: ~1.3s
     - Training: ~2.3s
     - Total handshake: ~9s (typical for V.34)

  CONCLUSION:
  This is a standard V.34 modem call. The handshake timing and signal
  characteristics are consistent with ITU-T V.34 compliant modems.
  The specific manufacturer cannot be determined from the handshake
  alone without successfully decoding the NSF (Non-Standard Facilities)
  frames, which would carry vendor-specific identification.
""")
