# V.34 Modem Call Audio Decode

Analysis and decode of `audio.mp3`, which contains a complete V.34 modem call captured as audio.

## Signal Structure

The audio file contains three distinct sections:

1. **Line Available (Dial Tone)** — 350 Hz + 440 Hz North American standard
2. **DTMF Dialing** — Phone number dialed digit by digit
3. **V.34 Modem Handshake & Data** — Full V.8/V.34 negotiation and data transfer

## Process

The decode was performed using Python (NumPy, SciPy) and minimodem:

1. **MP3 → WAV conversion** using ffmpeg (mono, 44100 Hz)
2. **Dial tone identification** via FFT peak detection (350 + 440 Hz)
3. **DTMF decoding** using the Goertzel algorithm with 20ms windows and 5ms steps, detecting row (697/770/852/941 Hz) and column (1209/1336/1477/1633 Hz) frequency pairs
4. **Modem signal segmentation** by RMS energy envelope to identify silence boundaries and signal phases
5. **Time-frequency analysis** with 50ms Hanning-windowed FFTs at 25ms steps to map each phase of the modem handshake
6. **V.21 FSK demodulation** (300 baud, channels at 980/1180 Hz and 1650/1850 Hz) using Hilbert transform instantaneous frequency estimation, with HDLC flag detection and frame extraction
7. **V.34 L1 line probing analysis** by measuring received amplitude at each 150 Hz interval from 150-3750 Hz
8. **Carrier frequency identification** from the S/S-bar training signal FFT
9. **ANSam detection** by envelope analysis showing 15 Hz AM modulation on the 2100 Hz answer tone

## Tools Used

- `ffmpeg` — audio format conversion
- `python3` with `numpy`, `scipy` — signal processing (FFT, Goertzel, Hilbert transform, bandpass filtering)
- `minimodem` — FSK demodulation verification
- Custom Goertzel-based DTMF detector
- Custom Hilbert-transform FSK demodulator with HDLC frame parser

## Output Files

- [`DECODE.md`](DECODE.md) — Full technical decode of every signal phase
- [`SUMMARY.md`](SUMMARY.md) — Tweetable summary of the exchange
- `audio.mp3` — Original audio file
- `*.py` — Analysis scripts used during the decode process

## Limitations

The audio is MP3-compressed, which introduces artifacts in the 300-baud V.21 FSK demodulation. The HDLC frames in the INFO exchange were partially decoded but have bit errors that prevent reliable parsing of V.34 capability fields (supported data rates, vendor identification via NSF frames). The V.34 QAM broadband data payload cannot be demodulated from compressed audio without a full software modem implementation.
