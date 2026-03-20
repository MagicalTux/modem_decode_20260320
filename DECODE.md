# Full Signal Decode: audio.mp3

## 1. Line Available (Dial Tone) — 0.35s to 1.05s

- **Frequencies**: 350 Hz + 440 Hz
- **Type**: North American standard dial tone
- **Meaning**: PSTN line is off-hook and ready for dialing

## 2. DTMF Dialing Sequence — 1.09s to 3.24s

| Time | Duration | Digit | Frequencies |
|------|----------|-------|-------------|
| 1.094s | 125ms | **1** | 697 + 1209 Hz |
| 1.294s | 130ms | **5** | 770 + 1336 Hz |
| 1.498s | 125ms | **7** | 852 + 1209 Hz |
| 1.698s | 130ms | **0** | 941 + 1336 Hz |
| 1.898s | 130ms | **2** | 697 + 1336 Hz |
| 2.102s | 130ms | **3** | 697 + 1477 Hz |
| 2.302s | 130ms | **4** | 770 + 1209 Hz |
| 2.501s | 130ms | **0** | 941 + 1336 Hz |
| 2.701s | 130ms | **0** | 941 + 1336 Hz |
| 2.905s | 125ms | **0** | 941 + 1336 Hz |
| 3.105s | 130ms | **3** | 697 + 1477 Hz |

**Dialed number: 1-570-234-0003**

## 3. Modem Synchronization Sequence — 5.45s to 14.2s

### Phase Map

| Time | Phase | Description |
|------|-------|-------------|
| 3.30–5.40s | Post-dial silence | Ring/wait (~2.1s) |
| 5.45–5.70s | **V.8 CI** | Call Indicator: 1364 + 1988 Hz (center: 1676 Hz) |
| 5.72–5.83s | **V.8 Te1** | 400 Hz tone (confirms V.8 capability) |
| 5.85–6.23s | **V.8 CM/JM** | Call Menu: 1520 + 2211 Hz (center: 1866 Hz, separation: 691 Hz) |
| 6.25–6.40s | Preamble | 1880 Hz tone (V.21 ch2 mark preamble) |
| 6.40–7.15s | **V.21 ch1 FSK** | 300 baud HDLC data (mark=980 Hz, space=1180 Hz) — calling modem |
| 7.15–7.27s | Guard interval | Turnaround pause |
| 7.28–8.05s | **V.21 ch2 FSK** | 300 baud HDLC data (mark=1650 Hz, space=1850 Hz) — answering modem |
| 8.05–8.35s | **V.21 ch1 cont** | Additional ch1 FSK data |
| 8.35–9.22s | Silence | Turnaround delay (0.87s) |
| 9.22–10.40s | **ANSam** | Answer tone: 2087 Hz (~2100 Hz) with **14.5 Hz AM modulation** (V.8 compatible) |
| 10.40–11.38s | **V.21 ch1 + ANS** | FSK INFO data overlaid on answer tone carrier |
| 11.38–12.48s | **V.21 ch1+ch2** | Both channels: INFO0/INFOc/INFOa parameter exchange |
| 12.55–13.85s | **V.34 L1 Line Probing** | 150 Hz harmonic comb — tests usable bandwidth |
| 13.90–14.10s | Post-probe transition | Tones |
| 14.10–14.20s | **S/S-bar signal** | Training carrier at **1814 Hz** (+ 3400 Hz harmonic) |
| 14.20–16.50s | **Equalizer training** | QAM training sequence |
| 16.50–20.80s | **V.34 Data** | Broadband QAM data (centroid ~1614 Hz) |
| 20.80–23.20s | **Retrain/Rate change** | Rate renegotiation (tones at 427, 940, 1880 Hz) |
| 23.20–25.90s | **V.34 Data (high power)** | Resumed data (centroid ~1840 Hz, higher amplitude) |

## 4. V.34 Line Probing — Usable Frequency Map

The L1 probing signal tests the line at every 150 Hz interval. The received amplitude reveals the channel's frequency response:

```
  Freq    Response   Quality
  150Hz    64%       GOOD      #########################
  300Hz    68%       GOOD      ###########################
  450Hz    70%       EXCELLENT ############################
  600Hz    71%       EXCELLENT ############################
  750Hz    64%       GOOD      #########################
  900Hz    19%       FAIR      #######
 1050Hz    62%       GOOD      ########################
 1200Hz    61%       GOOD      ########################
 1350Hz    59%       GOOD      #######################
 1500Hz    55%       GOOD      #####################
 1650Hz    53%       GOOD      #####################
 1800Hz    49%       GOOD      ###################
 1950Hz    52%       GOOD      ####################
 2100Hz    50%       GOOD      ###################
 2250Hz    41%       GOOD      ################
 2400Hz   100%       EXCELLENT ########################################
 2550Hz    55%       GOOD      #####################
 2700Hz    49%       GOOD      ###################
 2850Hz    38%       FAIR      ###############
 3000Hz    35%       FAIR      #############
 3150Hz    22%       FAIR      ########
 3300Hz    10%       WEAK      ###
 3450Hz    12%       WEAK      ####
 3600Hz     7%       WEAK      ##
```

- **Usable bandwidth**: 150 Hz — 3150 Hz (**3000 Hz**)
- **Good response band**: 150 Hz — 2700 Hz
- **Notable**: 900 Hz notch (19%), 2400 Hz resonance peak (100%)

## 5. Center / Carrier Frequency

- **Selected V.34 carrier**: **~1800 Hz** (detected at 1814 Hz in S signal)
- Closest V.34 standard: **1800 Hz symmetric carrier**
- 2nd harmonic visible at 3400 Hz
- Data spectral centroid: 1614–1840 Hz (varies by phase)

## 6. V.21 HDLC Control Data

One clean HDLC frame decoded from the answering modem (V.21 ch2, 7.20–8.10s):

```
11 c9 80 80 80 09 b5 02 00 94 81 83 02 47 85 fe ef
```

HDLC UI frame headers (`ff 03`) found in post-ANS INFO exchange on both channels, confirming V.34 INFO sequences. Full field parsing limited by MP3 compression artifacts in the 300-baud FSK demodulation.

## 7. Modem Identification

| Property | Value |
|----------|-------|
| Protocol | V.34 |
| V.8 capable | Yes (ANSam with 15 Hz AM) |
| Carrier | ~1800 Hz symmetric |
| Usable BW | 150–3150 Hz (~3000 Hz) |
| Handshake time | ~9s |
| Data duration | ~11.7s |
| Adaptive rate | Yes (retrain + power change at ~20.8s) |
| Manufacturer | Unknown (NSF frames not cleanly decoded) |
