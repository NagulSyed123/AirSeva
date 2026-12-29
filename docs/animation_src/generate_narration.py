#!/usr/bin/env python3
"""
AirSeva — Professional Narration, Original Ambient Underscore & Synchronized SRT Generator.

Uses macOS native Indian-English speech synthesis (`say -v Rishi` / `Aman`, en_IN),
strictly separates display subtitle text (scientific notation) from spoken text
(exact phonetic pronunciations), synthesizes subtle original ambient pad music in NumPy/SciPy,
and outputs:
  - <out_dir>/airseva_narration_mix.wav   (48 kHz stereo PCM mixed master)
  - <out_dir>/airseva_narration.srt       (frame-accurate synchronized subtitles)
  - <out_dir>/narration_timeline.json     (exact start/end timestamps per scene for video renderer)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48_000

# 12 crisp keynote segments targeting ~82–88 seconds (60–90s LinkedIn/GitHub spec)
SEGMENTS = [
    {
        "id": "s01_hook",
        "title": "The Environmental Challenge",
        "display": "Air quality shifts fast across India. Today's AQI alone can't plan tomorrow.",
        "spoken": "Air quality shifts fast across India. Today's A Q I alone can't plan tomorrow.",
        "pad_after": 0.35,
    },
    {
        "id": "s02_mission",
        "title": "Introducing AirSeva",
        "display": "AirSeva forecasts next-day AQI and turns atmospheric risk into daily guidance.",
        "spoken": "Air Say-va forecasts next day A Q I and turns atmospheric risk into daily guidance.",
        "pad_after": 0.30,
    },
    {
        "id": "s03_sources",
        "title": "Multi-Source Atmospheric Data",
        "display": "Live CPCB, CAMS, weather, FIRMS, and SILAM join offline XKDR and ERA5 archives.",
        "spoken": "Live C P C B, Cams, weather, Firms, and Sye-lam join offline X K D R and E R A five archives.",
        "pad_after": 0.30,
    },
    {
        "id": "s04_architecture",
        "title": "Leakage-Safe Architecture",
        "display": "Official CPCB NAQI rules, strict IST cutoffs, and zero synthetic data keep inference honest.",
        "spoken": "Official C P C B N A Q I rules, strict I S T cutoffs, and zero synthetic data keep inference honest.",
        "pad_after": 0.30,
    },
    {
        "id": "s05_evolution",
        "title": "Model Evolution (V1 to V3.12)",
        "display": "From V1 to V3.8.1, V3.9 live, and V3.12 shadow, every model faced strict promotion gates.",
        "spoken": "From V one to V three point eight point one, V three point nine live, and V three point twelve shadow, every model faced strict promotion gates.",
        "pad_after": 0.30,
    },
    {
        "id": "s06_research",
        "title": "Disciplined Scientific Selection",
        "display": "Sixteen research suites tested ensembles, neural models, GFS, and GEFS — keeping rejected runs out.",
        "spoken": "Sixteen research suites tested ensembles, neural models, G F S, and GEFS, keeping rejected runs out.",
        "pad_after": 0.30,
    },
    {
        "id": "s07_metrics",
        "title": "Verified Benchmark & Live Performance",
        "display": "V3.8.1 benchmark: R² 0.8425, RMSE 25.44, 89.8% acc. Live V3.9 RT: R² 0.8050, 87.3% precision.",
        "spoken": "V three eight one benchmark: R squared zero point eight four, R M S E twenty five point four, eighty nine point eight percent accuracy. Live V three nine R T: R squared zero point eight one, eighty seven point three percent precision.",
        "pad_after": 0.30,
    },
    {
        "id": "s08_dashboard",
        "title": "Live India Dashboard",
        "display": "The Flask dashboard maps 27 Indian hubs with source badges and dynamic face risk avatars.",
        "spoken": "The Flask dashboard maps twenty seven Indian hubs with source badges and dynamic face risk avatars.",
        "pad_after": 0.30,
    },
    {
        "id": "s09_forecast",
        "title": "Forecast & Conformal Uncertainty",
        "display": "PM2.5 forecasts include split-conformal intervals and clear five-tier outdoor advice.",
        "spoken": "P M two point five forecasts include split conformal intervals and clear five tier outdoor advice.",
        "pad_after": 0.30,
    },
    {
        "id": "s10_health",
        "title": "Health Intelligence 360°",
        "display": "Health 360° adapts non-clinical guidance with multi-select profiles and an anatomy explorer.",
        "spoken": "Health three sixty adapts non clinical guidance with multi select profiles and an anatomy explorer.",
        "pad_after": 0.30,
    },
    {
        "id": "s11_planner_analytics_voice",
        "title": "Planner, Analytics & Voice",
        "display": "Also inside: monthly planner, four-city analytics, and AirSeva Voice in English, Hindi, and Telugu.",
        "spoken": "Also inside: monthly planner, four city analytics, and Air Say-va Voice in English, Hindi, and Telugu.",
        "pad_after": 0.35,
    },
    {
        "id": "s12_outro",
        "title": "Brand Reveal",
        "display": "AirSeva — Predict the Air. Understand the Risk. Plan Your Day. Explore it on GitHub.",
        "spoken": "Air Say-va. Predict the Air. Understand the Risk. Plan Your Day. Explore it on GitHub.",
        "pad_after": 1.25,
    },
]


def fmt_srt_time(sec: float) -> str:
    sec = max(0.0, sec)
    hh = int(sec // 3600)
    mm = int((sec % 3600) // 60)
    ss = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        ss += 1
        ms = 0
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def read_wav_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != SR:
        # Linear resample cleanly to 48kHz
        n_out = int(round(len(data) * SR / sr))
        x_old = np.linspace(0, 1, len(data))
        x_new = np.linspace(0, 1, n_out)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return data


def synth_ambient_pad(duration_sec: float) -> np.ndarray:
    """Original calm scientific ambient underscore (low-passed warm chord progression, stereo)."""
    n = int(round(duration_sec * SR))
    t = np.arange(n, dtype=np.float32) / SR
    # Soft atmospheric progression: Dm9 -> Bbmaj7 -> Fmaj7 -> Csus2 (each ~12s cycle)
    chords = [
        [146.83, 220.00, 261.63, 329.63],  # Dm7/9
        [116.54, 174.61, 220.00, 293.66],  # Bbmaj7
        [130.81, 174.61, 220.00, 261.63],  # F/C
        [130.81, 196.00, 293.66, 392.00],  # Csus2
    ]
    bar_len = 11.0
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    for idx_start in range(int(duration_sec // bar_len) + 2):
        c_freqs = chords[idx_start % len(chords)]
        t0 = idx_start * bar_len
        t1 = t0 + bar_len + 2.8
        i0 = max(0, int(t0 * SR))
        i1 = min(n, int(t1 * SR))
        if i0 >= n:
            break
        lt = t[i0:i1] - t0
        env = np.minimum(1.0, lt / 2.2) * np.minimum(1.0, np.maximum(0.0, (t1 - t0 - lt) / 2.8))
        env = env ** 1.4
        l_ch = np.zeros_like(lt)
        r_ch = np.zeros_like(lt)
        for fi, freq in enumerate(c_freqs):
            det = 0.0022 * (fi - 1.5)
            lfo = 0.85 + 0.15 * np.sin(2.0 * np.pi * (0.09 + fi * 0.02) * lt)
            l_ch += (np.sin(2.0 * np.pi * freq * (1.0 - det) * lt) + 0.18 * np.sin(4.0 * np.pi * freq * lt)) * lfo * (0.28 if fi == 0 else 0.14)
            r_ch += (np.sin(2.0 * np.pi * freq * (1.0 + det) * lt) + 0.18 * np.sin(4.0 * np.pi * freq * lt)) * lfo * (0.28 if fi == 0 else 0.14)
        left[i0:i1] += l_ch * env
        right[i0:i1] += r_ch * env

    # Warm gentle low-pass filter (cutoff 780 Hz) so voice clarity stays 100% dominant
    sos = butter(3, 780.0 / (SR / 2.0), btype="low", output="sos")
    left = sosfilt(sos, left).astype(np.float32)
    right = sosfilt(sos, right).astype(np.float32)

    # Master fade in/out
    fade_in = np.minimum(1.0, t / 2.0)
    fade_out = np.minimum(1.0, np.maximum(0.0, (duration_sec - t) / 2.8))
    env_m = fade_in * fade_out
    stereo = np.stack([left * env_m, right * env_m], axis=-1)
    peak = float(np.max(np.abs(stereo)) + 1e-6)
    return (stereo / peak) * 0.095  # ~-20.5 dBFS ceiling, subtle under narration


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="Rishi")
    ap.add_argument("--rate", type=int, default=164)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="airseva_vo_"))

    timeline = []
    voice_chunks = []
    cursor = 0.70  # subtle 0.7s cinematic intro breath before first word
    voice_chunks.append(np.zeros(int(cursor * SR), dtype=np.float32))

    srt_lines = []
    for idx, seg in enumerate(SEGMENTS, start=1):
        aiff_p = tmp / f"{seg['id']}.aiff"
        wav_p = tmp / f"{seg['id']}.wav"
        subprocess.run(
            ["say", "-v", args.voice, "-r", str(args.rate), "-o", str(aiff_p), seg["spoken"]],
            check=True,
        )
        subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(aiff_p), str(wav_p)],
            check=True,
        )
        samples = read_wav_mono(wav_p)
        # Trim tiny trailing silence >0.08s
        abs_s = np.abs(samples)
        nz = np.where(abs_s > 0.008)[0]
        if len(nz) > 0:
            i_end = min(len(samples), int(nz[-1]) + int(0.10 * SR))
            samples = samples[:i_end]
        # Gentle per-segment RMS normalization
        rms = float(np.sqrt(np.mean(samples**2)) + 1e-6)
        samples = np.clip(samples * (0.14 / rms), -0.92, 0.92)
        dur = len(samples) / SR

        t_start = cursor
        t_end = t_start + dur
        pad = float(seg["pad_after"])
        voice_chunks.append(samples)
        voice_chunks.append(np.zeros(int(pad * SR), dtype=np.float32))

        timeline.append({
            "id": seg["id"],
            "title": seg["title"],
            "start": round(t_start, 3),
            "speech_end": round(t_end, 3),
            "end": round(t_end + pad, 3),
            "display": seg["display"],
        })
        # Split long SRT subtitle cleanly if >105 chars (2 balanced lines)
        disp = seg["display"]
        if len(disp) > 84:
            mid = len(disp) // 2
            sp_l = disp.rfind(" ", 0, mid + 10)
            if sp_l > 20:
                disp = disp[:sp_l] + "\n" + disp[sp_l + 1:]
        srt_lines.append(f"{idx}\n{fmt_srt_time(t_start)} --> {fmt_srt_time(t_end + 0.15)}\n{disp}\n")
        cursor = t_end + pad
        print(f"  [{idx:02d}] {seg['id']:<28} {t_start:6.2f}s -> {t_end:6.2f}s (dur {dur:5.2f}s)")

    voice_mono = np.concatenate(voice_chunks)
    total_dur = len(voice_mono) / SR
    pad_stereo = synth_ambient_pad(total_dur)

    # Gentle soft ducking of music under speech envelope
    env = np.abs(voice_mono)
    sos_env = butter(1, 3.0 / (SR / 2.0), btype="low", output="sos")
    smooth_env = np.clip(sosfilt(sos_env, env) * 5.0, 0.0, 1.0)
    duck = (1.0 - 0.52 * smooth_env)[:, None]

    voice_stereo = np.stack([voice_mono, voice_mono], axis=-1)
    mix = np.clip(voice_stereo + pad_stereo * duck, -0.98, 0.98)
    mix_i16 = (mix * 32767.0).astype(np.int16)

    wav_out = out_dir / "airseva_narration_mix.wav"
    with wave.open(str(wav_out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(mix_i16.tobytes())

    srt_out = out_dir / "airseva_narration.srt"
    srt_out.write_text("\n".join(srt_lines), encoding="utf-8")

    tl_out = out_dir / "narration_timeline.json"
    tl_out.write_text(json.dumps({
        "voice": f"macOS {args.voice} (en_IN)",
        "rate_wpm": args.rate,
        "sample_rate": SR,
        "total_duration_sec": round(total_dur, 3),
        "segments": timeline,
    }, indent=2), encoding="utf-8")

    print(f"TOTAL DURATION: {total_dur:.2f}s")
    print(f"WROTE {wav_out} ({wav_out.stat().st_size:,} B)")
    print(f"WROTE {srt_out} ({srt_out.stat().st_size:,} B)")
    print(f"WROTE {tl_out}")


if __name__ == "__main__":
    main()
