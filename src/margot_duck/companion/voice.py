"""Authentic Pollen Robotics MicroDuck procedural voice synthesizer.

Ported from `pollen-robotics/microduck_emotions/quack.py` (Apache-2.0) so Margot
produces the exact same deterministic per-robot droid voice identity in simulation,
the Hub web UI (`/api/companion/quack.wav`), and on real hardware.
"""

from __future__ import annotations

import io
import math
import wave
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from margot_duck.companion.state import QuackStyle

SAMPLE_RATE = 48_000
TUNED_SR = 22_050.0
TAU = 2.0 * math.pi
MASK64 = (1 << 64) - 1
DEFAULT_VOICE_SEED = 4145077059


class SplitMixXoshiroRng:
    """Exact port of MicroDuck `sounds/src/rng.rs` (splitmix64 + xoshiro256++)."""

    def __init__(self, seed: int) -> None:
        x = seed & 0xFFFFFFFF

        def _nxt() -> int:
            nonlocal x
            x = (x + 0x9E3779B97F4A7C15) & MASK64
            z = x
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
            return z ^ (z >> 31)

        self.s = [_nxt() for _ in range(4)]

    @staticmethod
    def _rotl(v: int, k: int) -> int:
        return ((v << k) | (v >> (64 - k))) & MASK64

    def next_u64(self) -> int:
        s = self.s
        result = (self._rotl((s[0] + s[3]) & MASK64, 23) + s[0]) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = self._rotl(s[3], 45)
        return result

    def random(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.random()

    def integers(self, lo: int, hi: int) -> int:
        return lo + int(math.floor(self.random() * (hi - lo)))

    def choice(self, choices: list[float]) -> float:
        return choices[self.integers(0, len(choices))]

    def numpy(self) -> np.random.Generator:
        return np.random.default_rng(self.next_u64())


@dataclass
class DuckVoicePersonality:
    """Deterministic vocal traits derived from a 32-bit robot seed."""

    seed: int = DEFAULT_VOICE_SEED
    pitch_center_hz: float = 0.0
    register: float = 0.0
    pitch_spread: float = 0.0
    glide_bias: float = 0.0
    brightness: float = 0.0
    tilt: float = 0.0
    nasal: float = 0.0
    harmonic_skew: float = 0.0
    formant_n: int = 1
    formant_gain: float = 0.0
    vibrato_rate_hz: float = 0.0
    vibrato_depth: float = 0.0
    jitter_depth: float = 0.0
    breath: float = 0.0
    quackiness: float = 0.0
    am_rate_hz: float = 0.0
    am_depth: float = 0.0
    warble_hz: float = 0.0
    warble_depth: float = 0.0
    attack_sharpness: float = 0.0
    speed: float = 1.0

    def __post_init__(self) -> None:
        if self.pitch_center_hz:
            return
        rng = SplitMixXoshiroRng(self.seed)
        register = rng.choice([-1.0, 0.0, 0.0, 1.0]) + rng.uniform(-0.4, 0.4)
        base = rng.uniform(160.0, 380.0)
        self.pitch_center_hz = min(max(base * 2.0 ** (register * 0.45), 110.0), 620.0)
        self.register = register
        self.pitch_spread = rng.uniform(0.4, 1.2)
        self.glide_bias = rng.uniform(-1.0, 1.0)
        self.brightness = rng.uniform(0.05, 0.55)
        self.tilt = rng.uniform(1.4, 2.8)
        self.nasal = rng.uniform(0.1, 1.0)
        self.harmonic_skew = rng.uniform(-1.0, 1.0)
        self.formant_n = rng.integers(1, 6)
        self.formant_gain = rng.uniform(0.0, 1.4)
        self.vibrato_rate_hz = rng.uniform(3.5, 9.5)
        self.vibrato_depth = rng.uniform(0.0, 0.7)
        self.jitter_depth = rng.uniform(0.03, 0.35)
        self.breath = rng.uniform(0.0, 0.30)
        self.quackiness = rng.uniform(0.2, 1.0)
        self.am_rate_hz = rng.uniform(18.0, 55.0)
        self.am_depth = rng.uniform(0.15, 0.70)
        self.warble_hz = rng.uniform(7.0, 18.0)
        self.warble_depth = rng.uniform(0.0, 1.4)
        self.attack_sharpness = rng.uniform(0.0, 1.0)
        self.speed = rng.uniform(0.82, 1.22)

    def variant_rng(self, tag: str, variant: int) -> SplitMixXoshiroRng:
        h = (
            ((self.seed * 1_000_003) & MASK64)
            ^ zlib.crc32(tag.encode())
            ^ ((variant * 2_654_435_761) & MASK64)
        )
        return SplitMixXoshiroRng(h & 0xFFFFFFFF)

    def harmonics(self) -> np.ndarray:
        n_harm = 7
        weights: list[float] = []
        for n in range(1, n_harm + 1):
            base = 1.0 / (n**self.tilt)
            high_lift = self.brightness * ((n / n_harm) ** 1.5)
            nasal = self.nasal * (0.6 if n in (2, 3) else 0.0)
            if self.harmonic_skew >= 0.0:
                skew = self.harmonic_skew * (0.4 if n % 2 == 0 else -0.2)
            else:
                skew = -self.harmonic_skew * (-0.3 if n % 2 == 0 else 0.4)
            formant = self.formant_gain if n == self.formant_n else 0.0
            weights.append(max(base + high_lift + nasal + skew + formant * base * 1.5, 0.0))
        weights[0] = max(weights[0], 0.7)
        return np.asarray(weights, dtype=np.float64)

    def with_mods(self, **mods: float | int) -> DuckVoicePersonality:
        return replace(self, **mods)


def _t_axis(duration_s: float) -> np.ndarray:
    n = max(1, int(round(duration_s * SAMPLE_RATE)))
    return np.arange(n, dtype=np.float64) / SAMPLE_RATE


def _lerp(t: np.ndarray, points: list[tuple[float, float]]) -> np.ndarray:
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    return np.interp(t, xs, ys)


def _expdecay(t: np.ndarray, attack_s: float, decay_s: float) -> np.ndarray:
    a = np.clip(t / max(attack_s, 1e-4), 0.0, 1.0)
    d = np.exp(-np.maximum(t - attack_s, 0.0) / max(decay_s, 1e-4))
    return a * d


def _bell(t: np.ndarray, attack_s: float, release_s: float) -> np.ndarray:
    total = float(t[-1]) if len(t) else 0.0
    rel_start = max(total - release_s, 0.0)
    v = np.ones_like(t)
    v = np.where(t < attack_s, t / max(attack_s, 1e-4), v)
    v = np.where(t > rel_start, np.maximum(1.0 - (t - rel_start) / max(release_s, 1e-4), 0.0), v)
    return np.clip(v, 0.0, 1.0)


def _normalise(sig: np.ndarray, peak_dbfs: float = -3.0) -> np.ndarray:
    peak = float(np.abs(sig).max()) + 1e-9
    return sig * ((10.0 ** (peak_dbfs / 20.0)) / peak)


def _click(n: int, nrng: np.random.Generator, length: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    clen = min(max(1, length), n)
    fade = 1.0 - np.arange(clen, dtype=np.float64) / clen
    out[:clen] = nrng.uniform(-1.0, 1.0, clen) * fade * fade
    return out


def _synth_voice(
    p: DuckVoicePersonality,
    t: np.ndarray,
    freq: np.ndarray,
    rng: SplitMixXoshiroRng,
    am_scale: float = 1.0,
    breath_scale: float = 1.0,
) -> np.ndarray:
    vib = (
        2.0 ** (p.vibrato_depth * np.sin(TAU * p.vibrato_rate_hz * t + rng.uniform(0.0, TAU)) / 12.0)
        if p.vibrato_rate_hz > 0.0 and p.vibrato_depth > 0.0
        else np.ones_like(t)
    )
    nrng = rng.numpy()
    if p.jitter_depth > 0.0:
        raw = nrng.standard_normal(len(t))
        k = max(1, int(round(64.0 * SAMPLE_RATE / TUNED_SR)))
        sm = np.convolve(raw, np.ones(k) / k, mode="same")
        jit = 2.0 ** (p.jitter_depth * sm / 12.0)
    else:
        jit = np.ones_like(t)

    f = np.asarray(freq, dtype=np.float64) * vib * jit
    phase = TAU * np.cumsum(f) / SAMPLE_RATE
    weights = p.harmonics()
    body = np.zeros_like(phase)
    for idx, w in enumerate(weights):
        if w > 0.0:
            body += w * np.sin((idx + 1) * phase)

    am_d = p.am_depth * am_scale * p.quackiness
    if am_d > 0.01:
        body *= 1.0 - am_d * (0.5 + 0.5 * np.sin(TAU * p.am_rate_hz * t))

    breath = p.breath * breath_scale
    if breath > 0.0:
        a = 0.985 ** (TUNED_SR / SAMPLE_RATE)
        pink = lfilter([1.0], [1.0, -a], nrng.standard_normal(len(t)))
        pink = pink / (float(np.abs(pink).max()) + 1e-9)
        body += breath * pink
    return body


def _attack_time(p: DuckVoicePersonality, dur: float, snappy: float = 1.0) -> float:
    soft = 0.04 * dur
    sharp = 0.003 * dur
    return max(soft + (sharp - soft) * p.attack_sharpness * snappy, 0.001)


def _concat(parts: list[np.ndarray], gap_s: float = 0.04) -> np.ndarray:
    if not parts:
        return np.zeros(1, dtype=np.float64)
    gap = np.zeros(max(0, int(round(gap_s * SAMPLE_RATE))), dtype=np.float64)
    seq: list[np.ndarray] = []
    for idx, part in enumerate(parts):
        seq.append(np.asarray(part, dtype=np.float64))
        if idx + 1 < len(parts) and len(gap) > 0:
            seq.append(gap)
    return np.concatenate(seq)


class PollenQuackSynth:
    """Synthesizes authentic MicroDuck companion vocalizations as PCM float64 or WAV bytes."""

    def __init__(self, seed: int = DEFAULT_VOICE_SEED) -> None:
        self.personality = DuckVoicePersonality(seed=seed)

    def synthesize(self, style: QuackStyle | str = "happy", variant: int = 0) -> np.ndarray:
        """Return normalized mono float64 waveform at 48 kHz for a companion quack style."""
        p = self.personality
        key = str(style).strip().lower()
        rng = p.variant_rng(key, int(variant))
        f0 = p.pitch_center_hz

        if key == "alarm":
            dur = (0.20 + 0.12 * rng.random()) / p.speed
            t = _t_axis(dur)
            base = f0 * (1.25 + 0.35 * p.pitch_spread) * (0.94 + 0.12 * rng.random())
            peak_mul = 1.15 + 0.25 * p.pitch_spread + 0.10 * rng.random()
            fall_mul = 0.75 + 0.20 * (1.0 - p.pitch_spread)
            freq = _lerp(t, [(0.0, base), (0.05 * dur, base * peak_mul), (dur, base * fall_mul)])
            env = _expdecay(t, _attack_time(p, dur), dur * (0.40 + 0.20 * rng.random()))
            sig = _synth_voice(p, t, freq, rng, am_scale=0.5, breath_scale=1.0) * env
            sig += (0.04 + 0.10 * p.brightness) * rng.numpy().standard_normal(len(t)) * env
            return _normalise(sig, -3.0)

        if key == "curious":
            dur = 0.24 / p.speed
            t = _t_axis(dur)
            freq = _lerp(t, [(0.0, f0 * 0.92), (0.35 * dur, f0 * 1.02), (dur, f0 * 1.42)])
            env = _bell(t, 0.02, 0.06)
            return _normalise(_synth_voice(p, t, freq, rng, am_scale=0.7, breath_scale=0.6) * env, -3.0)

        if key == "sleepy":
            dur = 0.42 / p.speed
            t = _t_axis(dur)
            pp = p.with_mods(brightness=max(0.05, p.brightness * 0.4), quackiness=p.quackiness * 0.4)
            freq = _lerp(t, [(0.0, f0 * 0.85), (0.3 * dur, f0 * 0.78), (dur, f0 * 0.56)])
            env = _bell(t, 0.06, 0.14)
            return _normalise(_synth_voice(pp, t, freq, rng, am_scale=0.35, breath_scale=1.3) * env, -5.0)

        if key == "proud":
            parts = []
            for mul, dur in ((1.05, 0.12), (1.32, 0.22)):
                t = _t_axis(dur / p.speed)
                freq = _lerp(t, [(0.0, f0 * mul * 0.95), (0.3 * t[-1], f0 * mul * 1.12), (t[-1], f0 * mul)])
                env = _expdecay(t, _attack_time(p, t[-1]), t[-1] * 0.55)
                parts.append(_synth_voice(p, t, freq, rng, am_scale=0.9, breath_scale=0.5) * env)
            return _normalise(_concat(parts, gap_s=0.045), -3.0)

        if key == "playful":
            parts = []
            for mul in (1.0, 1.24, 1.48):
                dur = 0.11 / p.speed
                t = _t_axis(dur)
                freq = _lerp(t, [(0.0, f0 * mul), (0.4 * dur, f0 * mul * 1.16), (dur, f0 * mul * 0.96)])
                env = _expdecay(t, _attack_time(p, dur), dur * 0.45)
                s = _synth_voice(p, t, freq, rng, am_scale=1.0, breath_scale=0.5) * env
                s += 0.25 * _click(len(t), rng.numpy(), int(0.005 * SAMPLE_RATE))
                parts.append(s)
            return _normalise(_concat(parts, gap_s=0.035), -3.0)

        # Default "happy": warm double chirp
        parts = []
        for mul, dur in ((1.0, 0.13), (1.20, 0.18)):
            t = _t_axis(dur / p.speed)
            freq = _lerp(t, [(0.0, f0 * mul * 0.92), (0.45 * t[-1], f0 * mul * 1.18), (t[-1], f0 * mul * 1.04)])
            env = _expdecay(t, _attack_time(p, t[-1]), t[-1] * 0.55)
            parts.append(_synth_voice(p, t, freq, rng, am_scale=0.85, breath_scale=0.5) * env)
        return _normalise(_concat(parts, gap_s=0.04), -3.0)

    def synthesize_wav_bytes(self, style: QuackStyle | str = "happy", variant: int = 0) -> bytes:
        """Render a companion quack directly to 16-bit mono 48 kHz WAV bytes."""
        sig = self.synthesize(style=style, variant=variant)
        pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm.tobytes())
        return buf.getvalue()

    def write_wav(self, out_path: Path, style: QuackStyle | str = "happy", variant: int = 0) -> Path:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.synthesize_wav_bytes(style=style, variant=variant))
        return path
