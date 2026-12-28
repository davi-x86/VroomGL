#!/usr/bin/env python3
"""
Offline studio-grade procedural WAV sound effects generator for Rocket League Clone.
Generates 17 stereo 44.1 kHz 16-bit WAV assets in assets/audio/:
  Gameplay SFX:
    - ball_hit_soft.wav, ball_hit_hard.wav (modal hollow metal shell + sub-bass punch + arena tail)
    - jump.wav (pneumatic suspension pop + air burst)
    - flip.wav (stereo panning aerodynamic dodge whoosh + thruster kick)
    - supersonic.wav (deep sonic boom + crystalline air sweep)
    - demo.wav (analog-saturated car explosion + stereo metallic debris + stadium reverb)
    - goal.wav (epic sub-drop + brass stadium horn chord + stereo crowd roar + arena reverb)
    - countdown_tick.wav, countdown_go.wav (crisp broadcast synth pulses + energetic GO chord)
    - boost_pad_small.wav, boost_pad_large.wav (2-note chime / 3-note shimmering arpeggio)
    - boost_ignite.wav (punchy rocket afterburner ignition)
  UI SFX (Rocket League-inspired crisp tactile feedback with subtle shimmer):
    - ui_hover.wav, ui_toggle.wav, ui_select.wav, ui_back.wav, ui_equip.wav

Pure Python stdlib (math, random, struct, wave) — fast, deterministic, zero external dependencies.
"""

import math
import os
import random
import struct
import wave

SR = 44100
TWO_PI = 2.0 * math.pi


def clamp(x, lo=-1.0, hi=1.0):
    return lo if x < lo else (hi if x > hi else x)


def add_stereo_reverb(left, right, wet=0.28, decay=0.42, delays_ms=(29, 43, 61, 89)):
    """Lightweight Schroeder-style multi-tap stereo feedback reverb for arena/UI polish."""
    n = len(left)
    out_l = list(left)
    out_r = list(right)
    for idx, d_ms in enumerate(delays_ms):
        dl = int(SR * d_ms / 1000.0)
        dr = int(SR * (d_ms + 4.3 + idx * 1.7) / 1000.0)
        g = decay * (0.85 ** idx)
        buf_l = [0.0] * n
        buf_r = [0.0] * n
        lp_l = 0.0
        lp_r = 0.0
        for i in range(n):
            in_l = left[i] + (buf_l[i - dl] * g if i >= dl else 0.0)
            in_r = right[i] + (buf_r[i - dr] * g if i >= dr else 0.0)
            lp_l += 0.35 * (in_l - lp_l)
            lp_r += 0.35 * (in_r - lp_r)
            buf_l[i] = lp_l
            buf_r[i] = lp_r
            out_l[i] += lp_l * (wet / len(delays_ms))
            out_r[i] += lp_r * (wet / len(delays_ms))
    return out_l, out_r


def normalize_and_save(path, left, right, peak_target=0.88):
    n = min(len(left), len(right))
    # Soft-limit then normalize cleanly
    peak = 1e-6
    for i in range(n):
        left[i] = math.tanh(left[i])
        right[i] = math.tanh(right[i])
        peak = max(peak, abs(left[i]), abs(right[i]))
    gain = min(peak_target / peak, 1.8)
    # Apply tiny 3ms fade-out at end to guarantee zero clicks
    fade_n = min(int(SR * 0.004), n)
    pcm = bytearray(n * 4)
    for i in range(n):
        f = 1.0
        if i >= n - fade_n:
            f = (n - 1 - i) / max(1, fade_n)
        sl = int(clamp(left[i] * gain * f, -1.0, 1.0) * 32767.0)
        sr = int(clamp(right[i] * gain * f, -1.0, 1.0) * 32767.0)
        struct.pack_into("<hh", pcm, i * 4, sl, sr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm)
    print(f"  wrote {os.path.basename(path):22s} ({n / SR:.2f}s, {len(pcm) // 1024} KB)")


def biquad_bandpass_process(signal, freq_hz, q):
    """Constant-skirt-gain biquad bandpass filter for physical cavity/shell resonance."""
    w0 = TWO_PI * freq_hz / SR
    cw = math.cos(w0)
    sw = math.sin(w0)
    alpha = sw / (2.0 * max(q, 0.5))
    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    b0 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    out = [0.0] * len(signal)
    x1 = x2 = y1 = y2 = 0.0
    for i, x0 in enumerate(signal):
        y0 = b0 * x0 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, x0
        y2, y1 = y1, y0
        out[i] = y0
    return out


def gen_ball_hit(hard=True):
    """Physical hollow-sphere impact (pressurized Rocket League ball kick):
    - Crisp rubber/steel bumper thwack exciter (0-12 ms)
    - Spherical air-cavity resonances with authentic inharmonic Bessel ratios (1 : 1.61 : 2.16 : 2.66)
      excited both by high-Q cavity biquads and damped modal oscillators with momentary compression pitch-drop
    - Subtle hollow metallic shell overtones + tight low-end kick weight (no electronic 808 boom)
    """
    dur = 0.48 if hard else 0.32
    n = int(SR * dur)
    rng = random.Random(101 if hard else 102)

    # 1. Short physical impact impulse (bumper striking tensioned hollow ball skin)
    exciter = [0.0] * n
    for i in range(n):
        t = i / SR
        if t < 0.025:
            # Asymmetric half-sine contact force pulse (~3.5 ms) + micro surface grit
            pulse = math.sin(min(1.0, t / 0.0038) * math.pi) if t < 0.0038 else 0.0
            grit = (rng.random() * 2.0 - 1.0) * math.exp(-t * (220.0 if hard else 280.0))
            exciter[i] = pulse * (1.25 if hard else 0.90) + grit * (0.95 if hard else 0.65)

    # Fundamental spherical air cavity frequency (bigger/deeper on hard compression, tighter on soft touch)
    f0 = 148.0 if hard else 174.0

    # 2. High-Q spherical air-cavity resonators (true inharmonic hollow-ball formants!)
    #    Ratios from spherical Bessel j_l'(kR)=0: dipolar (1.0), quadrupolar (1.608), radial breathing (2.155),
    #    octupolar (2.66), plus upper shell ring (3.42)
    cav_1 = biquad_bandpass_process(exciter, f0 * 1.000, q=13.0 if hard else 15.0)
    cav_2 = biquad_bandpass_process(exciter, f0 * 1.608, q=16.0 if hard else 18.0)
    cav_3 = biquad_bandpass_process(exciter, f0 * 2.155, q=20.0 if hard else 22.0)
    cav_4 = biquad_bandpass_process(exciter, f0 * 2.660, q=14.0)
    cav_5 = biquad_bandpass_process(exciter, f0 * 3.420, q=11.0)
    # Crisp bumper-on-shell transient slap around 650-1100 Hz
    slap_band = biquad_bandpass_process(exciter, 760.0 if hard else 880.0, q=2.2)

    # 3. Modal cavity pitch-drop oscillators (momentary air compression when the ball dents on kick!)
    L = [0.0] * n
    R = [0.0] * n
    ph_c1 = 0.0
    ph_c2 = 0.0
    ph_c3 = 0.0
    ph_thump = 0.0

    for i in range(n):
        t = i / SR
        attack = min(1.0, t * 1400.0)

        # Momentary pitch drop from ball wall compression (1.26x -> 1.0x in ~18 ms) — classic hollow "PONK/BOOMP"!
        pitch_bend = 1.0 + (0.28 if hard else 0.20) * math.exp(-t * 58.0)
        ph_c1 += (f0 * pitch_bend) / SR
        ph_c2 += (f0 * 1.608 * (1.0 + 0.16 * math.exp(-t * 65.0))) / SR
        ph_c3 += (f0 * 2.155) / SR

        # Damped hollow body modes
        m1 = math.sin(ph_c1 * TWO_PI) * math.exp(-t * (13.5 if hard else 17.5)) * attack
        m2 = math.sin(ph_c2 * TWO_PI) * math.exp(-t * (16.0 if hard else 20.0)) * attack
        m3 = math.sin(ph_c3 * TWO_PI) * math.exp(-t * (11.0 if hard else 14.5)) * attack

        # Subtle hollow cavity stereo width (slight L/R balance on upper spherical modes)
        hollow_l = (
            cav_1[i] * 2.60 + cav_2[i] * 2.15 + cav_3[i] * 1.65 + cav_4[i] * 0.95 + cav_5[i] * 0.55
            + m1 * (0.58 if hard else 0.52)
            + m2 * (0.36 if hard else 0.34)
            + m3 * (0.24 if hard else 0.22)
        )
        hollow_r = (
            cav_1[i] * 2.55 + cav_2[i] * 1.95 + cav_3[i] * 1.82 + cav_4[i] * 1.08 + cav_5[i] * 0.48
            + m1 * (0.56 if hard else 0.50)
            + m2 * (0.33 if hard else 0.31)
            + m3 * (0.27 if hard else 0.25)
        )

        # Short physical kick weight (tight low-end air push, NOT a long synth sub-bass)
        ph_thump += ((74.0 if hard else 92.0) + (56.0 if hard else 38.0) * math.exp(-t * 48.0)) / SR
        thump = math.sin(ph_thump * TWO_PI) * math.exp(-t * (26.0 if hard else 34.0)) * attack * (0.52 if hard else 0.30)

        # Impact slap transient + fuller presence so ball touches cut clearly through engine/boost
        slap = slap_band[i] * (1.75 if hard else 1.15)

        L[i] = (hollow_l * (1.25 if hard else 1.15) + thump * 1.35 + slap) * 1.25
        R[i] = (hollow_r * (1.25 if hard else 1.15) + thump * 1.35 + slap * 0.93) * 1.25

    return add_stereo_reverb(L, R, wet=0.18 if hard else 0.12, decay=0.28)


def gen_jump():
    dur = 0.26
    n = int(SR * dur)
    rng = random.Random(201)
    L = [0.0] * n
    R = [0.0] * n
    ph = 0.0
    lp = 0.0
    hp = 0.0
    for i in range(n):
        t = i / SR
        env = math.exp(-t * 15.0) * min(1.0, t * 600.0)
        f = 135.0 + 260.0 * (1.0 - math.exp(-t * 18.0))
        ph += f / SR
        body = math.sin(ph * TWO_PI) * 0.65 + math.sin(ph * TWO_PI * 2.0) * 0.18
        nz = rng.random() * 2.0 - 1.0
        hp += 0.08 * (nz - hp)
        lp += 0.22 * ((nz - hp) - lp)
        air = lp * math.exp(-t * 19.0) * 0.85
        L[i] = (body * env + air) * 0.85
        R[i] = (body * env + air * 0.92) * 0.85
    return add_stereo_reverb(L, R, wet=0.14, decay=0.25)


def gen_flip():
    dur = 0.38
    n = int(SR * dur)
    rng = random.Random(202)
    L = [0.0] * n
    R = [0.0] * n
    ph = 0.0
    lp_l = lp_r = hp_l = hp_r = 0.0
    for i in range(n):
        t = i / SR
        p = t / dur
        # Aerodynamic swoosh envelope (quick rise, swirling decay)
        env = math.sin(min(1.0, p * 4.5) * 0.5 * math.pi) * math.exp(-t * 7.5)
        f = 95.0 + 230.0 * math.exp(-t * 11.0)
        ph += f / SR
        kick = math.sin(ph * TWO_PI) * math.exp(-t * 14.0) * 0.68
        nl = rng.random() * 2.0 - 1.0
        nr = rng.random() * 2.0 - 1.0
        hp_l += 0.04 * (nl - hp_l)
        hp_r += 0.045 * (nr - hp_r)
        cut = 0.08 + 0.24 * math.sin(p * math.pi)
        lp_l += cut * ((nl - hp_l) - lp_l)
        lp_r += cut * ((nr - hp_r) - lp_r)
        # Subtle stereo swirl L -> R
        pan_l = 0.65 + 0.35 * math.cos(p * math.pi)
        pan_r = 0.65 - 0.35 * math.cos(p * math.pi)
        L[i] = kick + lp_l * env * 1.45 * pan_l
        R[i] = kick + lp_r * env * 1.45 * pan_r
    return add_stereo_reverb(L, R, wet=0.18, decay=0.30)


def gen_supersonic():
    """Deep, heavy sub-bass sonic boom + low turbulent pressure whoosh (NO high-pitched beep!)."""
    dur = 0.68
    n = int(SR * dur)
    rng = random.Random(301)
    L = [0.0] * n
    R = [0.0] * n
    ph_sub = 0.0
    ph_low = 0.0
    lp_l = lp_r = 0.0
    lp2_l = lp2_r = 0.0
    for i in range(n):
        t = i / SR
        attack = min(1.0, t * 280.0)
        # Chest-thumping sub-bass shockwave drop (118 Hz -> 34 Hz)
        f_sub = 34.0 + 84.0 * math.exp(-t * 15.0)
        ph_sub += f_sub / SR
        ph_low += (f_sub * 1.98) / SR
        env_b = math.exp(-t * 4.8) * attack
        boom = (math.sin(ph_sub * TWO_PI) * 1.25 + math.sin(ph_low * TWO_PI) * 0.42) * env_b
        boom = math.tanh(boom * 1.35)
        # Double-pole low-pass turbulent air pressure rush (< 380 Hz)
        nl = rng.random() * 2.0 - 1.0
        nr = rng.random() * 2.0 - 1.0
        cut = 0.045 + 0.065 * math.exp(-t * 5.0)
        lp_l += cut * (nl - lp_l)
        lp_r += cut * (nr - lp_r)
        lp2_l += cut * (lp_l - lp2_l)
        lp2_r += cut * (lp_r - lp2_r)
        air_env = math.exp(-t * 3.8) * min(1.0, t * 80.0) * 1.75
        L[i] = boom * 1.05 + lp2_l * air_env
        R[i] = boom * 1.05 + lp2_r * air_env
    return add_stereo_reverb(L, R, wet=0.22, decay=0.35)


def gen_demo():
    dur = 1.15
    n = int(SR * dur)
    rng = random.Random(401)
    L = [0.0] * n
    R = [0.0] * n
    ph_sub = 0.0
    lp_l = lp_r = 0.0
    hp_l = hp_r = 0.0
    for i in range(n):
        t = i / SR
        env = math.exp(-t * 3.1) * min(1.0, t * 800.0)
        ph_sub += (28.0 + 110.0 * math.exp(-t * 14.0)) / SR
        sub = math.sin(ph_sub * TWO_PI) * math.exp(-t * 4.2) * 1.25
        nl = rng.random() * 2.0 - 1.0
        nr = rng.random() * 2.0 - 1.0
        # Low fiery roar
        lp_l += (0.04 + 0.18 * math.exp(-t * 6.0)) * (nl - lp_l)
        lp_r += (0.045 + 0.18 * math.exp(-t * 6.0)) * (nr - lp_r)
        # Metallic crunch debris
        hp_l += 0.16 * (nl - hp_l)
        hp_r += 0.16 * (nr - hp_r)
        debris_env = math.exp(-t * 8.5) * 0.55
        L[i] = math.tanh((sub + lp_l * 2.1 * env + (nl - hp_l) * debris_env) * 1.45)
        R[i] = math.tanh((sub + lp_r * 2.1 * env + (nr - hp_r) * debris_env) * 1.45)
    return add_stereo_reverb(L, R, wet=0.36, decay=0.48)


def gen_goal():
    dur = 2.60
    n = int(SR * dur)
    rng = random.Random(501)
    L = [0.0] * n
    R = [0.0] * n
    ph_sub = 0.0
    ph_h = [0.0, 0.0, 0.0, 0.0]
    horn_freqs = [110.0, 164.81, 220.0, 277.18] # A major stadium brass power chord!
    c_hp_l = c_lp_l = c_hp_r = c_lp_r = 0.0
    boom_lp_l = boom_lp_r = 0.0
    for i in range(n):
        t = i / SR
        # 1. Massive Goal Explosion shockwave + sub-drop (0.0 .. 0.8s)
        sub_e = math.exp(-t * 3.6) * min(1.0, t * 700.0)
        ph_sub += (32.0 + 88.0 * math.exp(-t * 7.5)) / SR
        sub = math.sin(ph_sub * TWO_PI) * sub_e * 1.15

        nl = rng.random() * 2.0 - 1.0
        nr = rng.random() * 2.0 - 1.0
        boom_lp_l += 0.09 * (nl - boom_lp_l)
        boom_lp_r += 0.095 * (nr - boom_lp_r)
        boom_e = math.exp(-t * 4.5) * 1.35

        # 2. Iconic Stadium Brass Goal Horn (0.04 .. 1.9s)
        horn_e = min(1.0, max(0.0, (t - 0.03) * 14.0)) * math.exp(-max(0.0, t - 0.35) * 1.45)
        horn_l = 0.0
        horn_r = 0.0
        for idx, hf in enumerate(horn_freqs):
            ph_h[idx] += (hf * (1.0 + 0.002 * math.sin(t * 16.0))) / SR
            ph_h[idx] %= 1.0
            saw = 2.0 * ph_h[idx] - 1.0
            tone = math.sin(ph_h[idx] * TWO_PI) * 0.55 + saw * 0.45
            w = 0.32 if idx < 2 else 0.22
            horn_l += tone * w * (1.0 if idx % 2 == 0 else 0.86)
            horn_r += tone * w * (0.86 if idx % 2 == 0 else 1.0)
        horn_l = math.tanh(horn_l * 1.6) * horn_e * 0.58
        horn_r = math.tanh(horn_r * 1.6) * horn_e * 0.58

        # 3. Swelling Stereo Stadium Crowd Roar (0.15 .. 2.6s)
        c_hp_l += 0.035 * (nl - c_hp_l)
        c_lp_l += 0.14 * ((nl - c_hp_l) - c_lp_l)
        c_hp_r += 0.040 * (nr - c_hp_r)
        c_lp_r += 0.13 * ((nr - c_hp_r) - c_lp_r)
        crowd_e = min(1.0, t * 1.9) * math.exp(-max(0.0, t - 0.8) * 1.15) * 0.88

        L[i] = sub + boom_lp_l * boom_e + horn_l + c_lp_l * crowd_e
        R[i] = sub + boom_lp_r * boom_e + horn_r + c_lp_r * crowd_e
    return add_stereo_reverb(L, R, wet=0.38, decay=0.52, delays_ms=(37, 53, 79, 113))


def gen_countdown(is_go=False):
    dur = 0.48 if is_go else 0.24
    n = int(SR * dur)
    L = [0.0] * n
    R = [0.0] * n
    for i in range(n):
        t = i / SR
        if is_go:
            env = math.exp(-t * 6.5) * min(1.0, t * 600.0)
            # Energetic G5 + C6 + E6 broadcast kickoff chord + low punch
            s = (
                math.sin(TWO_PI * 783.99 * t) * 0.42
                + math.sin(TWO_PI * 1046.50 * t) * 0.36
                + math.sin(TWO_PI * 1318.51 * t) * 0.22
                + math.sin(TWO_PI * 130.81 * t) * math.exp(-t * 14.0) * 0.45
            )
            L[i] = s * env
            R[i] = s * env
        else:
            env = math.exp(-t * 13.0) * min(1.0, t * 700.0)
            s = (
                math.sin(TWO_PI * 523.25 * t) * 0.72
                + math.sin(TWO_PI * 1046.50 * t) * 0.22 * math.exp(-t * 22.0)
                + math.sin(TWO_PI * 261.63 * t) * 0.24
            )
            L[i] = s * env
            R[i] = s * env
    return add_stereo_reverb(L, R, wet=0.22, decay=0.32)


def gen_boost_pickup(large=False):
    dur = 0.42 if large else 0.22
    n = int(SR * dur)
    L = [0.0] * n
    R = [0.0] * n
    notes = [(0.0, 523.25), (0.055, 659.25), (0.11, 1046.50)] if large else [(0.0, 587.33), (0.042, 880.0)]
    for i in range(n):
        t = i / SR
        sl = sr = 0.0
        for idx, (t0, f) in enumerate(notes):
            if t < t0:
                continue
            dt = t - t0
            e = math.exp(-dt * (9.5 if large else 16.0)) * min(1.0, dt * 800.0)
            tone = math.sin(TWO_PI * f * dt) * 0.72 + math.sin(TWO_PI * f * 2.0 * dt) * 0.22
            pan = 0.5 + (idx - 1) * 0.14 if large else 0.5
            sl += tone * e * (1.0 - pan * 0.3)
            sr += tone * e * (0.7 + pan * 0.3)
        L[i] = sl * 0.65
        R[i] = sr * 0.65
    return add_stereo_reverb(L, R, wet=0.26 if large else 0.18, decay=0.34)


def gen_boost_ignite():
    dur = 0.24
    n = int(SR * dur)
    rng = random.Random(601)
    L = [0.0] * n
    R = [0.0] * n
    ph = 0.0
    lp = 0.0
    for i in range(n):
        t = i / SR
        env = math.exp(-t * 14.0) * min(1.0, t * 700.0)
        ph += (58.0 + 160.0 * math.exp(-t * 24.0)) / SR
        thump = math.sin(ph * TWO_PI) * env * 0.88
        lp += 0.24 * ((rng.random() * 2.0 - 1.0) - lp)
        whoosh = lp * math.exp(-t * 11.0) * 0.75
        L[i] = thump + whoosh
        R[i] = thump + whoosh * 0.94
    return add_stereo_reverb(L, R, wet=0.14, decay=0.25)


# --- Studio Rocket League-inspired UI Sound Effects ---

def gen_ui_hover():
    dur = 0.048
    n = int(SR * dur)
    rng = random.Random(701)
    L = [0.0] * n
    R = [0.0] * n
    lp = 0.0
    for i in range(n):
        t = i / SR
        p = t / dur
        env = math.sin(min(1.0, p * 6.0) * 0.5 * math.pi) * math.exp(-t * 78.0)
        # Soft futuristic wooden/glass tactile tick
        tone = math.sin(TWO_PI * (960.0 + 260.0 * (1.0 - p)) * t) * 0.65
        tone += math.sin(TWO_PI * 1920.0 * t) * 0.15 * math.exp(-t * 120.0)
        lp += 0.25 * ((rng.random() * 2.0 - 1.0) - lp)
        s = (tone + lp * 0.22) * env * 0.52
        L[i] = s
        R[i] = s
    return L, R


def gen_ui_toggle():
    dur = 0.10
    n = int(SR * dur)
    L = [0.0] * n
    R = [0.0] * n
    for i in range(n):
        t = i / SR
        e1 = math.exp(-t * 48.0) * min(1.0, t * 1000.0)
        e2 = math.exp(-max(0.0, t - 0.028) * 32.0) * (1.0 if t >= 0.028 else 0.0) * min(1.0, max(0.0, t - 0.028) * 1000.0)
        s = (math.sin(TWO_PI * 660.0 * t) * e1 * 0.55 +
             (math.sin(TWO_PI * 987.77 * t) * 0.65 + math.sin(TWO_PI * 1975.5 * t) * 0.18) * e2 * 0.62)
        L[i] = s
        R[i] = s * 0.96
    return add_stereo_reverb(L, R, wet=0.16, decay=0.22)


def gen_ui_select():
    dur = 0.18
    n = int(SR * dur)
    L = [0.0] * n
    R = [0.0] * n
    for i in range(n):
        t = i / SR
        # Confident ascending futuristic Rocket League button confirmation
        e1 = math.exp(-t * 28.0) * min(1.0, t * 1000.0)
        dt2 = max(0.0, t - 0.036)
        e2 = (math.exp(-dt2 * 18.0) * min(1.0, dt2 * 900.0)) if t >= 0.036 else 0.0
        s1 = (math.sin(TWO_PI * 587.33 * t) * 0.65 + math.sin(TWO_PI * 293.66 * t) * 0.28) * e1
        s2 = (math.sin(TWO_PI * 880.00 * dt2) * 0.68 + math.sin(TWO_PI * 1318.51 * dt2) * 0.24) * e2
        L[i] = (s1 + s2) * 0.78
        R[i] = (s1 * 0.95 + s2 * 1.03) * 0.78
    return add_stereo_reverb(L, R, wet=0.22, decay=0.28)


def gen_ui_back():
    dur = 0.15
    n = int(SR * dur)
    L = [0.0] * n
    R = [0.0] * n
    ph = 0.0
    for i in range(n):
        t = i / SR
        env = math.exp(-t * 24.0) * min(1.0, t * 900.0)
        f = 560.0 * math.exp(-t * 4.5) + 190.0
        ph += f / SR
        s = (math.sin(ph * TWO_PI) * 0.78 + math.sin(ph * TWO_PI * 0.5) * 0.22) * env * 0.70
        L[i] = s
        R[i] = s
    return add_stereo_reverb(L, R, wet=0.18, decay=0.24)


def gen_ui_equip():
    dur = 0.26
    n = int(SR * dur)
    L = [0.0] * n
    R = [0.0] * n
    chord = [(0.0, 523.25), (0.042, 783.99), (0.084, 1046.50)]
    for i in range(n):
        t = i / SR
        sl = sr = 0.0
        for idx, (t0, f) in enumerate(chord):
            if t < t0:
                continue
            dt = t - t0
            e = math.exp(-dt * 14.0) * min(1.0, dt * 900.0)
            tone = math.sin(TWO_PI * f * dt) * 0.70 + math.sin(TWO_PI * f * 2.0 * dt) * 0.22
            sl += tone * e * (1.0 - 0.12 * idx)
            sr += tone * e * (0.76 + 0.12 * idx)
        L[i] = sl * 0.65
        R[i] = sr * 0.65
    return add_stereo_reverb(L, R, wet=0.26, decay=0.34)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root, "assets", "audio")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[generate_sfx] Generating 17 studio WAV files in {out_dir}...")

    assets = [
        ("ball_hit_soft.wav",   gen_ball_hit(False),     0.82),
        ("ball_hit_hard.wav",   gen_ball_hit(True),      0.92),
        ("jump.wav",            gen_jump(),              0.80),
        ("flip.wav",            gen_flip(),              0.88),
        ("supersonic.wav",      gen_supersonic(),        0.86),
        ("demo.wav",            gen_demo(),              0.94),
        ("goal.wav",            gen_goal(),              0.94),
        ("countdown_tick.wav",  gen_countdown(False),    0.80),
        ("countdown_go.wav",    gen_countdown(True),     0.88),
        ("boost_pad_small.wav", gen_boost_pickup(False), 0.76),
        ("boost_pad_large.wav", gen_boost_pickup(True),  0.84),
        ("boost_ignite.wav",    gen_boost_ignite(),      0.82),
        ("ui_hover.wav",        gen_ui_hover(),          0.45),
        ("ui_toggle.wav",       gen_ui_toggle(),         0.62),
        ("ui_select.wav",       gen_ui_select(),         0.72),
        ("ui_back.wav",         gen_ui_back(),           0.65),
        ("ui_equip.wav",        gen_ui_equip(),          0.74),
    ]
    for fname, (l, r), peak in assets:
        normalize_and_save(os.path.join(out_dir, fname), l, r, peak)
    print("[generate_sfx] Done!")


if __name__ == "__main__":
    main()
