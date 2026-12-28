# Rocket League Clone (C++20 / Native Linux)

A high-performance native Linux Rocket League clone built in pure **C++20** with a custom **120 Hz fixed-timestep physics engine**, **SSL-capable AI bots**, **3 game modes** (`Soccar`, `Heatseeker`, `Rumble`), **procedural OpenGL 3.3 Core Forward renderer**, and **procedural SDL2 synth audio** — with **zero external physics libraries** and **zero external asset files** (no `.wav`, `.ttf`, or `.obj` files).

Optimized for modest integrated GPUs such as **Intel HD Graphics 2500** (Mesa OpenGL 3.3 Core) and dual-core CPUs (e.g. Intel Core i3-3220).

---

## Features

- **120 Hz Custom Physics (`rl_physics`)**:
  - Exact Soccar arena (`8192 × 10240 × 2044` uu) with 45° corner bevels, smooth floor/wall/ceiling fillets, and deep `880` uu goal cutouts.
  - Octane hitbox + 4-wheel raycast suspension, throttle/brake/powerslide curves, boost (`991.67` uu/s²), supersonic state (`2200` uu/s), jump/hold, `1.25s` dodge flip window, infinite **Flip Resets** (ball & ceiling), Wave Dashes, Half-Flips, Kuxir/wall pinches, and Supersonic demolitions.
  - 34 symmetric boost pads (6 large 100% / 10s, 28 small 12% / 4s) and an 8-second (`960`-frame) zero-allocation Replay Ring Buffer.
- **8-Tier AI Bots (`rl_ai`)**:
  - `Bronze` through `SSL` with shared per-tick `BallPredictor` (3.0s @ 120 Hz), Speedflip kickoffs, Fast Aerials, Half-Flips, Wave Dash recoveries, Dribbles/Flicks, Shadow Defense, Backpost Rotation, and Heatseeker/Rumble mode tactics.
- **Game Modes (`rl_game`)**:
  - **Soccar** (`1v1`, `2v2`, `3v3`): 5:00 regulation, Goal Replay playback, golden-goal Overtime.
  - **Heatseeker**: Escalating homing curve & speed toward opponent goal on every touch and backboard save, with visual color intensity escalation.
  - **Rumble**: All 10 classic power-ups (`Plunger`, `GrapplingHook`, `Haymaker`, `Spikes`, `Magnetizer`, `Freeze`, `Swapper`, `Disruptor`, `Boot`, `PowerHitter`) on a 10s recharge cycle.
- **Lightweight OpenGL 3.3 Core Forward Renderer & Procedural Audio (`rl_platform`)**:
  - Blinn-Phong + rim lighting, arena field markings, translucent ceiling grid, circular ball floor/wall indicators, 512-particle fixed pool, offscreen FBO internal resolution scaling (`50%`, `75%`, `100%`), runtime VSync toggle, and embedded 8×8 bitmap font HUD/Setup Menu.
  - Real-time 44.1 kHz stereo procedural synth audio (engine RPM, boost roar, ball/car impacts, jump whoosh, goal horn, countdown beeps).

---

## System Dependencies (Ubuntu / Linux Mint)

```bash
sudo apt update && sudo apt install -y build-essential cmake g++ pkg-config libsdl2-dev libgl-dev
```

---

## Build & Run Commands

### Release Build (`-O3 -march=native`)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
```

Run the game:
```bash
./build/rocketleague_clone
```

Run the full automated test suite:
```bash
./build/rl_tests
```

Run the single-thread 120 Hz physics & AI performance benchmark:
```bash
./build/rl_bench
```

### AddressSanitizer + UndefinedBehaviorSanitizer Build

```bash
cmake -B build-san -DCMAKE_BUILD_TYPE=Debug -DRL_ENABLE_SANITIZERS=ON
cmake --build build-san -j4
./build-san/rl_tests
```

---

## Default Controls

All keyboard/mouse controls can be remapped in-game under **Controls & Keybinds** (shared keys such as `W/S` and `A/D` across ground and air controls are supported).

| Action | Keyboard / Mouse | Gamepad (Xbox / PlayStation) |
|---|---|---|
| Throttle Forward | `W` | `RT` / `R2` |
| Brake / Reverse | `S` | `LT` / `L2` |
| Steer Left / Right | `A` / `D` | `Left Stick X` |
| Air Pitch Up / Down | `S` / `W` | `Left Stick Y` |
| Air Roll Left / Right | `Q` / `E` | `Hold X/Square + Left Stick X` |
| Jump / Double Jump / Flip | `Space` | `A` / `Cross` |
| Boost | `Left Mouse Button` | `B` / `Circle` |
| Powerslide / Air Roll | `Left Shift` | `X` / `Square` |
| Toggle Ball Cam / Car Cam | `C` | `Y` / `Triangle` |
| Use Rumble Item | `F` | `RB` / `R1` or `L3` |
| Pause / Menu | `Escape` | `Start` / `Options` |
