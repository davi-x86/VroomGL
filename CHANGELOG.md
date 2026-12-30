# Changelog

All notable changes to **vroomGL** are documented in this file.

## [v0.2.0] - 2026-12-30

### Neural Bot V6 (`RLNN v4`)
- **Brand-new Bot V6 (`RLNN v4`, `obs_104`, `384×3 + LayerNorm`, `1.49 MB`):** trained from scratch for ~494M agent-steps via dual-slot self-play, Prioritized Fictitious Self-Play (PFSP), and symmetry-equivariant PPO.
- **Exact Action Masking (`ComputeActionMask90`) & Clean Aerial LUT (`LUT90V6`):** eliminates wasted empty-boost holds (`~0%`), ground handbrake spam (`<3%`), and broken aerial yaw, unlocking roof dribbles, flicks, delayed kickoffs, and power shots (72.3% H2H win/draw score vs V5, 86.0% vs scripted Gold–GC league).
- **Deterministic Live Inference:** switched neural evaluation to greedy (`temperature = 0.0`) for crisp, consistent decision-making.
- **Free Play Bot Auto-Pilot:** toggle the V6 neural bot live in Free Play via **`[6]` / `[F8]`** or the Free Play / Pause menus to watch it play and feed it passes, launches, and shots (`[1]`–`[5]`).

### Gameplay, Replays & HUD
- **Full 8-Second Goal Replays:** unlocked the full 960-frame (8.0s) replay buffer and tuned buildup capture (`≥ 4.5s` pre-goal + setup/pass lead-in + `1.5s` aftermath) so decisive shots are no longer clipped.
- **Post-Goal Ball Physics & Replay Explosion:** added `BallState::is_exploded` so the ball immediately loses car/arena collision after scoring (no more bouncing off an invisible ball) and reliably explodes & disappears at the exact goal-crossing frame during replays (including over LAN).
- **Expanded Match Event Feed:** added **`SHOT ON GOAL!`**, **`SAVE!`** (separate from `EPIC SAVE!`), **`ASSIST!`**, **`GOAL!`**, **`CLEAR BALL!`**, and **`CENTER BALL!`** (2v2/3v3) with custom vector medals, tuned Rocket League-style thresholds, and anti-spam cooldowns.
- **Loading Screen & Post-Match Fixes:** fixed the loading screen so it appears on every match/training launch (not only on Rematch), and fixed clicking `PLAY HUB` / `SEASON TABLE` after `MatchOver` so it cleanly resets the match instead of leaving the Win/Lose overlay in the background.

### Android & Multiplayer
- **Android Touch + Gamepad Splitscreen:** Player 1 can play using the on-screen touch controls while Players 2–4 join on connected gamepads.
- **Android Port Sync:** merged Bot V6 (`RLNN v4`), LAN Co-op & Versus, Free Play Auto-Pilot, and all replay/HUD/physics fixes into `port/android` (universal `armeabi-v7a` + `arm64-v8a` APK).

### Telemetry & Training Pipeline
- **RLPD v3 Match Recorder (`320 B/sample`):** records full match telemetry (score, clock, all 34 boost pads, ball spin, callouts, demos, large/small pad pickups, speed, goal speed/scorer, and edge-triggered events) plus `python/analyze_match_v3.py`.
- **Colab L4 Training Stack:** `python/train_v6_master.py`, `notebooks/train_v6_colab.ipynb`, and `python/eval_v5_ablation.py`.

## [v0.1.1] - 2026-12-28
- Added cross-platform UDP LAN Co-op & Versus multiplayer (auto-discovery + direct IP) for PC and Android.
- Fixed Windows Khronos KHR include directory and Android `sdkmanager` license handling in GitHub Actions release builds.

## [v0.1.0] - 2026-12-28
- Initial public release of **vroomGL** with Linux x64, Windows x64, and Android universal (`armeabi-v7a` + `arm64-v8a`) automated release builds.
- 120 Hz RocketSim-faithful physics, 4 arenas, 6 low-poly `.obj` car bodies with custom decals, Soccar / Heatseeker / Rumble / Season / Training Packs / Free Play, and neural bot support.
