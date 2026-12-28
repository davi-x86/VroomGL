# TODO — Rocket League Clone (C++20 / Linux)

## Física (Base pré-treino & Ports)
- [x] **Física fiel ao RocketSim / Rocket League:** flip torque (`260`/`224`) com integração pré-clamp (`5.5 rad/s`), Z-damping (`0.15s..0.65s`), pitchlock (`0.30s`), wavedash nativo, extra impulse carro-bola, `JUMP_MIN_TIME` (`0.025s`), powerslide analógico suave, força *sticky* realista em paredes/teto, auto-roll sem bounce e torque diferencial por roda.
- [ ] **Refinos de física (média prioridade):**
  - Curvas reais de **bump e demolição** (ângulo mais frontal `dot > ~0.7` e elevação vertical no alvo).
  - Remover dupla chamada de `ResolveBallArenaCollision` por tick.
  - Eliminar atraso de 1 tick no `has_world_contact` entre `StepCar` e `ResolveWorldCollisions`.
  - Ajustar altura da hitbox de coleta dos **boost pads** (`168 uu` → `~72 uu`).
  - Revisar transição de rampa chão→parede e trave do gol (`FLOOR_WALL_RADIUS` / `GOAL_POST_RADIUS`).

## IA & Gameplay
- [x] **Sorteio aleatório de time** (Azul / Laranja) nas partidas contra bots.
- [ ] **IA Neural com *Player Data* + RL/Self-Play (Google Colab MCP já instalado):**
  - **Fase 1:** Gravador binário leve de *player data* (`.rld`, 30/60 Hz) durante partidas reais.
  - **Fase 2:** Bridge headless de `rl_physics` para Python + treino **Behavioral Cloning (estilo humano)** e **PPO/Self-Play** em GPU no Google Colab.
  - **Fase 3:** Inferência neural em C++ puro zero-alloc (`nn_bot.*`, ~50 linhas, pesos `.bin` ~100 KB — fácil de reproduzir nos ports retrô).
- [ ] **Treinar/especializar as IAs para cada modo de jogo** (para não serem boas apenas no Futecarro/Soccar):
  - **Detector de Calor (Heatseeker):** posicionamento dedicado de goleiro/defesa aérea antecipada lendo a curva homing, redirects/demos no meio-campo e leitura de velocidade crescente.
  - **Rixa (Rumble):** timing avançado e combos por item (Freeze defensivo na linha do gol, Plunger/Haymaker em ângulos indefensáveis, Spikes com trajetória evasiva/aérea, Magnetizer em dribles, Swapper/Boot/Disruptor táticos).
  - **Futecarro (Soccar):** refinamento contínuo de mecânicas SSL (speedflip, double taps, flip resets, backpost rotation).

## Mapas, Menus, Controles & Áudio
- [x] **Jardim Futura (Futura Garden)** com curvas reais da física (`R = 256` chão-parede, `R = 512` cantos e parede-teto) visíveis.
- [x] **Seletor de mapas e 4 arenas com cenários 3D próprios** (*Futura Garden*, *DFH Stadium*, *Neo Tokyo*, *Utopia Coliseum*).
- [x] **Packs de treino guiado** (*Free Play*, *Striker*, *Goalie*, *Aerial*).
- [x] **Menus repaginados** (Menu Principal com carro 3D ao vivo, Menu de Pausa separado, **Training / Free Play**, **Tela de Créditos** + `THIRD_PARTY_LICENSES.md`).
- [x] **Suporte completo a controle (Xbox, PlayStation e Nintendo via `SDL_GameController`)** na UI e gameplay + **ícones vetoriais dos botões na UI** (rodapé, Controles e HUD in-game).
- [ ] **DirectInput (API legada de controles):** discutir e avaliar separadamente mais para frente por ser uma API mais sensível.
- [x] **Overhaul de Áudio + Polimento de Juice** (17 `.wav` reais, som da bola reforçado, supersônico sub-bass grave, FOV brusco no supersônico, bola explode e some no gol, boost centralizado, faíscas quentes laranja/dourado, trilhas supersônicas e camera shake).
- [ ] Polimento opcional de áudio (filtro low-pass / *release tail* no motor e boost).

## Cosméticos & Modelos 3D
- [x] Modelos 3D low-poly reais (`.obj` + `.mtl`) para os 6 carros (Takumi RX-T, Fennec, Octane v2, Dominus, Breakout, Plank) e sistema de adesivos personalizados por gabarito UV.
- [ ] Novas rodas 3D mais detalhadas, mais carrocerias e adesivos extras.

## Ports Retrô (Núcleo compartilhado `rl_physics` + `rl_ai` + `rl_game`)
- [ ] **Rocket League Floppy Edition (≤ 1.44 MB — Disquete 3.5" / Windows XP x86):**
  - Binário Win32 (`i686-w64-mingw32` / MSVC XP toolset) usando **Win32 API + OpenGL 1.1/1.4 + WinMM (`waveOut`)** sem depender de SDL2/DLLs externas (tudo estático e comprimido em ≤ 1.44 MB, ex.: `-Os -flto -s` + UPX).
  - Áudio 100% procedural em tempo real (sem WAVs de 1.7 MB em disco) + malhas 100% procedurais low-poly em código (sem `.obj`/texturas externas).
- [ ] **Rocket League 64** *(Nintendo 64 — `libdragon` + `tiny3d`, LOD ~150–200 tris/carro, TMEM 4 KB, 60 Hz)*
- [ ] **Rocket League GX** *(GameCube / Wii — `devkitPPC` + `libogc` + GX, 60 FPS 480p, decals do cartão SD)*
- [ ] **Rocket League GS** *(PlayStation 2 — `ps2sdk` + GS/VU1, 60 FPS, decals 256×256 CLUT, DualShock 2)*
  - **Modo CD Jukebox (100% residente em RAM):** após carregar o jogo inteiro nos 32 MB de RAM, permitir abrir a bandeja do PS2 e colocar qualquer Audio CD (`libcdvd` + `audsrv`) para tocar as faixas ao vivo na partida + hash do TOC estilo *Monster Rancher* gerando uma pintura/adesivo exclusivo por CD!
- [ ] **Kits / Skins Exclusivas por Detecção de Save do Console (Memory Card / NAND):**
  - **PS2 (`mc0:/` / `mc1:/`):** detectar save de **PaRappa the Rapper 2** (`BASCUS-97167` / `BESCES-50408` / `BISCPS-15017`) para desbloquear **Kit PaRappa** (adesivo pop-art + topper gorro laranja com sapo + boost musical), e outros clássicos de PS2 (GT4, GTA SA, GoW, SotC).
  - **GameCube / Wii:** detectar saves no Memory Card / Wii NAND (ex.: F-Zero GX, Mario Sunshine, Wind Waker, Mario Kart) + **Easter Egg do SD Card Android no Wii**: ao detectar pastas `sd:/Android` ou `sd:/DCIM`, exibir o aviso *"TEMOS UM INTRUSO NO SD CARD!"* e desbloquear o **Kit Secreto Bugdroid**!
  - **N64:** detectar saves no Controller Pak / EverDrive (ex.: Star Fox 64, Mario Kart 64).


## IA / Treino (V5+)
- [ ] Aproveitar referência de *state setters* do **RocketSim** (`ZealanL/RocketSim`, MIT) para o treino PPO da IA (além de *state setter* com os gols reais dos `.rldata` do player).
