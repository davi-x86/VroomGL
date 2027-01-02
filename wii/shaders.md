# VroomGX — Capacidades Gráficas, Pipeline GX/TEV & Diretriz de Shaders

Guia técnico do que o hardware real do **Nintendo Wii** (**CPU Broadway 729 MHz**, **24 MB MEM1 + 64 MB MEM2**, **GPU Hollywood/GX 243 MHz**, **3 MB EFB**) consegue entregar a **60 FPS cravados**, e como traduzir cada técnica de shader moderno para o pipeline nativo **GX + TEV**.

---

## 1. O que o Nintendo Wii consegue fazer a 60 FPS

O Wii não usa shaders programáveis livres (HLSL/GLSL), mas possui o **TEV (Texture Environment)** de até **16 estágios configuráveis por pixel** + **8 luzes de hardware** + **cópia rápida do EFB para textura (Render-to-Texture)**. É o mesmo hardware que entregou *Mario Kart Wii* e *Super Mario Galaxy* a 60 FPS.

### Efeitos suportados em hardware (alto impacto visual, baixo custo de CPU)
1. **TEV Multi-Estágio ("quase-shader" por pixel):**
   - Combina texturas procedurais (`GXTexObj`), cores de vértice, iluminação de hardware (`GX_COLOR0`), brilho especular (`GX_COLOR1`), rim lighting e emissivo em múltiplos estágios.
2. **Reflexo Metálico / Pintura Glossy nos Carros (`Env-Map` em hardware):**
   - Usa `GX_SetTexCoordGen(GX_TEXCOORD0, GX_TG_MTX2x4, GX_TG_NRM, GX_TEXMTX0)` com uma textura esférica procedural (sky/stadium reflection) misturada no TEV sobre a pintura do time ou cor favorita do Mii.
3. **Iluminação Especular Real + até 8 Luzes Dinâmicas (`GX_LIGHT0..7`):**
   - `GX_LIGHT0` / `GX_LIGHT1`: luz solar principal + preenchimento do estádio.
   - `GX_LIGHT2..7`: luzes pontuais dinâmicas reais com atenuação por distância (`GX_InitLightDistAttn`) — bola neon do **Heatseeker**, explosão de gol, flashes de poderes do **Rumble** e iluminação dourada de **Overtime**.
   - Canal de cor especular separado (`GX_AF_SPEC` no canal 1) para highlights metálicos nítidos na lataria e na bola.
4. **Texturas Procedurais + Mipmaps + Filtro Trilinear (`GX_LIN_MIP_LIN`):**
   - Gramado com listras de corte, micro-textura de fibra e marcações nítidas.
   - Paredes da arena com padrão de grade/vidro iluminado e bordas de gol.
   - Texturas geradas em RAM no boot (sem precisar de dezenas de MB de assets em disco).
5. **Bloom / Glow Real via EFB Copy (Pós-processamento clássico do Wii):**
   - Copia o EFB em resolução reduzida (`1/4` ou `1/2`, formato `GX_TF_RGB565`) via `GX_CopyTex(..., GX_FALSE)`, aplica threshold/brilho no TEV e desenha um quad fullscreen em **additive blend** (`GX_BL_SRCALPHA, GX_BL_ONE`) com leve blur de 2–4 taps — mesmo truque usado em *Super Mario Galaxy* e *Twilight Princess*.
6. **Sombras Projetadas Nítidas:**
   - Blob-shadows texturizadas com gradiente radial suave (custo mínimo) **ou** sombra projetada real via **Render-to-Texture (EFB copy)** projetada no chão sob os carros e a bola.
7. **Lens Flare Nativo via `GX_PeekZ` (Oclusão em hardware):**
   - Projeta a posição 3D do sol, dos refletores do estádio (e flashes de gol/Heatseeker) para 2D e lê o Z-buffer direto do EFB com `GX_PeekZ(x, y, &z)` para checar oclusão em 1 pixel (com fade temporal suave).
   - Desenha 4–6 sprites/anéis/estrelas radiais (`64×64` procedural) ao longo do eixo luz → centro da tela em **additive blend** (`< 0.05 ms` por frame).
8. **Estádio Exterior Completo em Display Lists:**
   - Arquibancadas, refletores, torres, banners e sky dome em Display Lists pré-compiladas (`GX_CallDispList`): o GX processa ~20–40 mil triângulos por frame tranquilamente com zero custo de CPU por vértice.
9. **Saída de Vídeo:**
   - **480p (640×480)** em **4:3 (CRT-safe 90%)** ou **16:9 anamórfico** (`CONF_GetAspectRatio()`).

### Features Nativas do Console que acompanham o visual
- **Split-Screen até 4 jogadores** (`GX_SetViewport` / `GX_SetScissor` + `PAD 0..3` / `WPAD 0..3`).
- **Miis reais do console** (`/shared2/menu/FaceLib/RFL_DB.dat`) — nome, cor favorita aplicada no carro, retrato 2D / bobblehead 3D.
- **Saves nativos** em SD/USB (`libfat`) ou NAND (`ISFS`) + **4 licenças** + **Carreira & Garagem**.
- **Áudio 3D surround nativo (`AESND` + thread `LWP`)** e **vibração tátil real** (`PAD_ControlMotor` / `WPAD_Rumble`).

---

## 2. Limites Reais do Hardware (Orçamento de 60 FPS)

| Recurso | Limite Real do Wii | Regra no VroomGX |
|---|---|---|
| **Resolução / EFB** | 640×480, 3 MB EFB interno | Evitar overdraw excessivo de transparência (paredes opacas ou 1 única camada translúcida; partículas dosadas). |
| **Shaders** | Sem HLSL/GLSL livre | Implementar todos os materiais via combinações fixas de **TEV stages + TexGens**. |
| **CPU Broadway** | 729 MHz PowerPC 750 | Física 120 Hz + bots analíticos Bronze→SSL com atualização escalonada em 3v3; sem redes neurais pesadas nem telemetria. |
| **RAM** | 24 MB MEM1 + 64 MB MEM2 | Alocar `MatchManager`/`PhysicsWorld` na heap; manter Display Lists enxutas e texturas procedurais compactas (`CMPR` / `RGB565` / `I8`). |
| **VSync / GX Order** | Pipeline assíncrono GP | Sempre chamar `GX_CopyDisp` **antes** de `GX_DrawDone()` para frame pacing liso de 60 FPS. |

---

## 3. Mapa de Materiais / Pipelines TEV Planejados (VroomGX)

| Material | Estágios TEV | Técnica GX |
|---|---|---|
| **Gramado da Arena** | 2 estágios | Textura procedural de faixas + micro-grama (`GX_REPEAT`, mipmap) × iluminação difusa (`GX_LIGHT0..2`). |
| **Paredes / Estádio** | 1–2 estágios | Display List estática opaca + textura de grade/hexágono sutil + luzes dinâmicas (`GX_LIGHT2`). |
| **Lataria dos Carros** | 2–3 estágios | Cor do time/Mii × difusa + `Env-Map` esférico (`GX_TG_NRM`) + canal especular (`GX_AF_SPEC`) para acabamento glossy/metálico. |
| **Bola Heatseeker Neon** | 1–2 estágios | Ambient neon elevado + TEV tint dinâmico (Branco → Ciano/Laranja → Magenta) + 2 cascas esféricas aditivas + `GX_LIGHT2` pontual iluminando a arena. |
| **Bloom Pós-Processo** | 1 estágio | EFB copy `160×120` → threshold no TEV → quad aditivo fullscreen. |
| **Lens Flare (Sol / Refletores)** | 1 estágio | Oclusão via `GX_PeekZ` no EFB + 4–6 sprites radiais aditivos no eixo luz → centro da tela. |
| **UI 4:3 Y2K / PS2** | 1 estágio | Paralelogramos com gradiente vertical de vértice (efeito glossy) + sombra deslocada em `GX_VTXFMT1`. |

---

## 4. Diretriz Comparativa para Outros Consoles

Todo port do VroomGL deve parecer um **jogo comercial oficial da sua geração**:

- **N64 (`port/vroom64`):** low-poly nítido, gouraud shading, texturas filtradas clássicas e HUD retrô (estilo *Rush 2049* / *Mario Kart 64*).
- **PS2 (`port/vroomgs`):** visual era PS2 vibrante, env-map/specular no GS, trails aditivos e UI Y2K (estilo *Burnout 3*).
- **Wii (`port/vroomgx`):** TEV multi-estágio, env-map metálico, luzes dinâmicas em hardware, bloom EFB, Miis/Licenças e 60 FPS (estilo *Mario Kart Wii*).
- **Windows XP / Xbox 360 (futuro):** shaders completos (HLSL SM 3.0 / GLSL), **shadow mapping real**, Fresnel/specular/pearlescent, bloom/HDR pós-processado, decais e estádios completos (cara de lançamento AAA da geração 7).
