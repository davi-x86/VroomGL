# VroomGX — Nintendo Wii Roadmap & Checklist

Checklist oficial do port nativo de Nintendo Wii (`port/vroomgx` — 100% `libogc`, zero SDL, zero telemetria).

> **Diretriz Visual Global dos Ports:** Todo port de console deve ter **cara de jogo comercial oficial da sua geração**, explorando o hardware nativo ao máximo (sem visual "pelado" ou genérico):
> - **Wii (GX/TEV):** visual comercial de Wii/era PS2-Y2K — UI glossy 4:3 CRT-safe, Miis/Licenças, iluminação especular em hardware (`GX_AF_SPEC`), texturas procedurais no gramado/estádio, TEV multi-estágio (reflexo metálico/rim nos carros) e luzes dinâmicas (`GX_LIGHT0..7`).
> - **Geração 7+ (ex.: Xbox 360 / WinXP):** shaders completos (HLSL/GLSL), shadow mapping real, specular/rim/pearlescent, bloom/pós-processamento, decais e estádios completos.
> - **Retrô (PS2 / N64):** estética fiel e caprichada de lançamento comercial de cada console.

## 1. Interface & Menu (4:3 / Estilo Y2K & PS2)
- [ ] **Main Menu no `gx_renderer` (640×480, 4:3)**
  - [ ] Fundo ao vivo com câmera orbitando o carro na arena (ou partida bot vs. bot ao fundo)
  - [ ] Safe area de ~90% pensada para TV de tubo (CRT)
  - [ ] Botões inclinados em paralelogramo com efeito glossy (gradiente de vértice no GX), sombra deslocada e destaque animado no item selecionado
  - [ ] Rodapé fixo com guia de botões: `(A) SELECT`, `(B) BACK`, `(START) QUICK MATCH`
  - [ ] Efeitos sonoros de navegação (tick metálico, confirmação e retorno) e transição rápida para a partida

## 2. Sistema de Save & Licenças (Estilo Mario Kart Wii)
- [ ] **Arquitetura `SaveManager` com dois backends**
  - [ ] SD / USB (`sd:/apps/vroomgx/save.dat`) como padrão para o Homebrew Channel (`.dol`)
  - [ ] NAND (`/title/00010000/<TITLE_ID>/data/save.dat` via ISFS) para o futuro build `.wbfs` / `.wad`
  - [ ] Integridade garantida com `magic` (`'VRMX'`), `version` e `crc32`
  - [ ] Gravar apenas em eventos fechados (fim de partida, criação/deleção de perfil ou mudança na garagem)
- [ ] **4 Slots de Licença (`LicenseSlot`) em um único arquivo**
  - [ ] Tela de **Select License** 4:3 antes do menu principal
  - [ ] Backup dos **74 bytes brutos** do Mii dentro do slot para não quebrar o save se o Mii for apagado do console
  - [ ] Suporte para cada jogador carregar sua própria licença no Split-Screen local

## 3. Integração com Miis
- [ ] **Parser do `RFL_DB.dat` (`/shared2/menu/FaceLib/RFL_DB.dat`)**
  - [ ] Leitura de `mii_id`, nome (UTF-16 → ASCII simples), `fav_color` e bytes brutos
  - [ ] Fallback com perfis padrão caso o arquivo não exista (ex.: Dolphin sem NAND configurada)
- [ ] **Uso dos Miis no jogo**
  - [ ] Cor favorita do Mii aplicada automaticamente na pintura do carro
  - [ ] *(Futuro)* Retrato 2D na UI de licença / placar
  - [ ] *(Futuro)* Cabeça 3D simples / bobblehead como acessório de teto ou piloto dentro do carro

## 4. Modo Carreira & Garagem
- [ ] **Progressão por Ranks / Ligas**
  - [ ] Bronze → Prata → Ouro → Platina / Diamante (escalando a dificuldade dos bots analíticos já existentes)
  - [ ] XP e pontos por vitória, gol, defesa e hat-trick
- [ ] **Desbloqueios via bitmask (`uint32_t`)**
  - [ ] Cores & acabamentos: baixo custo no GX (vertex color / material)
  - [ ] Rodas: aros/cilindros trocáveis na renderização
  - [ ] Acessórios / toppers: chapéu, spoiler, coroa ou antena em offset fixo
  - [ ] Carros: começar com 1 padrão e liberar mais 2–3 chassis marcantes (Muscle, Buggy/SUV, Supercarro)

## 5. Modos de Jogo & Multiplayer
- [x] **Heatseeker e Rumble no Wii** *(concluído na Fase 4 — ferramentas 3D + replays + HUD + `GX_LIGHT2` neon + Beach Ball)*
- [ ] **Split-Screen até 4 jogadores** (suporte simultâneo a controles de GameCube e Wiimote)

## 6. Visual Comercial de Wii (Hardware GX / TEV)
- [ ] **Texturas procedurais no GX (`GXTexObj`)**
  - [ ] Gramado com faixas/micro-textura e linhas nítidas de estádio
  - [ ] Reflexo / env-map metálico simples via `GX_TG_NRM` + TEV multi-estágio na lataria dos carros
- [ ] **Iluminação & Sombras no Flipper/Hollywood**
  - [ ] Luz especular em hardware (`GX_AF_SPEC`) nos carros e na bola
  - [ ] Sombras projetadas nítidas dos carros e da bola + iluminação dourada de Overtime
  - [ ] **Lens Flare nativo via `GX_PeekZ`** no sol, refletores do estádio e explosão de gol
  - [ ] Cenário exterior / arquibancadas low-poly ao redor da arena (cara de estádio de verdade)

## 7. Empacotamento & Distribuição
- [ ] **Pacote Homebrew Channel (`.dol`)**
  - [ ] Estrutura `apps/vroomgx/` com `boot.dol`, `meta.xml` e `icon.png`
- [ ] **Build `.wbfs` / `.wad`**
  - [ ] Ativar o backend de save na NAND (ISFS)
  - [ ] Gerar `banner.bin` próprio para aparecer corretamente no Data Management do Wii Menu
