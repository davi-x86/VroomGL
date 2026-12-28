=== COMO CRIAR ADESIVOS PERSONALIZADOS (CUSTOM DECALS) ===

1. Abra o gabarito do seu carro em decals/templates/ (ex: template_takumi_rxt.png)
   no GIMP, Krita, Photopea ou qualquer editor de imagem com suporte a transparencia (RGBA).

2. Mapa dos 4 quadrantes (512x512 px):
   - Superior Esquerdo : CAPO & TETO (frente do carro apontando PARA CIMA)
   - Inferior Esquerdo : LATERAL ESQUERDA (frente apontando para a direita)
   - Inferior Direito  : LATERAL DIREITA  (frente apontando para a esquerda)
   - Superior Direito  : FRENTE (topo), TRASEIRA (meio), AEROFOLIO/WING (baixo)

3. Crie uma nova camada TRANSPARENTE por cima do gabarito e desenhe seu adesivo!
   - Areas com Alpha = 0 (transparentes) mostram a pintura do carro por baixo.
   - Areas pintadas (Alpha > 0) aparecem com as cores exatas da sua arte!

4. Oculte a camada do gabarito e exporte como PNG (ou BMP/TGA 24/32-bit) na pasta:
   decals/custom/   (ex: decals/custom/meu_bugdroid.png)

5. Dentro do jogo, abra a GARAGE e clique em 'RELOAD CUSTOM DECALS' — seu adesivo
   aparece na hora no carro 3D girando!
