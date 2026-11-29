# Frente A: demo ao vivo (semana 4)

Relatório da etapa do branch `cnn/demo` (Antonio), em 29/11/2026. O objetivo era deixar a demo da webcam pronta para a apresentação final: estável, legível no projetor e à prova de falhas. A demo vai abrir a apresentação do CHK3. Checklist do dia e roteiro: [`docs/demo_checklist.md`](../docs/demo_checklist.md).

## 1. Resumo

- A demo passou de um laço simples (detecta, classifica, desenha) para uma aplicação de palco, com:
  - suavização das probabilidades e o rótulo "incerto";
  - rastreamento do rosto principal;
  - painel com as 7 barras;
  - Grad-CAM do quadro congelado;
  - troca de modelo e modo jogo;
  - reconexão da câmera e plano B com vídeo.
- **Desempenho em CPU** (notebook com i7-1355U, 16 GB, sem GPU NVIDIA): ResNet-18 a 17–20 FPS e CNN do zero a 32–34 FPS. A meta era de pelo menos 15.
- **Privacidade:** a demo não grava nada em disco nem usa a rede. Um teste garante isso.
- **Testes:** a suíte foi de 130 para **195 testes**, todos passando em CPU, sem câmera e sem baixar pesos.
- **Ainda falta** o teste com câmera de verdade, feito por pessoas (seção 5). Também falta medir o FPS na GPU e rodar com os checkpoints finais do Kauã.

## 2. O que mudou

| Arquivo | Conteúdo |
|---|---|
| `src/cnn/webcam_demo.py` | Reescrito. CLI, `DemoApp` (processa um quadro e trata as teclas) e `run` (laço principal, câmera ou vídeo, janela ou `--headless`). `preprocess_face` e `predict_frame` continuam com a mesma interface. |
| `src/cnn/demo_logic.py` | Lógica pura, sem janela nem disco: `crop_face`, `FaceTracker`, `ProbSmoother`, `decide_label`, `GameMode`. |
| `src/cnn/demo_render.py` | Monta a tela (vídeo + painel) com PIL, para ter acentos e fontes grandes. |
| `src/cnn/demo_crops.py` | Compara os recortes da câmera com a FER-2013 e calcula a margem implícita (seção 4). |
| `tests/cnn/test_demo_*.py`, `test_webcam_demo.py` | 65 testes novos (de 130 para 195), incluindo 27 de ponta a ponta. |
| `docs/demo_checklist.md` | Comando, teclas, checklist do dia, roteiro e passos manuais. |

Nada foi alterado em `src/common/`, nem em `datasets.py`, `engine.py`, `models.py`, `scripts/` ou `results/`.

### 2.1 Entrada e modelos
- A fonte é `--camera N` (padrão 0) ou `--video arquivo`. Com `--loop`, o vídeo do plano B repete.
- `--checkpoint` aponta por padrão para `checkpoints/resnet18_final.pt`. Se esse arquivo não existir e o usuário não tiver passado o argumento, a demo usa `checkpoints/resnet18.pt` e avisa no terminal.
- `--alt-checkpoint` funciona igual, com `cnn_scratch_final.pt` e queda para `cnn_scratch.pt`. Sem ele, a tecla `m` fica desativada e a tela avisa.
- Os dois modelos são carregados na inicialização, pelo `load_checkpoint` de `models.py`, sem baixar pesos.
- `--device` usa cuda se houver, senão cpu. `--headless` roda sem janela (testes e benchmark).

### 2.2 Estabilidade ao vivo
- **Rosto principal:** só o maior rosto é classificado, para ignorar a turma ao fundo. Com `--all-faces`, os outros também são classificados e desenhados finos, sem suavização.
- **Suavização:** média móvel exponencial das probabilidades, com `alpha = 2 / (smooth + 1)`.
- **"incerto":** aparece quando a maior probabilidade *suavizada* fica abaixo de `--min-conf`.
- **Rosto perdido:** se o Viola-Jones perde o rosto, a caixa e a última média ficam na tela por até 0,5 s, para não piscar. Depois de 1 s sem rosto, a suavização é zerada.
- **Outra pessoa:** a suavização também é zerada quando surge um rosto em outra posição, ou seja, quando a interseção sobre união (IoU) com a caixa anterior fica abaixo de 0,2.
- **Falhas não derrubam a demo:**
  - uma exceção ao classificar um quadro (por exemplo, uma caixa degenerada na borda) é registrada e a demo segue;
  - se a câmera falhar, a demo tenta reabrir por até 10 s e mostra "câmera desconectada, tentando reconectar...".

### 2.3 Recorte e transformação
- O recorte usa `crop_face(gray, caixa, margem)`: margem de cada lado, corte nas bordas e 48×48 com `INTER_AREA`.
- A transformação continua sendo `build_transform(mode, augment=False, size)`, a mesma da validação.
- Com a imagem espelhada, a classificação não muda de forma relevante, porque o treino usa espelhamento horizontal como aumento de dados.

### 2.4 Visualização para o projetor
- **Tela:** vídeo à esquerda e painel escuro à direita. `--fullscreen` abre em tela cheia e `--no-mirror` tira o espelhamento.
- **Resolução de desenho:** a tela é composta sempre a 720 px de altura (`--display-height`), e a janela amplia em tela cheia. Desenhar direto a 1080 px custava 30 ms por quadro (seção 3).
- **Caixa:** o rosto principal tem caixa grossa com o rótulo em português e a confiança, por exemplo "alegria 87%". O rótulo nunca cobre a faixa do modo jogo.
- **Painel:** 7 barras horizontais, sempre na mesma ordem (a da FER-2013), com a vencedora destacada em verde e em negrito.
- **Recorte:** num canto, o recorte 48×48 ampliado com a legenda "o que a rede vê". Com o quadro congelado, o Grad-CAM aparece ao lado.
- **Rodapé:** FPS, nome do modelo e uma linha de status (congelado, avisos).

### 2.5 Interação
| Tecla | Ação |
|---|---|
| `q` / `ESC` / fechar a janela | sai |
| `espaço` | congela o quadro e calcula uma única vez o Grad-CAM do rosto principal, com `explain.gradcam(model, x, target_class, explain.get_target_layer(model))`; de novo, volta ao vivo |
| `m` | alterna ResNet-18 ↔ CNN do zero e zera a suavização |
| `p` | modo jogo: sorteia uma emoção, 5 s para fazer a expressão, mostra acerto ou erro e o placar |

- **Caps Lock:** as teclas funcionam com ou sem ele.
- **Congelado:** `m` e `p` são ignorados e a tela pede "aperte espaço para voltar ao vivo". O relógio do jogo pausa enquanto a imagem está congelada.
- **Grad-CAM:** usa a classe vencedora da média suavizada. Sem rosto, a tela mostra "sem rosto para o Grad-CAM".
- **`explain.py` ainda não está na main.** A demo importa o módulo só quando o espaço é apertado. Se ele não existir ou falhar, a tela mostra "Grad-CAM indisponível" e a demo segue. Nos testes, ele é substituído por um stub com a mesma interface.

### 2.6 Comparação com o método clássico (pendente)
- O argumento `--compare-classic CAMINHO` já existe, e o painel já sabe desenhar duas barras por emoção (rede e clássico).
- A Frente B ainda não salva o modelo (`models/classic/`) nem expõe uma função de predição em `src/classic/`. Por isso a demo só avisa "comparação clássica pendente".
- Quando a função existir, basta ligar a chamada em `webcam_demo.py`. Nada de `src/classic/` foi reimplementado.

### 2.7 Privacidade
- A docstring do módulo afirma que a demo não grava quadros, recortes nem vídeo e não usa a rede.
- O teste `test_demo_e2e.py` roda a demo com `--headless` sobre um vídeo com rosto real: a astronauta do `skimage`, de domínio público.
  - O caminho completo roda: classificação, Grad-CAM com stub e modo jogo.
  - Durante a execução, ficam bloqueados `cv2.imwrite`, `cv2.VideoWriter`, `torch.save`, `np.save`, `PIL.Image.save` e `socket.connect`.
  - O teste compara a lista de arquivos do repositório e da pasta de trabalho antes e depois. Nenhum arquivo novo pode aparecer.
- O único script desta etapa que grava algo é o `demo_crops.py`, separado da demo:
  - por padrão, grava só a figura com imagens da validação;
  - a versão com recortes da câmera só é gravada com `--save-with-camera`, com aviso de que precisa da concordância de quem aparece e não pode ir para o git.

## 3. Desempenho

Vídeo sintético de 640×480, com 300 quadros e o rosto se movendo, feito com a foto da astronauta do `skimage` (domínio público). Checkpoints com **pesos aleatórios** da mesma arquitetura: o tempo não depende dos pesos. Os valores são o FPS médio de ponta a ponta (leitura, detecção, classificação e desenho da tela), em duas rodadas.

| Configuração (CPU, i7-1355U) | ResNet-18 | CNN do zero |
|---|---|---|
| **Padrão:** detector a 0,5×, detecção em todo quadro, tela a 720 px | **17,2–20,2** | **31,8–33,6** |
| Detector a 0,5×, a cada 2 quadros | 18,5–19,8 | – |
| Detector na imagem inteira (1,0×) | 13,5–14,5 | – |
| Tela composta a 1080 px | 14,0–15,3 | – |
| GPU (RTX 5060) | [PREENCHER] | [PREENCHER] |

Tempo de cada etapa num quadro (CPU ociosa):

| Etapa | ms |
|---|---|
| Viola-Jones na imagem inteira | 13,9 |
| Viola-Jones a 0,5× | 4,7 |
| ResNet-18 | 25,9 |
| CNN do zero | 5,4 |
| Desenho a 480 px | 12,8 |
| Desenho a 720 px | 21,7 |
| Desenho a 1080 px | 30,4 |

O que isso mostra:
- A meta de 15 FPS em CPU é atingida com folga só com o detector reduzido e a tela a 720 px. Os dois viraram padrão.
- Detectar a cada 2 quadros quase não ajuda, porque o detector reduzido já é barato. A opção continua existindo (`--detect-every`).
- Na GPU, a ResNet-18 deve cair para poucos milissegundos, e o limite passa a ser o desenho da tela.

## 4. Parâmetros escolhidos

| Parâmetro | Valor | Por quê |
|---|---|---|
| `--smooth` | 12 quadros | Dentro da faixa pedida (10 a 15). A 18 FPS, a média "esquece" em cerca de 0,7 s: reage a uma nova expressão sem tremer entre quadros. |
| `--min-conf` | 0,40 | Valor pedido. Com 7 classes, o acaso dá 14%; abaixo de 40%, a segunda opção costuma estar perto da primeira. |
| `--margin` | 0,1 (mantida) | Ver abaixo. |
| `--detect-scale` / `--detect-every` | 0,5 / 1 | Seção 3. |
| `--display-height` | 720 | Seção 3. |
| hold / reset | 0,5 s / 1 s | Valores pedidos. |

**Sobre a margem:**
- A margem ficou em 0,1 **provisoriamente**: esta máquina não tem a FER-2013 baixada, então a comparação não pôde ser feita aqui.
- O `demo_crops.py` foi feito para escolher a margem com um número, e não só no olho. Ele roda o mesmo Viola-Jones nas imagens da validação, ampliadas para 96×96, e mede a fração `f` do lado da imagem que a caixa do rosto ocupa.
- Como a FER-2013 já vem recortada, a margem que reproduz esse enquadramento na câmera é `m = (1/f - 1) / 2`. Por exemplo, `f = 0,83` dá `m = 0,1`.
- Para fechar a escolha, falta rodar `python -m src.cnn.demo_crops --video reserva.mp4 --show` na máquina com os dados. O comando imprime a mediana de `f` e a margem implícita, e mostra os recortes de 0,0, 0,1 e 0,2 ao lado de 20 imagens da validação.
- Grave só a figura da validação (`--out`, padrão `reports/figures/demo_crops_fer2013_val.png`). Registre o valor aqui e, se mudar, o padrão em `demo_logic.DEFAULT_MARGIN`.

## 5. Teste com câmera de verdade

**Ainda não feito.** É um passo manual, das pessoas da equipe; o Claude Code não abre a câmera. Roteiro:
1. Antonio e Kauã fazem as 7 expressões na frente da webcam, com `python -m src.cnn.webcam_demo --camera N --fullscreen`.
2. Anotar o que falha: luz, ângulo, distância, óculos, várias pessoas no fundo.
3. Ajustar `--smooth`, `--min-conf` e `--margin`.
4. Preencher a tabela abaixo.

| Situação | O que aconteceu | Ajuste |
|---|---|---|
| Luz de frente / contraluz | [PREENCHER] | [PREENCHER] |
| Distância (0,5 m, 1 m, 2 m) | [PREENCHER] | [PREENCHER] |
| Rosto de lado / inclinado | [PREENCHER] | [PREENCHER] |
| Óculos | [PREENCHER] | [PREENCHER] |
| Pessoas no fundo | [PREENCHER] | [PREENCHER] |
| As 7 expressões (quais o modelo acerta) | [PREENCHER] | [PREENCHER] |

O que já foi verificado sem câmera: o laço completo com vídeo, a detecção real (astronauta), a reconexão com uma câmera falsa que falha e volta, e o caminho de teclas em `--headless`. A janela (`imshow`, tela cheia, fechar pelo X) foi revisada por leitura, mas não executada.

## 6. Como foi feito

Pelo pipeline do repositório (`.claude/skills/pipeline`):
- **Produção:** dois agentes em paralelo. Um fez a lógica, o script de recortes e o laço principal; o outro fez o desenho da tela.
- **Validação:** aprovou com ressalvas, e as três ressalvas foram corrigidas:
  - `m` e `p` com a imagem congelada mudavam o estado sem aviso, e o relógio do jogo corria;
  - as teclas não respondiam com Caps Lock;
  - a recuperação da câmera desistia em 0,6 s.
  - A validação também apontou que o teste de privacidade não passava pelo caminho de classificação. Ele foi refeito com um rosto real.
- **Revisão visual das prévias:** pegou o rótulo do rosto cobrindo a faixa do modo jogo, também corrigido.
- **Teste final:** aprovado. São 195 testes, nenhum arquivo proibido alterado, nenhuma mídia ou peso no git e nenhum uso do split de teste.

## 7. Pendências

1. **Teste com câmera de verdade** (seção 5) e ajuste de `--smooth`, `--min-conf` e `--margin`.
2. **Margem medida na FER-2013** com `demo_crops.py`, na máquina com os dados (seção 4).
3. **FPS na GPU** (RTX 5060): `python -m src.cnn.webcam_demo --video reserva.mp4 --headless --device cuda --max-frames 300`. O FPS médio aparece no fim.
4. **Checkpoints finais:** quando `resnet18_final.pt` e `cnn_scratch_final.pt` estiverem no Drive, copiar para `checkpoints/`, rodar de novo e reajustar. Até lá, a demo usa os antigos e avisa.
5. **`explain.py` do Kauã:** quando chegar à main, conferir o Grad-CAM real na demo (espaço). Só então fazer o merge de `cnn/demo` na main, como combinado.
6. **Vídeo de reserva** (plano B), gravado por um membro. Fica no notebook e no Drive, nunca no git.
7. **Ensaiar na sala**, com o projetor, antes da semana 5.
8. **Comparação com o clássico** (`--compare-classic`): depende da Frente B salvar o modelo e expor a predição.
