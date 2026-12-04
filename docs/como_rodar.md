# Como rodar

> Parte do manual técnico do projeto, movida do README (que agora é o relatório). Volte ao [README](../README.md).

## Frente A: treinos e demo

```powershell
# Treinos (cerca de 6 min cada na RTX 5060); gravam checkpoints/ e results/
.venv\Scripts\python -m src.cnn.train_scratch
.venv\Scripts\python -m src.cnn.train_resnet

# Execução rápida para conferir se tudo roda (2 lotes por época)
.venv\Scripts\python -m src.cnn.train_scratch --epochs 1 --limit-batches 2 --results-dir $env:TEMP\r --ckpt-dir $env:TEMP\c

# Demo na webcam (tecla q para sair)
.venv\Scripts\python -m src.cnn.webcam_demo                      # resnet18_final.pt (ou resnet18.pt)
.venv\Scripts\python -m src.cnn.webcam_demo --checkpoint checkpoints\cnn_scratch.pt --camera 1
```

Opções, decisões e resultados detalhados: [`reports/frente_a_modelos.md`](../reports/frente_a_modelos.md).

## Frente B: métodos clássicos

```bash
python -m src.classic.train_classic                       # HOG + SVM linear, C escolhido na validação
python -m src.classic.train_classic --features pixels     # linha de base: pixels brutos + SVM linear
python -m src.classic.train_classic --model majority      # linha de base: classe majoritária
```

Os scripts de treino nunca carregam o teste. Os hiperparâmetros são escolhidos na validação.

## Demo ao vivo (apresentação final)

`.venv\Scripts\python -m src.cnn.webcam_demo --camera 1 --fullscreen` (plano B: `--video arquivo.mp4 --loop`). Viola-Jones, recorte 48×48, ResNet-18 com média móvel das probabilidades e barras das 7 emoções; abaixo de 40% de confiança mostra "incerto".
Teclas: `q` sai, `espaço` congela e mostra o Grad-CAM, `m` alterna ResNet-18 / CNN do zero, `p` modo jogo.
FPS: ResNet-18 17–20 e CNN do zero 32–34 em CPU (notebook com i7-1355U); GPU [PREENCHER: FPS na RTX 5060].
A demo não grava nada em disco nem usa a rede. Checklist do dia e roteiro: [`docs/demo_checklist.md`](demo_checklist.md).
