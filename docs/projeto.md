# Projeto: equipe, apresentações, andamento, cronograma e estrutura

> Parte do manual técnico do projeto, movida do README (que agora é o relatório). Volte ao [README](../README.md).

## Frentes

| Frente | Membros | O que faz |
|---|---|---|
| **A: redes neurais** | Antonio (demo ao vivo) e Kauã (treinamento) | CNN do zero, ResNet-18 com transferência de aprendizado, Grad-CAM, FFT2 dos filtros aprendidos, demo na webcam |
| **B: métodos clássicos** | Yago e Luccas | Base comum de dados (`src/common/`), descritores Gabor, HOG, LBP e DCT, classificadores SVM e k-NN |

## Apresentações
1. Apresentação 1 – Tema e justificativa: [[link dos slides]](https://canva.link/ul9vfvoujlhpmmj)
2. Checkpoint 1 (13/11) – Motivação, contexto, metodologia e cronograma: slides no Canva (link acima); slides do ambiente da Frente A em [`reports/slides/checkpoint1-ambiente/`](../reports/slides/checkpoint1-ambiente/)
3. Checkpoint 2 – Preparação e limpeza dos dados: [`reports/slides/checkpoint2-dados/`](../reports/slides/checkpoint2-dados/)
4. Apresentação final – Resultados e **demonstração ao vivo** na webcam: (em preparação)

## Andamento

*Atualizado em 27/11/2026, início da semana 4.*

| Etapa | Situação |
|---|---|
| Base comum: download, limpeza, divisão, degradações e métricas (`src/common/`) | ✅ Pronta |
| CNN do zero e ResNet-18 na FER-2013 | ✅ Treinadas (validação) |
| Demo ao vivo (estabilidade, projetor, Grad-CAM, plano B) | 🟡 Pronta e testada com vídeo; falta o teste com câmera de verdade |
| HOG + SVM linear e linhas de base | ✅ Prontos (branch `classic/hog-svm`) |
| Gabor, LBP, DCT, k-NN e SVM RBF | ⏳ Semana 4 |
| Balanceamento de classes, Grad-CAM e FFT2 dos filtros | ⏳ Semana 4 |
| Testes de robustez (ruído, desfoque, resolução) | ⏳ Semana 4, na validação |
| Avaliação final no teste | ⏳ Semana 5, uma única vez por método |
| Vídeo no CK+ (CNN + LSTM) | ⏸️ Extra; o acesso ao CK+ ainda não chegou |

## Cronograma

| Semana | Período | Frente A (Antonio e Kauã) | Frente B (Yago e Luccas) |
|---|---|---|---|
| 1 | 06–12/11 | ✅ Ambiente PyTorch na RTX 5060 | ✅ Limpeza da FER-2013, `splits/`, `src/common/` |
| 2 | 13–19/11 | ✅ CNN do zero e ResNet-18 na FER-2013 | 🟡 Pré-processamento e descritores (HOG pronto) |
| 3 | 20–26/11 | ✅ Demo na webcam (vídeo no CK+ virou extra) | 🟡 SVM linear e linhas de base (k-NN pendente) |
| 4 | 27/11–03/12 | Balanceamento, Grad-CAM, FFT2, robustez e demo ao vivo | Gabor, LBP, DCT, k-NN, SVM RBF, robustez e tabela comparativa |
| 5 | 04–10/12 | Teste final, análise conjunta, slides e ensaio da demo | Teste final, análise conjunta, slides e relatório |

## Estrutura do repositório

```
src/common/    base comum (Frente B): dados, limpeza, degradações, métricas
src/cnn/       Frente A: datasets, modelos, laço de treino, scripts de treino, demo na webcam
src/classic/   Frente B: pré-processamento, descritores e classificadores
scripts/       download dos dados, verificação do ambiente, figuras
splits/        decisão de limpeza por imagem e folds do CK+ (versionados)
results/       métricas de cada execução, em JSON (versionados)
reports/       relatórios, figuras e slides
tests/         pytest (common, cnn, classic); rodam em CPU, sem os dados reais
```
