# Reconhecimento de emoções em imagens faciais: redes neurais convolucionais × descritores clássicos

**INF0413 – Processamento de Sinal e Imagem (UFG, 2026-2, Prof. Aldo Díaz)**

Equipe: Antonio H. Q. V. Lopes (202503993), Kauã L. Sandes (202504016), Luccas J. R. Clemente (202504019) e Yago L. Coqueiro (202504028). Frente A (redes neurais): Antonio e Kauã. Frente B (métodos clássicos e base comum): Yago e Luccas.

Manual técnico (instalação, dados, como rodar, andamento): [`docs/`](docs/). Slides: [`reports/slides/`](reports/slides/).

## Resumo

Reconhecer automaticamente a emoção de um rosto tem aplicações em saúde, acessibilidade e interação humano-computador. Tratamos a imagem do rosto como um sinal 2D e comparamos duas formas de extrair padrões dele: redes neurais convolucionais, cujos filtros de convolução são aprendidos (uma CNN treinada do zero e uma ResNet-18 pré-treinada no ImageNet), e descritores projetados à mão (Gabor, HOG, LBP e DCT) com SVM e k-NN. As duas abordagens usam os mesmos dados (FER-2013, 7 emoções), a mesma limpeza, a mesma divisão e as mesmas métricas. No teste, a ResNet-18 alcança [PREENCHER: acurácia no teste da ResNet-18] de acurácia, contra [PREENCHER: acurácia do melhor método clássico no teste] do melhor método clássico. [PREENCHER: uma frase sobre a robustez a ruído, desfoque e resolução]. Os mapas de Grad-CAM e o espectro (FFT2) dos filtros aprendidos mostram [PREENCHER: o que a interpretação mostrou]. O modelo roda ao vivo numa webcam a cerca de 18 FPS em CPU.

## 1. Introdução

**Motivação.** As emoções orientam a comunicação humana, e o rosto é a sua principal vitrine. Por trás dos sistemas que reconhecem expressões estão operações estudadas na disciplina: filtragem, convolução 2D, detecção de bordas e análise em frequência.

**Revisão bibliográfica.** Ekman e Friesen (1971) propuseram as emoções básicas que, com o neutro, formam as 7 classes usadas aqui. Os métodos clássicos detectam o rosto com Viola e Jones (2004) e o descrevem com filtros de Gabor (Lyons et al., 1998), LBP (Shan et al., 2009), HOG (Dalal; Triggs, 2005) ou DCT (Ahmed et al., 1974), sobretudo em bases posadas e controladas. Na FER-2013, Goodfellow et al. (2015) estimam a acurácia humana em cerca de 65%. Em bases "do mundo real", as redes profundas viraram o padrão (Li; Deng, 2022): uma VGG ajustada chega a 73,3% no teste da FER-2013 (Khaireddin; Chen, 2021). Usamos a ResNet (He et al., 2016) e interpretamos com Grad-CAM (Selvaraju et al., 2017).

**Objetivos.** (1) Treinar redes convolucionais para as 7 emoções e compará-las com descritores clássicos nas mesmas condições; (2) aplicar convolução 2D, filtros de Gabor, gradientes e transformadas (FFT2/DCT) na extração de características; (3) analisar a robustez a ruído, desfoque e baixa resolução (amostragem); (4) interpretar o que a rede aprendeu (Grad-CAM e espectro dos filtros da primeira camada); (5) demonstrar o modelo ao vivo numa webcam.

## 2. Dados

A **FER-2013** (Goodfellow et al., 2015) tem 35.887 rostos 48×48 em cinza, já recortados, com 7 classes desbalanceadas (nojo é a mais rara). Usamos a divisão oficial: treino (28.709), validação (PublicTest, 3.589) e teste (PrivateTest, 3.589). A limpeza mexe só no treino: saem duplicatas, cópias de imagens da validação ou do teste (vazamento), rótulos conflitantes e imagens quase constantes, e o treino fica com 26.911 imagens (1.798 removidas, 703 por vazamento). Validação e teste ficam intactos, para comparar com a literatura ([`reports/data_cleaning.md`](reports/data_cleaning.md), [`docs/dados.md`](docs/dados.md)). O **CK+** (Lucey et al., 2010), previsto como base de vídeo, não chegou a tempo.

## 3. Metodologia

**Comparação justa.** As duas frentes usam os mesmos dados, limpeza, degradações e métricas (`src/common/`). Os hiperparâmetros são escolhidos só na validação, e o teste é usado uma única vez por método, na avaliação final.

**Redes (Frente A).** Uma `SmallCNN` (3 blocos convolucionais de 64, 128 e 256 canais, 3,5 M de parâmetros, entrada 48×48) e uma ResNet-18 com pesos do ImageNet (cinza repetido em 3 canais, 224×224; primeiro só a última camada, depois a rede inteira). Adam com parada antecipada pela perda de validação, aumento de dados (espelhamento, rotação de ±10°, recorte), precisão mista e seed 42. Na ResNet-18 final, amostragem balanceada por classe (`WeightedRandomSampler`) e agendador cosseno; na CNN do zero, nenhum dos dois, porque com a amostragem ela não convergiu.

**Clássicos (Frente B).** Equalização de histograma e filtro gaussiano (Gonzalez; Woods, 2010); descritores HOG, Gabor (média e variância por filtro), LBP uniforme por blocos e DCT 2D (baixas frequências); SVM linear, SVM RBF com PCA e k-NN.

**Robustez e interpretação.** Ruído gaussiano (σ = 5, 10, 20), desfoque (núcleo 3, 5, 7) e redução de resolução (48 → 24 e 12 → 48). Grad-CAM na última camada convolucional e FFT2 dos filtros da primeira camada, comparados com os de Gabor. Métricas: acurácia, F1 por classe e macro, matriz de confusão e tempo.

## 4. Resultados

**Tabela 1.** Todos os métodos na FER-2013. As colunas de teste vêm da avaliação final, sem degradação; as de validação, do desenvolvimento ([`results/`](results/)).

| Método | Frente | Acurácia (teste) | F1 macro (teste) | Acurácia (val.) | F1 macro (val.) | Inferência |
|---|---|---|---|---|---|---|
| Classe majoritária | B | [PREENCHER] | [PREENCHER] | 0,249 | 0,057 | — |
| Pixels + SVM linear | B | [PREENCHER] | [PREENCHER] | 0,352 | 0,255 | 0,06 ms (CPU) |
| HOG + SVM linear | B | [PREENCHER] | [PREENCHER] | 0,405 | 0,332 | 1,22 ms (CPU) |
| Gabor + [PREENCHER: classificador] | B | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] |
| LBP + [PREENCHER: classificador] | B | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] |
| DCT + [PREENCHER: classificador] | B | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] |
| [PREENCHER: melhor descritor] + k-NN | B | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] | [PREENCHER] |
| CNN do zero (48×48) | A | [PREENCHER] | [PREENCHER] | 0,660 | 0,551 | 0,05 ms (GPU) |
| **ResNet-18 (ImageNet, 224×224)** | A | [PREENCHER] | [PREENCHER] | **0,685** | **0,663** | 0,28 ms (GPU) |

<img src="reports/figures/robustez_fer2013_test.png" width="480" alt="Robustez">

**Figura 1.** Acurácia no teste em função do nível de ruído, desfoque e redução de resolução, para cada método. [PREENCHER: leitura da figura em uma frase].

<img src="reports/figures/gradcam_resnet18_val.png" width="480" alt="Grad-CAM">

**Figura 2.** Grad-CAM da ResNet-18 em imagens da validação, uma por emoção. [PREENCHER: onde a rede olha (boca, olhos, sobrancelhas) e um erro típico].

**Demo ao vivo** ([`docs/demo_checklist.md`](docs/demo_checklist.md)). Viola-Jones, recorte 48×48, ResNet-18 e média móvel das probabilidades, com "incerto" abaixo de 40% de confiança; 17–20 FPS em CPU (i7-1355U) e [PREENCHER: FPS na RTX 5060] na GPU, sem gravar nada em disco.

## 5. Discussão

Na validação, as redes ficam mais de 25 pontos de acurácia acima do melhor clássico testado até agora (HOG + SVM) [PREENCHER: confirmar no teste e comentar Gabor, LBP e DCT]. A transferência do ImageNet ajuda mesmo em cinza 48×48: a ResNet-18 ganha 2,7 pontos de acurácia e 0,11 de F1 macro sobre a CNN do zero. Nojo é a classe mais difícil (a CNN do zero nunca a prevê; a ResNet-18 acerta 32 de 56 na validação), e as confusões principais (medo ↔ tristeza, tristeza ↔ neutro, raiva ↔ tristeza) são expressões sutis em 48×48. Robustez: [PREENCHER: qual abordagem degrada menos e com qual degradação, ligando com ruído e amostragem (labs le03 e le04)]. Filtros aprendidos × Gabor: [PREENCHER: o espectro dos filtros da primeira camada parece com o banco de Gabor?].

**Nojo.** A amostragem balanceada subiu o F1 do nojo da ResNet-18 de 0,45 para 0,63 (pesos na perda pioraram tudo). Acrescentar as fotos posadas do KDEF (Lundqvist; Flykt; Öhman, 1998) piorou (Tabela 2): a rede acha mais nojos, mas erra mais, provavelmente pela diferença de domínio (KDEF mais escuro e menos nítido em 48×48). O modelo final usa só a FER-2013 ([experimento](https://github.com/KauaSandes/seminario-reconhecimento-emocoes/tree/cnn/kdef-nojo/reports/experiments/kdef_nojo_resnet18_sampler)).

**Tabela 2.** ResNet-18 com amostragem balanceada, validação da FER-2013.

| Treino | Acurácia | F1 macro | F1 nojo | Recall / precisão nojo |
|---|---|---|---|---|
| **FER-2013 (final)** | **0,660** | **0,641** | **0,63** | 0,57 / **0,70** |
| + nojo do KDEF | 0,645 | 0,622 | 0,59 | 0,64 / 0,54 |
| + KDEF inteiro | 0,641 | 0,621 | 0,59 | 0,64 / 0,54 |

### 5.1 Objetivos propostos × alcançados

| Objetivo (Introdução) | Status | Evidência |
|---|---|---|
| 1. Redes × clássicos nas mesmas condições | [PREENCHER] (hoje parcial: só validação) | Tabela 1 |
| 2. Convolução, Gabor, gradientes, FFT2/DCT | [PREENCHER] (hoje parcial: só HOG) | Tabela 1 |
| 3. Robustez a ruído, desfoque e resolução | [PREENCHER] (hoje não alcançado) | Figura 1 |
| 4. Interpretar a rede (Grad-CAM, FFT2) | [PREENCHER] (hoje não alcançado) | Figura 2; [PREENCHER: fig. FFT2] |
| 5. Demo ao vivo na webcam | [PREENCHER] (hoje parcial: testada com vídeo) | Seção 4 |
| Extra: vídeo no CK+ (CNN + LSTM) | não alcançado (sem acesso ao CK+) | Seção 2 |

### 5.2 Comparação com a literatura

| Trabalho | Base | Método | Acurácia reportada | Nosso número comparável |
|---|---|---|---|---|
| Goodfellow et al. (2015) | FER-2013 | humanos | ≈ 65% | ResNet-18: [PREENCHER: teste] (val. 68,5%) |
| Goodfellow et al. (2015) | FER-2013 (teste) | vencedor da competição | 71,2% [CONFERIR] | ResNet-18: [PREENCHER: teste] |
| Khaireddin e Chen (2021) | FER-2013 (teste) | VGG ajustada | 73,3% | ResNet-18: [PREENCHER: teste]; CNN do zero: [PREENCHER: teste] |
| Shan et al. (2009) | Cohn-Kanade (posada, controlada) | LBP + SVM | [CONFERIR no artigo] | LBP + [PREENCHER] na FER-2013: [PREENCHER] |
| Lyons et al. (1998) | JAFFE (posada, controlada) | filtros de Gabor | [CONFERIR no artigo] | Gabor + [PREENCHER] na FER-2013: [PREENCHER] |

As bases de Shan et al. e Lyons et al. são **posadas, em laboratório, com poucos sujeitos e iluminação controlada**. A FER-2013 tem rostos da internet em 48×48, com pose, iluminação e idade variadas, e rótulos ruidosos. Por isso, os números clássicos da literatura não são comparáveis diretamente com os nossos: a diferença mostra o efeito da base, não só do método.

## 6. Conclusão

[PREENCHER: 1 parágrafo depois dos números finais: o que funcionou (redes, transferência), o que os descritores clássicos ensinam (bordas, textura, frequência), a robustez, a interpretação, e as limitações (desbalanceamento, 48×48, CK+ ausente). Trabalhos futuros: balanceamento, CK+ com LSTM, mais dados.]

## Referências

AHMED, N.; NATARAJAN, T.; RAO, K. R. Discrete cosine transform. **IEEE Transactions on Computers**, v. C-23, n. 1, p. 90–93, 1974.

DALAL, N.; TRIGGS, B. Histograms of oriented gradients for human detection. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2005. **Proceedings** [...]. p. 886–893.

EKMAN, P.; FRIESEN, W. V. Constants across cultures in the face and emotion. **Journal of Personality and Social Psychology**, v. 17, n. 2, p. 124–129, 1971.

GONZALEZ, R. C.; WOODS, R. E. **Processamento digital de imagens**. 3. ed. São Paulo: Pearson Prentice Hall, 2010.

GOODFELLOW, I. J. et al. Challenges in representation learning: a report on three machine learning contests. **Neural Networks**, v. 64, p. 59–63, 2015.

HE, K. et al. Deep residual learning for image recognition. In: IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR), 2016. **Proceedings** [...]. p. 770–778.

KHAIREDDIN, Y.; CHEN, Z. Facial emotion recognition: state of the art performance on FER2013. **arXiv preprint** arXiv:2105.03588, 2021.

LI, S.; DENG, W. Deep facial expression recognition: a survey. **IEEE Transactions on Affective Computing**, v. 13, n. 3, p. 1195–1215, 2022.

LUCEY, P. et al. The Extended Cohn-Kanade Dataset (CK+): a complete dataset for action unit and emotion-specified expression. In: IEEE CVPR WORKSHOPS, 2010. **Proceedings** [...]. p. 94–101.

LUNDQVIST, D.; FLYKT, A.; ÖHMAN, A. **The Karolinska Directed Emotional Faces – KDEF**. CD-ROM. Stockholm: Karolinska Institutet, Department of Clinical Neuroscience, Psychology section, 1998. ISBN 91-630-7164-9.

LYONS, M. et al. Coding facial expressions with Gabor wavelets. In: IEEE INTERNATIONAL CONFERENCE ON AUTOMATIC FACE AND GESTURE RECOGNITION, 3., 1998. **Proceedings** [...]. p. 200–205.

SELVARAJU, R. R. et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. In: IEEE INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV), 2017. **Proceedings** [...]. p. 618–626.

SHAN, C.; GONG, S.; McOWAN, P. W. Facial expression recognition based on Local Binary Patterns: a comprehensive study. **Image and Vision Computing**, v. 27, n. 6, p. 803–816, 2009.

VIOLA, P.; JONES, M. J. Robust real-time face detection. **International Journal of Computer Vision**, v. 57, n. 2, p. 137–154, 2004.
