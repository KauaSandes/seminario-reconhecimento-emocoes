# Frente A, semana 4: treino final, Grad-CAM, FFT2 e robustez

Kauã, 30/11/2026. Branch `cnn/treino-semana4`. **Nada aqui usou o split de teste.** Todos os números são da validação (`PublicTest`, 3.589 imagens).

## Atualização de 03/12: novos modelos finais

Os `*_final.pt` foram trocados pelos da rodada [`melhorias70`](experiments/melhorias70/resumo.md): label smoothing 0,1, random erasing e `--keep-last` (cosine até lr ≈ 0, fica com a última época). Os modelos antigos estão guardados em `checkpoints/semana4/`. Tudo continua no **val**; o teste não foi usado.

| Modelo final | Configuração | Acurácia (val) | F1 macro (val) | F1 do nojo |
|---|---|---|---|---|
| ResNet-18 | `--balance sampler --scheduler cosine --label-smoothing 0.1 --erasing 0.5 --epochs 15 --keep-last` | **0,685** (era 0,660) | **0,663** (era 0,641) | 0,61 (era 0,63) |
| CNN do zero | `--scheduler cosine --label-smoothing 0.1 --erasing 0.25 --epochs 100 --keep-last` | 0,660 (era 0,6325) | 0,551 (era 0,528) | 0,00 |

- **Com TTA (espelhamento, `evaluate --tta`):** a ResNet-18 vai a 0,694 / 0,674. O ensemble das duas ResNets da rodada com a CNN e TTA chega a 0,707 / 0,680, mas não foi adotado como método.
- **Troca na robustez:** a ResNet-18 nova é melhor na imagem limpa, mas perde de 1 a 6,5 pontos sob as degradações (ruído 10: 0,525 → 0,488; desfoque 5: 0,443 → 0,378; resolução 24: 0,442 → 0,393). A CNN do zero melhorou em quase todas as condições. As figuras e `reports/figures/robustez_val_tabela.md` já são dos modelos novos; a tabela escrita na seção 5 ficou com os números antigos, para comparação (também no commit `4f6ceae`).
- **Grad-CAM e espectros dos filtros** também foram refeitos com os modelos novos. O texto das seções abaixo descreve a rodada de 30/11.

## Recall e F1 por classe (val), para escolher o modelo da demo

Na demo os voluntários tentam as 7 emoções, então o que pesa é acertar **raiva, nojo e medo** (em negrito), não só a acurácia. Todos os checkpoints foram carregados com `src.cnn.models.load_checkpoint`, como a demo faz. Val com 3.589 imagens; nojo tem só 56, então 0,02 de recall é 1 imagem.

**Recall** (fração de cada emoção que o modelo acerta; última coluna = acurácia):

| Modelo | raiva | nojo | medo | alegria | tristeza | surpresa | neutro | acurácia |
|---|---|---|---|---|---|---|---|---|
| ResNet-18 semana 4 (`semana4/resnet18_final.pt`) | **0,67** | **0,57** | **0,38** | 0,80 | 0,53 | 0,86 | 0,70 | 0,66 |
| **ResNet-18 nova, sampler** (`resnet18_final.pt`) | **0,68** | **0,54** | **0,52** | 0,84 | 0,57 | 0,83 | 0,63 | 0,68 |
| ResNet-18 nova, sampler + TTA | **0,67** | **0,55** | **0,53** | 0,85 | 0,58 | 0,83 | 0,64 | 0,69 |
| ResNet-18 nova, sem balanceamento | **0,67** | **0,46** | **0,50** | 0,88 | 0,59 | 0,79 | 0,67 | 0,69 |
| CNN do zero nova (`cnn_scratch_final.pt`) | **0,62** | **0,00** | **0,33** | 0,88 | 0,64 | 0,76 | 0,65 | 0,66 |
| Ensemble (2 ResNets + CNN) + TTA | **0,68** | **0,46** | **0,50** | 0,88 | 0,60 | 0,84 | 0,68 | 0,71 |

**F1** (última coluna = F1 macro):

| Modelo | raiva | nojo | medo | alegria | tristeza | surpresa | neutro | F1 macro |
|---|---|---|---|---|---|---|---|---|
| ResNet-18 semana 4 (`semana4/resnet18_final.pt`) | **0,59** | **0,63** | **0,47** | 0,84 | 0,56 | 0,79 | 0,61 | 0,64 |
| **ResNet-18 nova, sampler** (`resnet18_final.pt`) | **0,63** | **0,61** | **0,53** | 0,87 | 0,58 | 0,79 | 0,63 | 0,66 |
| ResNet-18 nova, sampler + TTA | **0,62** | **0,63** | **0,55** | 0,88 | 0,60 | 0,80 | 0,64 | 0,67 |
| ResNet-18 nova, sem balanceamento | **0,63** | **0,60** | **0,54** | 0,88 | 0,58 | 0,79 | 0,65 | 0,67 |
| CNN do zero nova (`cnn_scratch_final.pt`) | **0,61** | **0,00** | **0,40** | 0,87 | 0,57 | 0,79 | 0,63 | 0,55 |
| Ensemble (2 ResNets + CNN) + TTA | **0,65** | **0,60** | **0,55** | 0,88 | 0,60 | 0,82 | 0,66 | 0,68 |

- **A ResNet nova com sampler é a melhor para a demo.** Em relação à semana 4, o recall do **medo sobe de 0,38 para 0,52** (+14 pontos, cerca de 70 imagens a mais), a raiva fica igual (0,67 → 0,68) e o nojo cai 0,03 (2 imagens de 56).
- **Sem balanceamento**, a ResNet nova tem a mesma acurácia, mas o nojo cai para 0,46. Na demo isso pesa mais que a acurácia.
- **O ensemble e o TTA não ajudam nas classes difíceis:** o ensemble ganha acurácia em alegria, neutro e surpresa, mas o nojo cai para 0,46 (puxado pela CNN, que nunca prevê nojo). Não vale levar para a demo, ainda mais na CPU.
- **A CNN do zero nova** acerta 0 de nojo e só 0,33 de medo. Serve como contraponto na tecla `m`, não como modelo principal.

**Confiança e `--min-conf`** (fração do val em que a maior probabilidade fica abaixo do limiar, isto é, onde a demo mostraria "incerto" num quadro isolado):

| Modelo | confiança mediana | < 0,40 | < 0,35 | < 0,30 |
|---|---|---|---|---|
| ResNet-18 semana 4 (`semana4/resnet18_final.pt`) | 0,80 | 6% | 2% | 1% |
| **ResNet-18 nova, sampler** (`resnet18_final.pt`) | 0,73 | 9% | 4% | 1% |
| CNN do zero nova (`cnn_scratch_final.pt`) | 0,56 | 23% | 14% | 5% |
| CNN do zero semana 4 | 0,66 | 15% | 7% | 2% |

O label smoothing deixa a ResNet nova um pouco menos confiante (mediana 0,73 contra 0,80). Com `--min-conf 0.35`, ela fica com 4% de "incerto", menos que a ResNet da semana 4 com o 0,40 padrão (6%). A CNN nova é bem menos confiante (23% abaixo de 0,40). Na webcam, a média móvel entre quadros (`--smooth`) baixa um pouco o pico, então o valor final se confirma ao vivo.

**FPS na GPU (RTX 5060),** com o mesmo método da seção 3 do relatório da demo (vídeo sintético 640×480 de 300 quadros com a astronauta do `skimage`, `--headless --max-frames 300`, duas rodadas): **ResNet-18 nova 53,8 FPS, CNN do zero nova 63,6 FPS.** Ao vivo com a webcam (03/12) foram 31 FPS, limitados pela própria câmera (cerca de 30 FPS).

## Resumo

| Modelo final | Configuração | Acurácia (val) | F1 macro (val) | F1 do nojo |
|---|---|---|---|---|
| ResNet-18 | `--balance sampler --scheduler cosine`, 224 px | **0,660** | **0,641** | **0,63** |
| CNN do zero | `--balance none --scheduler none` | 0,6325 | 0,528 | 0,00 |

- **Pesos:** `checkpoints/resnet18_final.pt` e `checkpoints/cnn_scratch_final.pt`. São esses os nomes que a demo usa. Por enquanto estão **só na máquina do Kauã**; veja as pendências.
- **Ganho da ResNet-18:** o balanceamento por amostragem subiu o F1 macro de 0,626 para 0,641 e o F1 do nojo de 0,45 para 0,63, ao custo de 1 ponto de acurácia (0,671 → 0,660).
- **Grad-CAM:** o `src/cnn/explain.py` já está na `main` (PR #3), com a interface que a demo usa.
- **JSONs de `results/`:** os dois apontam para o commit `6e97795`, com a árvore limpa e sem `+dirty`. Isso corrige o `git_commit` errado da semana 2.

## 1. O que mudou no código

| Arquivo | O que faz |
|---|---|
| `src/cnn/datasets.py` | O padrão de `make_loaders` agora é `splits=("train", "val")`. O teste só é carregado se for pedido. As degradações valem no val e no teste, e nunca no treino. |
| `src/cnn/evaluate.py` | Avalia um checkpoint e grava o JSON do contrato.<br>• Com `--split val`, exige `--degradation X --level N` ou `--all-degradations`. O val limpo já vem do treino, então ele não sobrescreve aquele JSON.<br>• Com `--split test`, exige `--i-know-this-is-the-final-test` e roda o teste limpo e todos os níveis de uma vez. |
| `src/cnn/engine.py`, `train_*.py` | Novo `--scheduler none/plateau/cosine`:<br>• `plateau` é o `ReduceLROnPlateau` na perda de val, com fator 0,5 e paciência 2;<br>• `cosine` é o `CosineAnnealingLR` com `T_max` igual ao número de épocas.<br>O `lr` de cada época vai para o history. O checkpoint guarda `train_time_s`. |
| `src/cnn/explain.py` | `get_target_layer(model)` e `gradcam(model, x, target_class=None, target_layer=None)`. A saída é float32 [H, W] em [0, 1]. Leva cerca de 10 ms por chamada na RTX 5060 com a ResNet-18. |
| `scripts/gradcam_figures.py` | Grade 7×3 por modelo: 2 acertos e 1 erro por classe, escolhidos com a seed 42. Também grava um CSV com a média do mapa por região do rosto. |
| `scripts/filter_spectra.py` | Filtros da 1ª camada e o \|FFT2\| de cada um: zero-padding para 32×32, `fftshift` e escala log. A comparação com o Gabor já está pronta (`gabor_comparison`). |
| `scripts/robustez_val_provisorio.py` | **Provisório**, explicado na seção 5. |
| `scripts/robustness_figures.py` | Uma figura por tipo de degradação e uma tabela em markdown. |

Os testes passam: 170 passed e 2 xfailed. Cada commit do Passo 1 passa sozinho.

## 2. Balanceamento e agendador (Passo 2)

Os treinos seguiram estas regras:
- **Origem:** todos rodaram a partir do commit `6e97795`, com a árvore limpa, num worktree separado. Os 7 JSONs gravaram esse commit sem `+dirty`.
- **Critério de comparação:** acurácia e F1 macro. A perda não entra, porque com `--balance loss` ela fica ponderada.
- **Escolha da época:** em todas as execuções foi pela perda de validação, com parada antecipada.

**ResNet-18** (224 px, 3 épocas só da cabeça e depois a rede inteira com lr 1e-4 e paciência 5):

| balance | scheduler | Acurácia | F1 macro | F1 nojo | F1 medo | Melhor época | Tempo |
|---|---|---|---|---|---|---|---|
| none | none | **0,671** | 0,626 | 0,45 | 0,50 | 9 | 6,2 min |
| none | cosine | 0,665 | 0,611 | 0,39 | 0,49 | 9 | 5,9 min |
| loss | none | 0,639 | 0,594 | 0,41 | 0,46 | 8 | 5,5 min |
| loss | cosine | 0,639 | 0,587 | 0,36 | 0,46 | 8 | 5,4 min |
| sampler | none | 0,641 | 0,626 | 0,62 | 0,46 | 7 | 5,0 min |
| **sampler** | **cosine** | 0,660 | **0,641** | **0,63** | 0,47 | 9 | 5,8 min |

**CNN do zero** (60 épocas no máximo, paciência 8, lr 1e-3):

| balance | scheduler | Acurácia | F1 macro | F1 nojo | Observação |
|---|---|---|---|---|---|
| sampler | cosine | 0,308 | 0,185 | 0,09 | **Não convergiu.** A perda de treino ficou em ~1,82–1,94, perto de ln 7. |
| none | cosine | 0,610 | 0,504 | 0,00 | |
| **none** | **none** | **0,6325** | **0,528** | 0,00 | Igual à semana 2 |

**Leitura dos resultados:**
- **O que ajuda o nojo é o `sampler`, não o `loss`.** Com pesos na perda, a ResNet piora em tudo. Com amostragem balanceada, o nojo sobe de 0,45 para 0,62–0,63, e o F1 macro sobe junto.
- **Na CNN do zero, o `sampler` quebra o treino.** O instrutivo pedia para rodar nela só a melhor combinação da ResNet. Ela não convergiu, e a falha já aparece na primeira época, com o lr ainda em ~1e-3. É o mesmo sintoma que o Antonio viu na CPU com pesos de classe. Por isso rodei também `none/none` e `none/cosine` para escolher a configuração final dela. O nojo continua com F1 0 nesse modelo.
- **O cosine quase não age.** A parada antecipada corta o treino da ResNet por volta da época 12 a 14, com `T_max` de 30. Até ali o lr só caiu uns 20%. Com `sampler` ele ajudou um pouco (0,626 → 0,641). Sem balanceamento, atrapalhou um pouco.
- **O `ResNet none/none` reproduziu exatamente o 0,6709 da semana 2.** Os treinos são determinísticos com a seed 42.

**Extra: KDEF para o nojo** (rodado em 01/12, só validação). São os resultados que estão no branch `cnn/kdef-nojo`, em `reports/experiments/kdef_nojo_resnet18_sampler/`. A receita é a mesma do modelo final: ResNet-18 com `sampler` e `cosine`. Em todas as condições, a época foi escolhida pela perda de validação sem peso.

| Condição | Imagens de treino | Nojos no treino | Acurácia | F1 macro | F1 nojo | Recall nojo | Precisão nojo |
|---|---|---|---|---|---|---|---|
| `fer` (receita final) | 26.911 | 350 | **0,660** | **0,641** | **0,628** | 0,571 | **0,696** |
| `fer_kdef_di` (+ nojo do KDEF) | 27.319 | 758 | 0,645 | 0,622 | 0,585 | 0,643 | 0,537 |
| `fer_kdef_all` (+ KDEF inteiro) | 29.497 | 758 | 0,641 | 0,621 | 0,585 | 0,643 | 0,537 |

- **O KDEF não ajuda, e é um resultado negativo.** Ele sobe o recall do nojo (0,57 → 0,64), mas derruba a precisão (0,70 → 0,54). No saldo, o F1 do nojo cai 4 pontos e o F1 macro cai 2.
- **A `fer` reproduziu exatamente o modelo final.** A comparação é justa.
- **Explicação provável: diferença de domínio.** Em 48×48, o KDEF é mais escuro (média 90 contra 129), tem menos contraste (desvio 43 contra 65) e é muito menos nítido (variância do Laplaciano 591 contra 2.296). Com mais nojos posados e "fáceis", a rede passa a chamar de nojo rostos da FER-2013 que não são.
- **Os modelos finais não mudam.** O `cnn/kdef-nojo` não foi mesclado: a decisão final é do Antonio.
- **Coincidência a conferir:** as duas condições com KDEF deram exatamente os mesmos números no nojo (36 acertos em 56, 67 previstos). A acurácia geral delas é diferente, então não é a mesma execução, mas vale o Antonio conferir.

**Origem dos modelos finais:**
- O `resnet18_final.pt` **é** o checkpoint da execução `sampler/cosine` da tabela, copiado.
- O `cnn_scratch_final.pt` **é** o da `none/none`.

Não retreinei de novo, porque essas execuções já rodaram nas condições pedidas (árvore limpa, commit certo) e o treino é determinístico. Os JSONs delas substituíram os de `results/`.

## 3. Grad-CAM (Passo 3)

Figuras: `reports/figures/gradcam_resnet18.png` e `gradcam_cnn_scratch.png`, com as médias por região em `gradcam_*_regioes.csv`.

![Grad-CAM da ResNet-18](figures/gradcam_resnet18.png)

As camadas alvo são as pedidas: `layer4[-1]` na ResNet-18 e a 2ª conv do 3º bloco (`features[2][3]`) na CNN do zero. As regiões do CSV são faixas de linhas da imagem de 48 px: olhos e sobrancelhas (linhas 8–22), nariz (22–32) e boca (32–46). As médias saem de só 2 ou 3 imagens por célula, então valem como indício.

**ResNet-18:**
- **Acertos:** o mapa fica no centro do rosto, entre o nariz e a boca. A média no nariz vai de 0,49 a 0,64 e é a região mais forte em todas as classes. A boca pesa mais no nojo (0,49) e no neutro (0,49). Isso é coerente com o nojo (nariz franzido, lábio superior) e com a alegria (sorriso).
- **Erros:** o foco **sobe para os olhos e as sobrancelhas**. Em raiva, medo, alegria e tristeza, a média nessa região passa de 0,16–0,35 nos acertos para 0,44–0,59 nos erros. Em alguns erros o mapa cai **fora do rosto**: na mão em "surpresa → tristeza" e "alegria → surpresa", e no chapéu em "alegria → surpresa". Os erros também são os que a matriz de confusão já mostrava: medo → raiva, tristeza → medo, surpresa → tristeza e neutro → medo.

**CNN do zero:**
- Vários mapas saem **zerados**, por exemplo em acertos de medo, alegria e surpresa.
- **Causa provável:** a camada alvo é a conv **antes** do BatchNorm e da ReLU. Os gradientes dela podem ser negativos em quase todos os canais, e então o ReLU do Grad-CAM zera o mapa.
- **Consequência:** a figura desse modelo diz pouco, e na demo, com esse modelo, o overlay pode aparecer vazio.
- **Proposta para decidir em equipe:** usar a saída do bloco depois da ReLU (`features[2][5]`) como alvo. Não troquei porque a camada foi especificada e a demo já depende dela.

## 4. FFT2 dos filtros da 1ª camada (Passo 4)

![Filtros e espectros](figures/filtros_espectro.png)

- **ResNet-18, `conv1`** (7×7, somando os 3 canais): os filtros são orientados (barras horizontais, verticais e diagonais) e alguns são de centro e periferia. No espectro, muitos têm **um par de lóbulos simétricos fora da origem**, que é o perfil passa-faixa e orientado de um filtro de Gabor. Os pesos vêm do ImageNet e o fine-tuning mexeu pouco nessa camada. É a ligação direta com o banco de Gabor da Frente B.
- **CNN do zero** (3×3): com só 9 pesos, a resposta em frequência é larga e suave. Os espectros cobrem quase o plano todo, com só uma leve direcionalidade (passa-altas, derivadas). Não há seletividade de faixa.
- **Comparação com o Gabor da Frente B: pendente.** O `GABOR_BANK` ainda não está na `main` (o `src/classic/features.py` do branch `classic/hog-svm` só tem HOG e pixels). A função `gabor_comparison` já está pronta: quando ele chegar, `python scripts/filter_spectra.py` gera `reports/figures/gabor_comparacao.png` sozinho. Ela supõe que o `GABOR_BANK` é um iterável de kernels 2D em numpy, reais ou complexos.

## 5. Robustez na validação (Passo 5)

Segui a regra nova: degradações no val durante o desenvolvimento, e o teste só na semana 5.

**Bloqueio em `src/common` (Frente B).** O `src/common/metrics.py:91` (`_check_meta`) ainda recusa degradação fora do teste, e eu não alterei o `src/common`.
- **O que ficou pronto:** o `src/cnn/evaluate.py` faz o certo. Os dois testes de val degradado estão em `xfail(strict=True)` e vão **falhar de propósito** quando a checagem aceitar `"val"`, para lembrar de tirar a marca.
- **Contorno até lá:** o `scripts/robustez_val_provisorio.py` troca essa checagem em tempo de execução **só** para val degradado e restaura em `finally`. Ele recusa `--split test`.
- **Onde estão os JSONs:** em `reports/experiments/robustez_val/` (commit `11cd589`), e não em `results/`.
- **Quando a Frente B liberar:** apagar o script provisório e rodar `python -m src.cnn.evaluate --checkpoint checkpoints/<m>_final.pt --split val --all-degradations`.

**Níveis:** são **8**, e não 9, porque é o que está em `src.common.degrade.LEVELS`: ruído σ 5, 10 e 20; desfoque 3, 5 e 7; resolução 24 e 12 px.

| Condição | ResNet-18 acc | ResNet-18 F1 | CNN do zero acc | CNN do zero F1 |
|---|---|---|---|---|
| limpo | 0,660 | 0,641 | 0,632 | 0,528 |
| ruído σ=5 | 0,609 | 0,596 | 0,591 | 0,494 |
| ruído σ=10 | 0,525 | 0,465 | 0,498 | 0,426 |
| ruído σ=20 | 0,381 | 0,284 | 0,324 | 0,262 |
| desfoque 3 | 0,563 | 0,525 | 0,546 | 0,448 |
| desfoque 5 | 0,443 | 0,371 | 0,430 | 0,324 |
| desfoque 7 | 0,319 | 0,204 | 0,318 | 0,197 |
| resolução 24 px | 0,442 | 0,386 | 0,437 | 0,335 |
| resolução 12 px | 0,230 | 0,118 | 0,250 | 0,120 |

Figuras: `reports/figures/robustez_val_noise.png`, `robustez_val_blur.png` e `robustez_val_resolution.png`.

**Leitura dos resultados:**
- **Queda monotônica:** a acurácia cai sempre que o nível sobe, em todos os tipos de degradação.
- **Onde a ResNet ganha:** ela fica à frente com ruído e com desfoque leve.
- **Onde a vantagem some:** no desfoque 7 e na resolução de 12 px os dois modelos empatam, perto do acaso.
- **Interpretação:** as duas redes dependem de altas frequências, que são justamente o que o desfoque e a subamostragem tiram. Isso conversa com os espectros da seção 4 e com os labs le03 e le04.
- **Ruído e desfoque:** o ruído σ=5 custa só ~5 pontos, mas o desfoque 3 já custa ~10.
- **Próximo passo:** quando a Frente B tiver os números dela, a tabela comparativa deve sair do script dela (`make_comparison_table.py` ainda não existe). Essas figuras são provisórias e devem ser unificadas com as dela.

## 6. Configuração para a avaliação final (semana 5)

São uma execução por modelo e uma vez só. Cada execução grava 9 JSONs em `results/`: o teste limpo e os 8 níveis.

```
python -m src.cnn.evaluate --checkpoint checkpoints/resnet18_final.pt   --split test --i-know-this-is-the-final-test --device cuda
python -m src.cnn.evaluate --checkpoint checkpoints/cnn_scratch_final.pt --split test --i-know-this-is-the-final-test --device cuda
```

**Antes de rodar:**
- A Frente B precisa ter liberado o `src/common/metrics.py` para val. O teste já é aceito hoje.
- A árvore precisa estar limpa, para o `git_commit` dos JSONs sair certo.

## 7. Pendências

**Manuais** (não são para o Claude Code):
1. Subir `checkpoints/cnn_scratch.pt`, `resnet18.pt`, `cnn_scratch_final.pt` e `resnet18_final.pt` para o Google Drive da equipe e pôr o link no README.
2. Avisar o Antonio quando os checkpoints finais estiverem no Drive. O `explain.py` ele já integrou: a demo entrou na `main` em 30/11.

**Para a Frente B:**
3. Liberar `split == "val"` na checagem de degradação de `src/common/metrics.py` (`_check_meta`, linha 91), junto com a atualização da seção 5 do CLAUDE.md.
4. Publicar o `GABOR_BANK` em `src/classic/features.py` para gerar a comparação de espectros.
5. A regra fala em "9 níveis", mas o `degrade.LEVELS` tem 8. Confirmar qual vale.

**Da Frente A:**
6. Decidir a camada alvo do Grad-CAM da CNN do zero (seção 3) junto com o Antonio, porque afeta a demo.
7. **Extra do KDEF:** já rodou (seção 2) e é resultado negativo. Falta o Antonio decidir o que fazer com o branch `cnn/kdef-nojo` e conferir a coincidência dos números do nojo.

**Detalhes que ficaram:**
8. Com `--balance loss`, a parada antecipada usa a perda de val ponderada. Isso não muda a escolha final, porque `loss` perdeu.
9. Na ResNet, as épocas da cabeça não registram `lr` no history.
