# Melhorias para ~70% no val (Frente A, 02/12/2026)

Tudo no **val** (PublicTest). O teste não foi usado. JSONs do contrato em cada pasta; checkpoints em
`checkpoints/m70/<pasta>/` (só na máquina do Kauã).

## O que mudou no treino

- `--label-smoothing 0.1` e `--erasing p` (RandomErasing no aumento, só no treino).
- `--epochs 15 --keep-last` na ResNet: cosine até lr ≈ 0 e fica com a última época. Com label smoothing a
  perda de val estabiliza na época ~11 enquanto a acurácia sobe até a 18; a parada pela perda escolhia
  cedo demais (`r_none_cos15_ls_er`: 0,677 pela perda contra 0,694 na última época). Ficar com a última
  época não escolhe a época olhando o val.
- `--tta` no `evaluate`: média das softmax da imagem e da imagem espelhada (grava como `<nome>_tta`).

## Resultados (val, sem degradação)

| Execução | Configuração | Acurácia | F1 macro |
|---|---|---|---|
| ResNet-18 final da semana 4 | sampler, cosine 30, parada pela perda | 0,660 | 0,641 |
| `r_samp_cos_ls_er` | + label smoothing + erasing 0,5 | 0,663 | 0,641 |
| `r_samp_cos15_ls_er` | idem, 15 épocas | 0,685 | 0,663 |
| `r_none_cos15_ls_er` | sem balanceamento, 15 épocas, parada pela perda | 0,677 | 0,641 |
| **`r_none_cos15_ls_er_last`** | idem, `--keep-last` | **0,694** | **0,667** |
| **`r_samp_cos15_ls_er_last`** | sampler, `--keep-last` | 0,685 | 0,663 |
| CNN do zero final da semana 4 | none/none | 0,633 | 0,528 |
| `c_cos100_ls` | cosine 100, label smoothing, parada pela perda | 0,644 | 0,537 |
| `c_cos100_ls_er` | + erasing 0,25 | 0,653 | 0,543 |
| **`c_cos100_ls_er_last`** | idem, `--keep-last` | **0,660** | **0,551** |

Com TTA e ensemble (média das softmax; precisão macro na terceira coluna):

| Modelo | Acurácia | Precisão macro | F1 macro | F1 nojo |
|---|---|---|---|---|
| R_none | 0,694 | 0,700 | 0,667 | 0,598 |
| R_samp + TTA | 0,694 | 0,685 | 0,674 | 0,633 |
| C + TTA | 0,667 | 0,558 | 0,556 | 0,000 |
| R_none + R_samp + TTA | 0,701 | 0,692 | 0,677 | 0,625 |
| **R_none + R_samp + C + TTA** | **0,707** | **0,712** | **0,680** | 0,598 |

R_none = `r_none_cos15_ls_er_last`, R_samp = `r_samp_cos15_ls_er_last`, C = `c_cos100_ls_er_last`.

## Cuidados

- As escolhas foram feitas olhando o mesmo val em que reportamos: o número do teste tende a ser um pouco menor.
- A CNN do zero ainda não prevê nenhum nojo (F1 nojo = 0).
- F1 macro fica em ~0,68: o nojo (55 imagens no val) puxa a média para baixo.
