# KDEF e o nojo (validação da FER-2013, modelo cnn_scratch, seed 42)

Época escolhida pela perda de validação não ponderada (CE simples) em todas as condições.

| condição | imgs treino | nojos treino | acurácia | F1 macro | F1 nojo | recall nojo | precisão nojo | época |
|---|---|---|---|---|---|---|---|---|
| fer | 26911 | 350 | 0.4921 | 0.3713 | 0.0000 | 0.0000 | 0.0000 | 6 |
| fer_balance | 26911 | 350 | 0.1794 | 0.0585 | 0.0000 | 0.0000 | 0.0000 | 4 |
| fer_kdef_di | 27319 | 758 | 0.4756 | 0.3463 | 0.0000 | 0.0000 | 0.0000 | 5 |
| fer_kdef_all | 29497 | 758 | 0.4383 | 0.2887 | 0.0000 | 0.0000 | 0.0000 | 6 |
| kdef_only | 2586 | 408 | 0.1808 | 0.0695 | 0.0000 | 0.0000 | 0.0000 | 6 |

## KDEF

- arquivos considerados: 2938, usados: 2586, sem rosto: 352
- por emoção: {'AF': 357, 'AN': 390, 'DI': 408, 'HA': 410, 'NE': 376, 'SA': 366, 'SU': 279}
- por ângulo: {'HL': 773, 'HR': 833, 'S': 980}

## Domínio (48x48)

| base | imagens | média | desvio | nitidez (var. Laplaciano) |
|---|---|---|---|---|
| KDEF | 2586 | 89.6 | 43.2 | 591.3 |
| FER-2013 treino | 26911 | 128.8 | 64.9 | 2295.7 |
