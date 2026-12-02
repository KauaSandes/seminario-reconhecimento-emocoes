# KDEF e o nojo (validação da FER-2013, modelo resnet18, seed 42)

Configuração: balance=sampler, scheduler=cosine, épocas da cabeça=3, lr=0.0001, épocas=30, paciência=5, tamanho=224.

Época escolhida pela perda de validação não ponderada (CE simples) em todas as condições.

| condição | imgs treino | nojos treino | acurácia | F1 macro | F1 nojo | recall nojo | precisão nojo | época |
|---|---|---|---|---|---|---|---|---|
| fer | 26911 | 350 | 0.6604 | 0.6410 | 0.6275 | 0.5714 | 0.6957 | 9 |
| fer_kdef_di | 27319 | 758 | 0.6450 | 0.6224 | 0.5854 | 0.6429 | 0.5373 | 7 |
| fer_kdef_all | 29497 | 758 | 0.6411 | 0.6208 | 0.5854 | 0.6429 | 0.5373 | 7 |

## KDEF

- arquivos considerados: 2938, usados: 2586, sem rosto: 352
- por emoção: {'AF': 357, 'AN': 390, 'DI': 408, 'HA': 410, 'NE': 376, 'SA': 366, 'SU': 279}
- por ângulo: {'HL': 773, 'HR': 833, 'S': 980}

## Domínio (48x48)

| base | imagens | média | desvio | nitidez (var. Laplaciano) |
|---|---|---|---|---|
| KDEF | 2586 | 89.6 | 43.2 | 591.3 |
| FER-2013 treino | 26911 | 128.8 | 64.9 | 2295.7 |
