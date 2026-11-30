# Nota: resultados preliminares (rodada na CPU)

Rodada de 29–30/11/2026: CNN do zero, 6 épocas (paciência 3), CPU, seed 42, commit 348caf2. Só validação da FER-2013. Teste não usado.

Estes números **não respondem** se o KDEF ajuda o nojo:

- Com 6 épocas, a CNN chegou a 0,49 de acurácia (a versão treinada da frente A chega a 0,633). Nenhuma condição acertou um único nojo (0 de 56), nem a base.
- `fer_balance` falhou no treino: prevê "tristeza" para 3447 de 3589 imagens. Não é uma medida justa dos pesos de classe.
- Somar o KDEF piorou a acurácia geral (0,492 → 0,476 só com o nojo, 0,438 com as 7 classes).
- `kdef_only` fica em 0,18 na FER: os domínios são bem diferentes. O KDEF é mais escuro (média 90 contra 129), tem menos contraste (desvio 43 contra 65) e é bem menos nítido em 48×48 (variância do Laplaciano 591 contra 2296).

Próximo passo: rodar com a ResNet-18 na GPU, com mais épocas, e conferir o log por época da `fer_balance`:

```
python -m src.cnn.exp_kdef_nojo --model resnet18 --size 112 --epochs 15 --patience 4 --out-dir reports/experiments/kdef_nojo_resnet18/
```
