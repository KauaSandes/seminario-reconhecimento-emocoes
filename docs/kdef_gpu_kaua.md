# Para o Kauã: experimento KDEF × nojo na GPU

Do Antonio, 30/11/2026 (atualizado depois da sua semana 4). É um extra. Não muda os modelos finais nem `results/`.

## A pergunta

Você já subiu o F1 do nojo de 0,45 para 0,63 com `--balance sampler --scheduler cosine` na ResNet-18. A pergunta agora é: **acrescentar as fotos do KDEF ao treino melhora o nojo ainda mais, em cima dessa mesma receita?**

O KDEF tem 70 pessoas e expressões posadas. São 408 nojos aproveitáveis, contra os ~350 do treino da FER-2013.

Na minha CPU (CNN do zero, 6 épocas, sem amostragem) não deu para concluir nada. A rede não aprendeu nojo em nenhuma condição, e o KDEF baixou a acurácia geral (0,492 → 0,476 só com o nojo, 0,438 com as 7 classes). Os detalhes estão em `reports/experiments/kdef_nojo/NOTA.md`.

## Onde está o código

No branch **`cnn/kdef-nojo`**, que já tem a `main` atual mesclada, inclusive o seu `engine.py`, o `datasets.py` e a demo.
- `src/cnn/kdef.py` carrega o KDEF, recorta o rosto igual à FER-2013 e põe os rótulos na ordem do projeto.
- `src/cnn/exp_kdef_nojo.py` treina cada condição e avalia **só na validação** da FER-2013. Agora ele aceita:
  - `--balance sampler`, com o mesmo `WeightedRandomSampler` do `make_loaders`, mas com pesos calculados sobre o treino de cada condição;
  - `--scheduler`, que usa o seu `engine.make_scheduler`;
  - `--head-epochs`, que faz a fase só da cabeça, igual ao `train_resnet`.

## O que fazer

1. **Dados:** baixe o zip `kdef_S_HL_HR.zip` (309 MB) da pasta do Drive que o Antonio compartilhou com você. Extraia em `data/raw/kdef/`, de modo que fique `data/raw/kdef/KDEF/AF01/AF01AFS.JPG` etc. A licença não permite versionar nem redistribuir: não coloque o zip nem o link em lugar público.
2. **Rodar** com a árvore limpa:
   ```
   git fetch origin
   git switch cnn/kdef-nojo
   git pull
   python -u -m src.cnn.exp_kdef_nojo --model resnet18 --size 224 --balance sampler --scheduler cosine --head-epochs 3 --lr-head 1e-3 --lr 1e-4 --epochs 30 --patience 5 --workers 4 --device cuda --conditions fer fer_kdef_di fer_kdef_all --out-dir reports/experiments/kdef_nojo_resnet18_sampler/
   ```
   - **Condições:** `fer` é a sua receita final, só com a FER-2013. Ela deve ficar perto do seu 0,660 / 0,641 / 0,63, mas a comparação vale dentro desta rodada. `fer_kdef_di` acrescenta o nojo do KDEF; `fer_kdef_all` acrescenta as 7 classes.
   - **Tempo:** devem ser uns 20 minutos, cerca de 6 min por condição, como nos seus experimentos.
   - **Escolha da época:** pela perda de validação **sem peso**, em todas as condições.
   - **Saída:** vai só para `reports/experiments/kdef_nojo_resnet18_sampler/`. Nada vai para `results/` nem `checkpoints/`, e o teste não é usado.
3. **Registrar** no próprio `cnn/kdef-nojo`:
   ```
   git add reports/experiments/kdef_nojo_resnet18_sampler/
   git commit -m "Experimento KDEF/nojo: ResNet-18 com sampler e cosine na GPU (só validação)"
   git push
   git switch cnn/treino-semana4
   ```
   Não mescle o `cnn/kdef-nojo` na `main`: o Antonio decide depois de ver o resultado.
4. **Me avisar** com a tabela do `resumo.md`.

## Como ler o resultado

O KDEF vale a pena se a `fer_kdef_di` subir o F1 do nojo acima do da `fer` (~0,63) **sem** baixar o F1 macro. Uma diferença de 1 ou 2 pontos está dentro da variação de uma execução só. Se subir de forma clara, a gente pensa em retreinar o modelo final com o KDEF. Se não subir, entra no relatório como resultado negativo: a amostragem já resolve, e os domínios são diferentes (o KDEF é mais escuro, tem menos contraste e é menos nítido em 48×48).

## Trecho para colar no prompt do Claude Code

> Extra KDEF. Leia docs/kdef_gpu_kaua.md. Confira que data/raw/kdef/KDEF/ existe; se não existir, pare e me avise. Com a árvore limpa, troque para o branch cnn/kdef-nojo, faça git pull e rode o comando da seção "O que fazer" na GPU, sem alterar código. Registre só reports/experiments/kdef_nojo_resnet18_sampler/ nesse branch, faça o push (sem mesclar em nenhum outro branch) e volte para cnn/treino-semana4. Me mostre a tabela do resumo.md e diga se o KDEF melhorou o F1 do nojo sem piorar o F1 macro, comparado com a condição fer.
