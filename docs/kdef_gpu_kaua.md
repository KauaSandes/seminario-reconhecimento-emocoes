# Para o Kauã: experimento KDEF × nojo na GPU

Do Antonio, 30/11/2026. É um extra do Passo 2 (balanceamento). **Prioridade baixa:** o `explain.py` (Passo 3a) e os checkpoints finais vêm antes, porque a demo depende deles.

## Por que

O nojo tem só ~350 imagens no treino da FER-2013 e é a classe com pior F1. Testei se acrescentar imagens do **KDEF** (70 pessoas, expressões posadas, 408 nojos aproveitáveis) melhora o nojo na **validação** da FER-2013. Rodei na minha CPU, com a CNN do zero e só 6 épocas, e o resultado não foi conclusivo:

| Condição | Acurácia | F1 macro | F1 do nojo |
|---|---|---|---|
| `fer` (base) | 0,492 | 0,371 | 0 |
| `fer_balance` (pesos de classe) | 0,179 | 0,058 | 0 (o treino falhou) |
| `fer_kdef_di` (FER + nojo do KDEF) | 0,476 | 0,346 | 0 |
| `fer_kdef_all` (FER + KDEF inteiro) | 0,438 | 0,289 | 0 |
| `kdef_only` (só KDEF) | 0,181 | 0,070 | 0 |

Com 6 épocas a rede não aprendeu nojo em nenhuma condição. Para medir o efeito de verdade, precisa da ResNet-18 na GPU com mais épocas. Os detalhes estão em `reports/experiments/kdef_nojo/NOTA.md` e `resumo.md`, no branch `cnn/kdef-nojo`.

## Onde está o código

No branch **`cnn/kdef-nojo`** (já no GitHub), e **não** neste branch:
- `src/cnn/kdef.py` carrega o KDEF, recorta o rosto como na FER-2013 e põe os rótulos na ordem do projeto.
- `src/cnn/exp_kdef_nojo.py` roda as 5 condições.

O `kdef.py` usa o recorte de rosto da demo (`src/cnn/demo_logic.py`). Por isso esse branch parte do `cnn/demo`, e **não deve ser mesclado** no `cnn/treino-semana4` nem na `main`. A demo só entra na `main` depois do seu `explain.py`.

O script só importa `engine.fit`, `engine.predict`, `FERDataset`, `seed_worker` e `build_model`. Se você mudar o `engine.py` no Passo 2 (agendador), mantenha esses nomes e argumentos compatíveis.

## O que fazer

1. **Dados:** a FER-2013 preparada, como já está aí. O KDEF vai em `data/raw/kdef/`, com a pasta `KDEF/` extraída dentro (4900 JPGs, ~500 MB). Eu te passo o zip por fora do git. A licença não permite versionar nem redistribuir. Os carregadores procuram as imagens recursivamente.
2. **Rodar** com a árvore limpa (seu trabalho do `cnn/treino-semana4` commitado antes):
   ```
   git fetch origin
   git switch cnn/kdef-nojo
   python -u -m src.cnn.exp_kdef_nojo --model resnet18 --size 112 --lr 1e-4 --epochs 15 --patience 4 --workers 4 --device cuda --out-dir reports/experiments/kdef_nojo_resnet18/
   ```
   - **`-u`:** deixa o log por época aparecer. Na minha rodada ele ficou preso no buffer, e eu não consegui ver por que a `fer_balance` falhou.
   - **`--lr 1e-4`:** com a rede pré-treinada inteira treinando, o `1e-3` padrão tende a ser alto demais.
   - **Tempo:** estimo 1 a 1,5 h para as 5 condições. Se quiser economizar, `--conditions fer fer_balance fer_kdef_di` responde o essencial.
   - **Escolha da época:** em todas as condições é feita pela perda de validação **sem peso**, para a comparação ser justa.
   - **O que o script não toca:** a saída vai só para `reports/experiments/kdef_nojo_resnet18/`, e nada vai para `results/` nem `checkpoints/`. O teste não é usado.
3. **Registrar** no próprio `cnn/kdef-nojo`:
   ```
   git add reports/experiments/kdef_nojo_resnet18/
   git commit -m "Experimento KDEF/nojo: ResNet-18 na GPU (só validação)"
   git push
   git switch cnn/treino-semana4
   ```
4. **Me avisar** com 3 números do `resumo.md`, comparando `fer`, `fer_balance` e `fer_kdef_di`: o F1 do nojo, o F1 macro e a acurácia.

## Como ler o resultado

O KDEF vale a pena se a `fer_kdef_di` subir o F1 do nojo **sem** baixar o F1 macro em relação à base. E ela também precisa ganhar da `fer_balance` e da sua melhor configuração de `--balance`. Se ganhar, a gente pensa em usar no modelo final. Se não ganhar, fica como resultado negativo no relatório: os domínios são diferentes, o KDEF é mais escuro, tem menos contraste e é menos nítido em 48×48.

## Trecho para colar no seu prompt do Claude Code

> Passo 2b (extra, depois do Passo 2 e do Passo 3a). Leia docs/kdef_gpu_kaua.md. Com a árvore limpa, troque para o branch cnn/kdef-nojo e rode o comando da seção "O que fazer" na GPU. Sem alterar código nesse branch. Confira que data/raw/kdef/ existe antes. Registre só reports/experiments/kdef_nojo_resnet18/ nesse branch, faça o push e volte para cnn/treino-semana4. Não mescle cnn/kdef-nojo em nenhum branch. No relatório reports/frente_a_treino_semana4.md, coloque a tabela do resumo.md ao lado dos experimentos de --balance e diga se o KDEF melhora o F1 do nojo sem piorar o F1 macro.
