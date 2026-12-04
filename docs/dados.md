# Dados: download, CK+, limpeza e uso no código

> Parte do manual técnico do projeto, movida do README (que agora é o relatório). Volte ao [README](../README.md).

As duas frentes usam **os mesmos dados, a mesma limpeza e a mesma divisão**, e todos vêm de `src/common/` (contrato na seção 5 do [CLAUDE.md](../CLAUDE.md)). Os dados e os pesos nunca entram no git, mas os arquivos de divisão em `splits/` entram.

| Base | Fonte | Conteúdo | Divisão |
|---|---|---|---|
| FER-2013 | Competição oficial do Kaggle ([challenges-in-representation-learning-facial-expression-recognition-challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge)) | 35.887 imagens 48×48 em cinza, 7 classes | `Training` → treino (28.709), `PublicTest` → validação (3.589), `PrivateTest` → teste (3.589) |
| CK+ | Pedido aos autores (Lucey et al., 2010), **acesso restrito** | 593 sequências de 123 pessoas, das quais 327 têm rótulo | validação cruzada em 10 partes agrupadas por pessoa (`splits/ckplus_folds.csv`) |

## 1. Passos manuais (uma vez por pessoa)

Só uma pessoa pode fazer estes passos, e nenhum script faz por ela:

1. **Aceitar as regras da competição:** entrar no Kaggle, abrir <https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/rules> e clicar em *I Understand and Accept*. O Kaggle pode pedir verificação por telefone.
2. **Token da API:** em <https://www.kaggle.com/settings>, na seção *API*, clicar em *Create New Token* e mover o `kaggle.json` baixado para `~/.kaggle/kaggle.json` (no Windows, `C:\Users\<você>\.kaggle\kaggle.json`):
   ```powershell
   New-Item -ItemType Directory -Force $env:USERPROFILE\.kaggle
   Move-Item $env:USERPROFILE\Downloads\kaggle.json $env:USERPROFILE\.kaggle\
   ```
   Uma alternativa é definir as variáveis `KAGGLE_USERNAME` e `KAGGLE_KEY`. **Nunca** cole o token em código, notebook, chat ou commit (`kaggle.json` está no `.gitignore`).

## 2. Preparar o ambiente e os dados

```bash
python -m venv .venv
.venv\Scripts\activate                  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt         # a Frente A instala o PyTorch antes (ver docs/instalacao.md)

python scripts/download_data.py         # baixa, extrai e valida a FER-2013; prepara a pasta do CK+
python -m src.common.prepare_data       # cache, limpeza, splits, relatório e (se houver) o CK+
pytest                                  # testes (não precisam dos dados reais)
```

- **`scripts/download_data.py`** é idempotente: o que já existe e está válido não é baixado de novo.
  - Sem o token, ou com erro 401/403, o script **para** e explica os dois passos acima.
  - Ele extrai `fer2013.csv` do `fer2013.tar.gz` que vem no zip da competição. Se o tar.gz faltar, usa `icml_face_data.csv`, que tem os mesmos dados, com os nomes das colunas normalizados.
  - Depois valida 35.887 linhas, 3 colunas, 2.304 pixels por linha e 28.709 / 3.589 / 3.589 por `Usage`, e grava o SHA-256 em `data/raw/fer2013/CHECKSUM.txt`.
- **`python -m src.common.prepare_data`** aceita as opções `--std-threshold <valor>` (limiar de imagem quase constante, 5 por padrão), `--skip-face-check` (pula o Viola-Jones de sinalização, que é mais lento) e `--force` (refaz os caches).

**Conferência entre máquinas.** O SHA-256 esperado do `fer2013.csv` (extraído do `fer2013.tar.gz` oficial, 301.072.766 bytes) é

```
3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b
```

O script compara o hash sozinho e avisa se ele for diferente. Também dá para conferir à mão com `certutil -hashfile data\raw\fer2013\fer2013.csv SHA256` (Windows) ou `sha256sum data/raw/fer2013/fer2013.csv` (Linux/macOS).

**Se a competição oficial der erro 403.** Algumas contas recebem 403 mesmo depois de aceitar as regras. Nesse caso, o dataset público [`deadskull7/fer2013`](https://www.kaggle.com/datasets/deadskull7/fer2013) tem **exatamente o mesmo arquivo**: o SHA-256 bate com o oficial (conferido pela Frente A em 22/11). Use-o só assim, conferindo o hash:

```powershell
.venv\Scripts\kaggle datasets download -d deadskull7/fer2013 -p data\raw\fer2013 --unzip
.venv\Scripts\python scripts\download_data.py      # valida e confere o SHA-256
.venv\Scripts\python -m src.common.prepare_data
```

> **Não use** as versões da FER-2013 em pastas de imagens (como a `msambare/fer2013` do Kaggle), porque elas perderam a divisão PublicTest/PrivateTest de que o projeto precisa. Qualquer fonte diferente das duas acima só vale se o SHA-256 bater.

## 3. CK+ (quando o acesso chegar)

O CK+ não tem download público oficial e **não deve ser baixado de espelhos** (Kaggle, GitHub, Google Drive de terceiros), por causa da licença.

1. Alguém da equipe pede o acesso aos autores pela página de recursos do laboratório do Prof. Jeffrey Cohn (Universidade de Pittsburgh).
2. Os zips chegam por e-mail. Coloque em `data/raw/ckplus/`:
   - `extended-cohn-kanade-images.zip` e `Emotion_labels.zip` (obrigatórios);
   - `FACS_labels.zip` e `Landmarks.zip` (opcionais).
3. Rode `python scripts/download_data.py --only ckplus` e depois `python -m src.common.prepare_data`.

Enquanto isso, `data/raw/ckplus/LEIA-ME.txt` repete essas instruções. Os scripts avisam que o CK+ falta e seguem sem erro.

Regras do CK+ no projeto:
- **Sequências:** só entram as que têm rótulo. O "desprezo" (rótulo 2) é descartado, e o resto é mapeado para a ordem da FER-2013.
- **Recorte do rosto:** o rosto é recortado com Viola-Jones no primeiro quadro (o maior rosto), e a mesma caixa vale para a sequência inteira. Depois, o quadro vai para cinza e é redimensionado para 48×48.
- **Classe neutro:** sai do primeiro quadro de cada sequência.

## 4. O que fica versionado

| Versionado | Fora do git |
|---|---|
| `splits/fer2013_clean.csv`: decisão de limpeza por imagem (`id, split, label, keep, reason`) | `data/raw/`: CSV da FER-2013, zips e pastas do CK+ |
| `splits/ckplus_folds.csv`: fold de cada sequência (`subject, sequence, label, fold`) | `data/processed/`: caches `.npz` e a grade de conferência da limpeza |
| [`reports/data_cleaning.md`](../reports/data_cleaning.md): o que foi removido, por motivo e por classe | `kaggle.json`, `.venv/`, `checkpoints/`, `*.pt` |
| `results/*.json`: métricas no formato do contrato | `tests/fixtures/ckplus_fake/` (gerada pelos testes) |

Os pesos treinados ficam no Google Drive da equipe: (link a adicionar).

## 5. Limpeza da FER-2013

Nenhuma imagem é apagada. A coluna `keep` decide o que entra, e **só o treino perde imagens**. A validação e o teste ficam intactos, para os números continuarem comparáveis com a literatura, e neles os problemas são só sinalizados com `flag:...`.

| Motivo | O que acontece |
|---|---|
| Duplicata exata (MD5 dos pixels) dentro do treino | Fica só a cópia de menor `id` |
| Cópia no treino de uma imagem da validação ou do teste (vazamento) | Sai do treino |
| Cópias idênticas com rótulos diferentes | Saem do treino |
| Imagem quase constante (desvio padrão < 5) | Sai do treino |
| Viola-Jones sem rosto | Só sinaliza, porque falha muito em 48×48 |

Resultado: o treino passou de 28.709 para **26.911 imagens** (1.798 removidas, 703 delas por vazamento para a validação ou o teste). Os números por motivo e classe estão em [`reports/data_cleaning.md`](../reports/data_cleaning.md).

## 6. Como usar nos códigos das frentes

```python
from src.common.data import load_fer2013, load_ckplus, EMOTIONS
from src.common.clean import class_weights
from src.common.degrade import apply_degradation, LEVELS
from src.common.metrics import evaluate, save_results
from src.common.utils import set_seed

set_seed(42)
X_tr, y_tr, ids_tr = load_fer2013("train")              # uint8 [N,48,48], int64 [N], id = linha do CSV
X_val, y_val, _ = load_fer2013("val")                   # o teste ("test") só na avaliação final
w = class_weights(y_tr)                                 # [7], esquema "balanced" do scikit-learn
X_noisy = apply_degradation(X_val, "noise", 10)         # LEVELS lista os níveis de cada degradação
Xc, yc, idc = load_ckplus(fold=0, part="train", mode="image")        # pico + neutro
seqs, ys, ids = load_ckplus(fold=0, part="test", mode="sequence")    # lista de [T,48,48]

meta = {"method": "hog_linearsvc", "track": "classic", "dataset": "fer2013", "split": "val",
        "degradation": "noise", "level": 10, "train_time_s": 12.3, "inference_ms_per_img": 0.4, "seed": 42}
save_results(evaluate(y_val, y_pred, meta))             # grava results/hog_linearsvc_fer2013_val_noise_10.json
```
