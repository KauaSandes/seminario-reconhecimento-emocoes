# Demo ao vivo: checklist do dia e roteiro

Guia da demonstração na apresentação final (Frente A). A demo é `src/cnn/webcam_demo.py`. Os detalhes técnicos e as medições estão em [`reports/frente_a_demo_semana4.md`](../reports/frente_a_demo_semana4.md).

## Comando

```powershell
# Ao vivo, no projetor (câmera USB costuma ser a 1; a câmera integrada é a 0)
.venv\Scripts\python -m src.cnn.webcam_demo --camera 1 --fullscreen

# Plano B: vídeo gravado antes, em loop
.venv\Scripts\python -m src.cnn.webcam_demo --video C:\demo\reserva.mp4 --loop --fullscreen
```

Sem argumentos de modelo, a demo carrega `checkpoints/resnet18_final.pt` e `checkpoints/cnn_scratch_final.pt`. Se os finais não existirem, ela usa `resnet18.pt` e `cnn_scratch.pt` e avisa no terminal.

| Tecla | Ação |
|---|---|
| `q` ou `ESC` | sai |
| `espaço` | congela o quadro e mostra o Grad-CAM do rosto ao lado do recorte; de novo, volta ao vivo |
| `m` | alterna entre a ResNet-18 e a CNN do zero |
| `p` | modo jogo: sorteia uma emoção, 5 s para fazer a expressão, mostra acerto ou erro e o placar |

Opções úteis para ajustar na hora: `--smooth 12` (mais alto = mais estável e mais lento para reagir), `--min-conf 0.40` (mais alto = mais "incerto"), `--margin 0.1`, `--all-faces` (classifica todos os rostos, não só o maior), `--no-mirror`. Lista completa: `python -m src.cnn.webcam_demo --help`.

A demo **não grava nada** em disco e não usa a rede.

## Checklist do dia

**Na véspera**
- [ ] Notebook com o ambiente instalado (`.venv`, PyTorch, OpenCV 4.14) e os dois checkpoints em `checkpoints/`.
- [ ] Rodar a demo uma vez **sem internet** (Wi-Fi desligado) para garantir que nada depende de rede.
- [ ] Vídeo de reserva copiado para o notebook (fora do repositório) e conferido com `--video ... --loop`.
- [ ] Segundo notebook com tudo instalado, se possível, ou pelo menos o vídeo de reserva num pendrive.
- [ ] Bateria carregada e carregador na mochila.

**Na sala, antes de começar**
- [ ] Webcam USB externa num tripé, na altura do rosto, a cerca de 1 m de onde o voluntário vai ficar.
- [ ] Luz de frente para o rosto; sem janela nem luz forte atrás da pessoa.
- [ ] Fundo atrás do voluntário sem outras pessoas, se der (a demo segue só o maior rosto, mas o fundo limpo ajuda).
- [ ] Projetor espelhando a tela do notebook; abrir com `--fullscreen` e conferir se dá para ler as barras do fundo da sala.
- [ ] Descobrir o índice da câmera USB (`--camera 1`, `2`...) e testar com alguém da equipe.
- [ ] Deixar o terminal com o comando do plano B já digitado numa segunda aba.

**Se algo der errado**
- Câmera não abre ou cai: a demo tenta reconectar por 10 s sozinha. Se não voltar, sair (`q`) e rodar o plano B com o vídeo.
- Rosto não é detectado: aproximar a pessoa, melhorar a luz de frente, tirar boné; óculos escuros atrapalham.
- Previsões pulando demais: subir `--smooth` (por exemplo 20). Muitas vezes "incerto": baixar `--min-conf` para 0.30.
- Demo lenta (FPS no rodapé abaixo de 10): usar a CNN do zero (`m`), que é cerca de 1,7× mais rápida na CPU.

## Roteiro da demonstração (3 a 4 minutos)

1. **Abrir a apresentação com a demo** (30 s). Avisar a turma: o modelo acerta **cerca de 67% na validação** da FER-2013 (ResNet-18); humanos ficam em torno de 65% nessa base. Ele vai errar, e os erros também contam a história.
2. **Um membro da equipe faz as 7 expressões** (1 min), na ordem do painel: raiva, nojo, medo, alegria, tristeza, surpresa, neutro. Mostra que as barras mudam e que o "incerto" aparece nas transições.
3. **Um voluntário da turma** (1,5 min), uma emoção por vez, das fáceis para as difíceis:
   - alegria → surpresa → neutro (o modelo costuma acertar);
   - tristeza → raiva → medo → nojo (as difíceis: nojo tem só 56 imagens na validação e é a classe mais rara).
   - Quando errar, **apontar nas barras qual era a segunda opção**: as confusões mais comuns são medo ↔ tristeza, tristeza ↔ neutro e raiva ↔ tristeza, as mesmas da matriz de confusão.
4. **Congelar com espaço** num acerto (30 s) e mostrar o Grad-CAM: onde a rede olhou (boca e olhos), ligando à parte de interpretação.
5. Opcional, se sobrar tempo: **modo jogo** (`p`) com o voluntário, ou `m` para mostrar a CNN do zero errando mais.

## Passos manuais pendentes (equipe)

- [ ] Rodar a demo numa câmera de verdade com Antonio e Kauã fazendo as 7 expressões. Anotar o que falha (luz, ângulo, distância, óculos, pessoas no fundo) e ajustar `--smooth`, `--min-conf` e `--margin`. Registrar em `reports/frente_a_demo_semana4.md`, seção 5.
- [ ] Gravar o vídeo de reserva: um membro fazendo as 7 expressões, uns 5 s cada, com boa luz. Fica no notebook e no Drive, **nunca no git**.
- [ ] Quando os checkpoints finais do Kauã estiverem no Drive, copiar para `checkpoints/`, rodar de novo e reajustar os parâmetros.
- [ ] Ensaiar na sala da apresentação, com o projetor, antes da semana 5.
