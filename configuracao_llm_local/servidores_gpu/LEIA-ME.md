# Testes com pessoas em vários computadores

```
 PCs do laboratório (só navegador)  ->  notebook (site + jogo + dados)  --túnel SSH-->  GPU 1 e GPU 2 (só a LLM)
```

* **PCs do laboratório:** abrem um endereço no navegador. Nada a instalar.
* **Notebook:** roda `executar_bateria.py pessoas`, que é o site, a lógica da série, os
  questionários e **todos os dados** (`participantes/`, `bateria_de_testes/`).
* **Servidores com GPU:** só calculam os lances. O Ollama deles roda como usuário
  comum, na porta 11500, preso ao `127.0.0.1` da própria máquina. O notebook
  chega nele por túnel SSH. Nada fica exposto na rede da faculdade, nenhum dado
  de participante sai do notebook, e não é preciso `sudo`.

Cada participante fica numa GPU só, do começo ao fim da série, e o registro
(`participantes/series/P###.json`, campo `servidor_llm`) diz qual foi. O
notebook entra como **reserva** (1 jogador) se as GPUs estiverem cheias ou fora.

---

## 1. Quando chegarem as chaves SSH (uma vez só)

**1.1 Do laboratório, você precisa de:** endereço das duas máquinas, seu usuário
nelas, o arquivo da chave privada e se há uma "máquina de entrada" (bastion)
no caminho.

**1.2 Chave e configuração** (no notebook):
1. Copie o arquivo da chave para `C:\Users\<você>\.ssh\`. **Nunca** dentro da
   pasta do projeto (o `.gitignore` bloqueia, mas não arrisque).
2. Copie os blocos de `ssh_config.exemplo` para `C:\Users\<você>\.ssh\config`
   e preencha o que está entre `<...>`.

**1.3 Primeira conexão, à mão** (confira a "impressão digital" e responda `yes`):
```
ssh tcc-gpu1
nvidia-smi        # anote a GPU e a memória (RTX 5060 = 8 GB; 5060 Ti = 16 GB)
exit
```
Repita com `tcc-gpu2`. Daqui em diante tudo roda sem senha.

**1.4 Instalar Ollama + modelo nas duas GPUs** (com o Ollama do notebook aberto):
```
python executar_bateria.py pessoas --preparar-gpus
```
O comando envia os scripts e instala **a mesma versão de Ollama do notebook**.
Depois baixa o `qwen2.5:7b-instruct` e cria o `tcc-qwen-local` com o
`Modelfile.qwen-local` do projeto. Se os servidores **não tiverem internet**:
```
python executar_bateria.py pessoas --preparar-gpus --copiar-modelo
```
Esse envia do notebook os pesos exatos (~4,7 GB) e o Modelfile completo,
incluindo o template de *tool calling*.

**1.5 Conferir se é o MESMO modelo das baterias:**
```
python executar_bateria.py pessoas --tuneis --verificar
```
Tem que terminar em **"TUDO CERTO"**. A verificação compara com o notebook os
PESOS (hash do arquivo do modelo), o template, o prompt de sistema, os
parâmetros (`num_ctx`, `temperature`, `top_p`, `repeat_penalty`) e a versão do
Ollama, e cronometra um lance em cada GPU. (O "digest" que o `ollama list`
mostra pode sair diferente mesmo com tudo isso igual: ele muda só com a ordem
das linhas `PARAMETER`.)

**1.6 Teste de carga** (8 jogadores simulados pensando 4-12 s por lance):
```
python executar_bateria.py pessoas --tuneis --teste-carga 8
```
Até ~5 s de mediana, a experiência fica igual à da versão desktop. Se ficar
bem acima disso, baixe `max_jogadores` em `servidores.json` (ex.: 4 → 3). Numa
GPU de 8 GB, comece com 2.

**1.7 Rede:** os PCs do laboratório precisam enxergar o notebook. Rode o site em
ensaio e abra o endereço impresso num PC do laboratório:
```
python executar_bateria.py pessoas --tuneis --modo-teste
```
Na primeira vez, o Windows pergunta se libera o Python na rede: libere **só
para redes privadas/da faculdade**. Se o PC do laboratório não abrir a página,
a rede isola as máquinas. Fale com o laboratório; o plano B é rodar o site num
dos servidores.

`--modo-teste` grava tudo numa pasta temporária: dá para ensaiar à vontade sem
sujar os dados reais.

---

## 2. No dia dos testes

**Antes do primeiro dia válido:** preencha o topo de `codigos/humano/termo.py`
(nome, orientação, instituição, contato e duração). Sem isso o site só sobe em
`--modo-teste`.

**Rede da faculdade (descoberto no piloto de 06/10):**

| Rede do notebook | Os PCs abrem o site? | O notebook alcança as GPUs? |
|---|---|---|
| Wi-Fi que alcança as GPUs | sim, quem também estiver nessa rede | sim |
| Wi-Fi rede institucional | — | **não** (esta rede não alcança as GPUs) |
| Cabo da rede institucional (laboratório) | sim, se o perfil da rede for Privada | a confirmar no dia |

Se, no cabo, o terminal avisar "Nenhuma GPU alcançável", **ligue também o
Wi-Fi que alcança as GPUs**: os PCs continuam entrando pelo cabo, e o caminho até as GPUs
(<faixa dos servidores>) passa sozinho pelo Wi-Fi, que está na mesma faixa delas. Se o
terminal marcar o endereço do cabo como "BLOQUEADO pelo firewall", troque o
perfil daquela rede para Privada (ou rode o comando que ele mostrar).

1. Notebook **na tomada** (na bateria a GPU dele fica ~4x mais lenta), na rede
   da faculdade, com o Ollama aberto e com um pen drive (ou pasta do OneDrive)
   para o backup. **Não feche a tampa**: o site impede a suspensão por
   inatividade, mas fechar a tampa ainda suspende o Windows.
2. ```
   python executar_bateria.py pessoas --tuneis --backup E:/
   ```
   (troque `E:/` pela letra do pen drive, ou ponha `TCC_PASTA_BACKUP=E:/` no
   `.env`). A cada série encerrada, e a cada avaliação respondida, os dados
   dos participantes são copiados para `E:/backup_tcc_participantes/`. Só o
   que mudou é copiado, e nada é apagado lá. O terminal mostra o endereço para os PCs
   (`http://<IP>:8000/?c=<código>`), o **código de acesso** e o endereço do
   **painel do pesquisador**.
3. Abra o painel no notebook: quem está jogando, em qual GPU, o placar e há
   quanto tempo sem sinal. Também aparecem os avisos de **notebook na
   bateria** e de **backup desligado ou falhando**.
4. Em cada PC do laboratório, abra o endereço com `?c=<código>`. O código fica
   guardado naquela aba: ao terminar, o participante (ou você) clica em
   **"Próximo participante"**.
5. Para fixar o código e a chave do painel entre um dia e outro, ponha no `.env`:
   `TCC_CODIGO_ACESSO=123456` e `TCC_CHAVE_ADMIN=<algo difícil>`.
6. Ao final: Ctrl+C no notebook. Séries em andamento são descartadas; as
   concluídas ficam salvas, e uma última cópia vai para o backup.
7. Para ver como está a coleta (quantos por domínio x nível de histórico,
   abandonos, séries por GPU, lances aleatórios por falha do servidor):
   ```
   python executar_bateria.py pessoas --relatorio
   ```

**Comandos úteis:**

| Situação | Comando |
|---|---|
| Ver se o Ollama está no ar nas GPUs | `python executar_bateria.py pessoas --gpus status` |
| Um servidor reiniciou | `python executar_bateria.py pessoas --gpus iniciar` |
| Desligar o Ollama das GPUs no fim | `python executar_bateria.py pessoas --gpus parar` |

**O que acontece se...**

| Problema | Comportamento |
|---|---|
| O túnel SSH cai | reabre sozinho (o terminal avisa); o lance em curso espera |
| Uma GPU sai do ar **no meio de uma série** | depois de 2 falhas de conexão seguidas (ou 1 resposta travada por mais de 60 s), a série passa para a outra GPU (ou o notebook) e continua; fica registrado em `trocas_de_servidor` |
| Uma GPU sai do ar | o painel mostra; novos participantes vão para a outra GPU ou para o notebook |
| Nenhuma GPU responde | no 1º lance sem resposta, o sistema joga um lance aleatório marcado `fallback_por_infra` (a análise o desconta); no 2º seguido, o jogo é anulado e a série termina com "problema técnico" (~40 s, ou ~3 min se a GPU travar), com os jogos já concluídos salvos |
| A pessoa clica em "Retirar minha participação" | a série para e TUDO dela é apagado na hora, inclusive do backup; o código não é dado a mais ninguém |
| Alguém pede depois, por e-mail, para retirar os dados | `python executar_bateria.py pessoas --retirar P009` (mostra o que vai apagar e pede para digitar o código) |
| Alguém erra o código de acesso 10 vezes seguidas | aquele computador fica 10 min bloqueado (os outros continuam entrando) |
| O notebook sai da tomada | aviso no terminal e no painel |
| Todas as vagas ocupadas | o questionário avisa "aguarde um ou dois minutos" e a pessoa tenta de novo |
| O participante fecha a aba | o jogo em andamento é descartado na hora e a série termina (igual à versão desktop) |
| O PC desliga ou a rede cai | depois de 150 s sem sinal, o mesmo descarte |
| O notebook é desligado à força | ao subir o site de novo, os restos de jogos incompletos são apagados |

## Arquivos desta pasta

| Arquivo | Para quê |
|---|---|
| `servidores.json` | as GPUs: nome do Host no `~/.ssh/config`, portas, `max_jogadores`; `"ativo": false` desliga uma |
| `ssh_config.exemplo` | blocos para o seu `~/.ssh/config` |
| `preparar_servidor.sh` | roda nos servidores (enviado pelo `--preparar-gpus`) |
| `ollama_tcc.sh` | liga/desliga/consulta o Ollama do TCC nos servidores |
