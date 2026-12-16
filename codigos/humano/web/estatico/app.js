// Fluxo do participante -- o mesmo da versão desktop (codigos/humano/interface.py):
// termo -> questionário -> instruções -> série melhor-de-5 -> avaliação -> fim.
// Toda a lógica do jogo roda no servidor; aqui só se desenha e se lê clique.
"use strict";

const LARGURA = 640, ALTURA = 610;
const HUMANO = "HUMANO", LLM = "LLM";
const el = (id) => document.getElementById(id);

const st = {
  token: null, conteudo: null, codigo: null,
  etapa: "inicio", tabuleiro: null, legais: new Map(), selecionada: null,
  obrigatoria: false, ultimoLance: null, serieAcabou: false, vagas: null, fimSerie: null,
  consultando: false, vista: null,
};

// --- rede -------------------------------------------------------------------
async function api(metodo, rota, corpo) {
  const opcoes = { method: metodo, headers: {} };
  if (metodo === "GET") {
    const q = new URLSearchParams({ ...(corpo || {}), token: st.token || "" });
    rota += "?" + q.toString();
  } else {
    opcoes.headers["Content-Type"] = "application/json";
    opcoes.body = JSON.stringify({ ...(corpo || {}), token: st.token });
  }
  const resp = await fetch(rota, opcoes);
  const dados = await resp.json().catch(() => ({}));
  if (!resp.ok) { const e = new Error(dados.erro || "erro " + resp.status); e.status = resp.status; throw e; }
  return dados;
}

// --- utilidades de tela --------------------------------------------------------
function limpar() { const t = el("tela"); t.replaceChildren(); return t; }
function criar(tag, attrs = {}, ...filhos) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "classe") n.className = v;
    else if (k === "texto") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v !== null && v !== undefined) n.setAttribute(k, v === true ? "" : v);
  }
  for (const f of filhos) if (f) n.append(f);
  return n;
}
function textoRico(trechos) {
  const caixa = criar("div", { classe: "texto-rico" });
  for (const [tag, texto] of trechos) {
    if (tag === "titulo") caixa.append(criar("h3", { texto: texto.trim() }));
    else if (tag === "negrito") caixa.append(criar("strong", { texto }));
    else if (tag === "destaque") caixa.append(criar("span", { classe: "destaque", texto: texto.trim() }));
    else caixa.append(document.createTextNode(texto));
  }
  return caixa;
}
function botao(texto, aoClicar, primario = false, desativado = false) {
  return criar("button", { texto, onclick: aoClicar, classe: primario ? "primario" : "", disabled: desativado });
}

// --- 0) código de acesso (o pesquisador digita uma vez por computador) --------
async function inicio() {
  st.conteudo = await api("GET", "/api/conteudo");
  const daUrl = new URLSearchParams(location.search).get("c");
  st.codigo = daUrl || sessionStorage.getItem("codigo_acesso");
  if (daUrl) history.replaceState(null, "", location.pathname);
  if (st.codigo) {
    try { await novaSessao(); return; } catch (e) { sessionStorage.removeItem("codigo_acesso"); }
  }
  telaCodigo();
}

function telaCodigo(erro = "") {
  st.etapa = "inicio";
  const t = limpar();
  const campo = criar("input", { type: "password", autocomplete: "off" });
  const msg = criar("div", { classe: "erro", texto: erro });
  const entrar = async () => {
    st.codigo = campo.value.trim();
    try { await novaSessao(); } catch (e) { msg.textContent = e.message; }
  };
  campo.addEventListener("keydown", (e) => { if (e.key === "Enter") entrar(); });
  t.append(criar("div", { classe: "cartao" },
    criar("h1", { texto: "Código de acesso" }),
    criar("p", { texto: "Digite o código informado pelo pesquisador." }),
    campo, " ", botao("Entrar", entrar, true), msg));
  campo.focus();
}

async function novaSessao() {
  const r = await api("POST", "/api/entrar", { codigo: st.codigo });
  sessionStorage.setItem("codigo_acesso", st.codigo);
  Object.assign(st, { token: r.token, tabuleiro: null, legais: new Map(), selecionada: null,
                      obrigatoria: false, ultimoLance: null, serieAcabou: false, vagas: null, fimSerie: null,
                      idParticipante: null });
  mostrarParticipante(null);
  telaTermo();
}

// --- 1) termo --------------------------------------------------------------------
function telaTermo() {
  st.etapa = "termo";
  const t = limpar(), termo = st.conteudo.termo;
  const continuar = botao("Concordo — continuar", async () => {
    const r = await api("POST", "/api/consentir");
    mostrarParticipante(r.id_participante);
    telaAntes(r.id_participante);
  }, true, true);
  const caixa = criar("input", { type: "checkbox", onchange: (e) => { continuar.disabled = !e.target.checked; } });
  t.append(criar("div", { classe: "cartao" },
    criar("h1", { texto: termo.titulo }), textoRico(termo.texto),
    criar("label", { classe: "concordo" }, caixa, criar("span", { texto: termo.concordo })),
    criar("div", { classe: "linha-botoes" },
      botao("Não quero participar", async () => { await api("POST", "/api/recusar"); telaRecusou(); }),
      continuar)));
}

function telaRecusou() {
  st.etapa = "fim";
  const t = limpar();
  t.append(criar("div", { classe: "cartao" },
    criar("h1", { texto: "Tudo bem, obrigado!" }),
    criar("p", { texto: "Nenhum dado foi registrado." }),
    criar("div", { classe: "linha-botoes direita" }, botao("Voltar ao início", novaSessao, true))));
}

// --- 2) questionário antes -----------------------------------------------------
function telaAntes(idParticipante) {
  st.etapa = "antes";
  const t = limpar(), respostas = {};
  const msg = criar("div", { classe: "erro" });
  const continuar = botao("Continuar", async () => {
    continuar.disabled = true;
    msg.textContent = "";
    try { await api("POST", "/api/antes", { respostas }); telaInstrucoes(); }
    catch (e) { msg.textContent = e.message; continuar.disabled = false; }
  }, true, true);
  const cartao = criar("div", { classe: "cartao" },
    criar("h1", { texto: `Antes de começar (participante ${idParticipante})` }),
    criar("p", { texto: "Responda às três perguntas. Os dados são anônimos: você é identificado só pelo código acima. " +
                        "Nenhuma pergunta é uma prova -- escolha a opção que mais se parece com você." }));
  for (const p of st.conteudo.perguntas_antes) {
    const fs = criar("fieldset", {}, criar("legend", { texto: p.pergunta }));
    for (const [valor, rotulo] of p.opcoes) {
      fs.append(criar("label", { classe: "opcao" },
        criar("input", { type: "radio", name: p.id, value: valor, onchange: () => {
          respostas[p.id] = valor;
          continuar.disabled = st.conteudo.perguntas_antes.some((q) => !respostas[q.id]);
        } }), rotulo));
    }
    cartao.append(fs);
  }
  cartao.append(criar("div", { classe: "linha-botoes direita" }, continuar), msg);
  t.append(cartao);
}

// --- 3) instruções ---------------------------------------------------------------
function telaInstrucoes() {
  st.etapa = "instrucoes";
  const t = limpar(), msg = criar("div", { classe: "erro" });
  const comecar = botao("Li e entendi — começar a série", async () => {
    comecar.disabled = true;
    msg.textContent = "";
    try { await api("POST", "/api/iniciar"); telaJogo(); }
    catch (e) { msg.textContent = e.message; comecar.disabled = false; }
  }, true);
  t.append(criar("div", { classe: "cartao" }, criar("h1", { texto: "Instruções do jogo" }),
    textoRico(st.conteudo.regras), criar("div", { classe: "linha-botoes direita" }, comecar), msg));
}

// --- 4) jogo -----------------------------------------------------------------------
function telaJogo() {
  st.etapa = "jogo";
  const t = limpar();
  const canvas = criar("canvas");
  canvas.addEventListener("click", aoClicar);
  st.ui = {
    jogoN: criar("div", { classe: "jogo-n", texto: "Jogo 1 de " + st.conteudo.max_jogos }),
    placar: criar("div", { classe: "placar", texto: "Você 0  x  0 LLM" }),
    status: criar("div", { classe: "status", texto: "Preparando o jogo..." }),
    alerta: criar("div", { classe: "alerta" }),
    llm: criar("div", { classe: "caixa-llm" }),
    desistir: botao("Desistir deste jogo", desistir),
    continuar: botao("Próximo jogo", continuar, true),
  };
  st.ui.continuar.hidden = true;
  const u = st.ui;
  t.append(criar("div", { classe: "jogo" }, canvas,
    criar("div", { classe: "painel" }, u.jogoN, u.placar, u.status, u.alerta,
      criar("div", { classe: "rotulo", texto: "Última jogada da LLM:" }), u.llm, u.desistir, u.continuar)));
  st.vista = new Tabuleiro3D(canvas, LARGURA, ALTURA);
  desenhar();
  if (!st.consultando) { st.consultando = true; consultar(); }
}

function estadoVista() {
  return { tabuleiro: st.tabuleiro, legais: st.legais, selecionada: st.selecionada,
           obrigatoria: st.obrigatoria, ultimoLance: st.ultimoLance };
}
function desenhar() { if (st.vista && !st.vista.animando) st.vista.desenhar(estadoVista()); }

function aoClicar(ev) {
  if (!st.legais.size || st.vista.animando) return;
  const r0 = ev.target.getBoundingClientRect();
  const px = (ev.clientX - r0.left) * LARGURA / r0.width, py = (ev.clientY - r0.top) * ALTURA / r0.height;
  const casa = st.vista.casaNoPonto(px, py, st.tabuleiro);
  if (!casa) return;
  const [r, c] = casa, k = r + "," + c;
  const sel = st.selecionada;
  if (sel && (st.legais.get(sel[0] + "," + sel[1]) || new Map()).has(k)) { enviarLance([sel[0], sel[1], r, c]); return; }
  if (st.legais.has(k)) { st.selecionada = [r, c]; st.ui.alerta.textContent = ""; desenhar(); return; }
  const peca = st.tabuleiro && st.tabuleiro[r][c];
  if (peca && peca[0] === BRANCO) {
    st.ui.alerta.textContent = st.obrigatoria
      ? `Captura obrigatória! Você precisa capturar ${maximoCapturas()} peça(s) -- só as peças marcadas em vermelho podem se mover.`
      : "Essa peça não tem movimentos.";
  } else { st.selecionada = null; desenhar(); }
}
function maximoCapturas() {
  let m = 0;
  for (const d of st.legais.values()) for (const n of d.values()) m = Math.max(m, n);
  return m;
}

async function enviarLance(lance) {
  st.legais = new Map(); st.selecionada = null; st.obrigatoria = false;
  st.ui.alerta.textContent = "";
  st.ui.status.textContent = "Lance enviado...";
  desenhar();
  try { await api("POST", "/api/lance", { lance }); } catch (e) { st.ui.alerta.textContent = e.message; }
}

async function desistir() {
  if (!st.legais.size) return;
  if (!confirm("Desistir deste jogo? Ele conta como derrota para você.")) return;
  st.legais = new Map(); st.selecionada = null; desenhar();
  await api("POST", "/api/desistir").catch(() => {});
}

async function continuar() {
  if (st.serieAcabou) {
    // A lista de jogos chega em `serie_encerrada`, logo depois de `jogo_terminado`.
    if (st.vagas) telaAvaliacao(); else setTimeout(continuar, 150);
    return;
  }
  st.ui.continuar.hidden = true;
  st.ui.desistir.hidden = false;
  await api("POST", "/api/continuar").catch((e) => { st.ui.alerta.textContent = e.message; });
}

// --- eventos do servidor (consulta a cada 0,4 s) -------------------------------
async function consultar() {
  while (st.consultando) {
    try {
      const r = await api("GET", "/api/eventos");
      el("aviso-conexao").hidden = true;
      for (const ev of r.eventos) tratar(ev);
    } catch (e) {
      if (e.status === 401) { st.consultando = false; telaFim(true, "A sessão expirou."); break; }
      el("aviso-conexao").hidden = false;
    }
    await new Promise((ok) => setTimeout(ok, 400));
  }
}

function tratar(ev) {
  if (st.etapa === "retirado") return;     // um evento atrasado não pode redesenhar o jogo
  const u = st.ui;
  switch (ev.tipo) {
    case "jogo_iniciado":
      u.jogoN.textContent = `Jogo ${ev.vaga} de ${st.conteudo.max_jogos}` + (ev.repeticao ? "  (repetido: o anterior empatou)" : "");
      placar(ev.placar);
      u.status.textContent = "Preparando o jogo...";
      u.alerta.textContent = "";
      u.continuar.hidden = true; u.desistir.hidden = false;
      st.ultimoLance = null;
      u.llm.textContent = "";
      break;
    case "tabuleiro": {
      const anterior = st.tabuleiro;
      st.tabuleiro = ev.tabuleiro;
      const casas = [...(ev.ultimo_lance || "").matchAll(/\[(\d+),(\d+)\]/g)].slice(0, 2).map((m) => [+m[1], +m[2]]);
      if (ev.de_quem === "llm" && ev.ultimo_lance) {
        st.ultimoLance = casas;
        let texto = ev.ultimo_lance.split("[FALLBACK")[0].trim();
        if (ev.ultimo_lance.includes("FALLBACK")) texto += "\n(a LLM não respondeu validamente; o sistema jogou por ela)";
        u.llm.textContent = `${texto}\n\nJustificativa:\n${ev.motivo || "(sem justificativa)"}`;
      }
      if (anterior && casas.length === 2 && (ev.de_quem === "llm" || ev.de_quem === "humano")) {
        st.vista.animar(estadoVista(), anterior, casas[0], casas[1], desenhar);
      } else desenhar();
      break;
    }
    case "vez_llm": {
      const base = st.conteudo.texto_pensando || "A LLM está pensando...";
      const inicio = Date.now();
      u.status.textContent = base;
      clearInterval(st.relogioLLM);
      st.relogioLLM = setInterval(() => {
        if (!u.status.textContent.startsWith(base)) { clearInterval(st.relogioLLM); return; }
        u.status.textContent = `${base} (${Math.round((Date.now() - inicio) / 1000)} s)`;
      }, 1000);
      break;
    }
    case "vez_humano":
      st.tabuleiro = ev.tabuleiro;
      st.legais = new Map(ev.legais.map(([r, c, ds]) => [r + "," + c, new Map(ds.map(([r2, c2, n]) => [r2 + "," + c2, n]))]));
      st.obrigatoria = ev.obrigatoria;
      st.selecionada = null;
      u.status.textContent = "Sua vez (brancas)";
      if (ev.obrigatoria) u.alerta.textContent = `CAPTURA OBRIGATÓRIA: capture ${maximoCapturas()} peça(s).`;
      desenhar();
      break;
    case "jogo_terminado":
      st.legais = new Map(); st.selecionada = null;
      placar(ev.placar);
      u.status.textContent = ev.resultado === HUMANO ? "Você venceu este jogo!"
        : ev.resultado === LLM ? (ev.desistencia ? "Você desistiu: vitória da LLM." : "A LLM venceu este jogo.")
        : "Empate por limite de lances.";
      u.alerta.textContent = "";
      u.desistir.hidden = true;
      st.serieAcabou = ev.serie_encerrada;
      u.continuar.textContent = ev.serie_encerrada ? "Ir para a avaliação" : "Próximo jogo";
      u.continuar.hidden = false;
      desenhar();
      break;
    case "jogo_anulado":
      u.status.textContent = ev.vai_repetir ? "Problema técnico com a LLM: este jogo foi anulado e será repetido."
                                            : "Problema técnico com a LLM: a série foi encerrada.";
      break;
    case "serie_encerrada":
      st.vagas = ev.vagas;
      st.fimSerie = ev;
      st.consultando = false;
      if (ev.interrompida) telaFim(true);
      break;
    case "erro":
      alert("Ocorreu um erro e a série foi interrompida:\n" + ev.mensagem);
      break;
  }
}
function placar(p) { st.ui.placar.textContent = `Você ${p.humano}  x  ${p.llm} LLM`; }

// --- 5) avaliação ------------------------------------------------------------------
function telaAvaliacao() {
  st.etapa = "avaliacao";
  const t = limpar(), c = st.conteudo, resp = {};
  const msg = criar("div", { classe: "erro" });
  const enviar = botao("Enviar avaliação", async () => {
    enviar.disabled = true;
    try { await api("POST", "/api/depois", { respostas: resp }); telaFim(false); }
    catch (e) { msg.textContent = e.message; enviar.disabled = false; }
  }, true, true);
  const perguntarEstilo = c.perguntar_estilo !== false;
  const obrigatorias = [...c.afirmacoes.map(([k]) => k), "dificuldade_percebida",
                        ...(perguntarEstilo ? st.vagas.map((v) => "estilo_percebido_jogo_" + v) : [])];
  const marcar = (k, v) => { resp[k] = v; enviar.disabled = obrigatorias.some((x) => resp[x] === undefined); };

  const tabela = criar("table", { classe: "likert" });
  const cab = criar("tr", {}, criar("th", { texto: "" }));
  for (const [v, rotulo] of c.escala) cab.append(criar("th", { texto: `${v}\n${rotulo}` }));
  tabela.append(cab);
  for (const [k, frase] of c.afirmacoes) {
    const tr = criar("tr", {}, criar("td", { texto: frase }));
    for (const [v] of c.escala) {
      tr.append(criar("td", { classe: "radio" }, criar("input", { type: "radio", name: k, onchange: () => marcar(k, v) })));
    }
    tabela.append(tr);
  }
  const dif = criar("fieldset", {}, criar("legend", { texto: "Como foi a dificuldade da LLM para você?" }));
  const linhaDif = criar("div", { classe: "estilos" });
  for (const [v, rotulo] of c.dificuldade) {
    linhaDif.append(criar("label", { classe: "opcao" }, criar("input", { type: "radio", name: "dif", onchange: () => marcar("dificuldade_percebida", v) }), rotulo));
  }
  dif.append(linhaDif);
  const est = criar("fieldset", {}, criar("legend", { texto: "Que estilo você percebeu na LLM em cada jogo?" }));
  for (const vaga of (perguntarEstilo ? st.vagas : [])) {
    const linha = criar("div", { classe: "estilos" });
    for (const [v, rotulo] of c.estilos) {
      linha.append(criar("label", { classe: "opcao" }, criar("input", { type: "radio", name: "estilo" + vaga, onchange: () => marcar("estilo_percebido_jogo_" + vaga, v) }), rotulo));
    }
    est.append(criar("strong", { texto: "Jogo " + vaga }), linha);
  }
  t.append(criar("div", { classe: "cartao" },
    criar("h1", { texto: "Avalie a LLM pelas jogadas dela" }),
    criar("p", { texto: "Pense nos jogos que você acabou de jogar. Marque o quanto você concorda com cada frase." }),
    tabela, dif, ...(perguntarEstilo ? [est] : []), criar("div", { classe: "linha-botoes direita" }, enviar), msg));
  window.scrollTo(0, 0);
}

// --- 6) fim ------------------------------------------------------------------------
function telaFim(interrompida, extra = "") {
  st.etapa = "fim";
  st.consultando = false;
  const t = limpar(), f = st.fimSerie || {};
  let texto;
  if (interrompida) texto = extra || "A série foi encerrada por um problema técnico. Os jogos já concluídos ficaram salvos.";
  else {
    texto = { HUMANO: "Você venceu a série!", LLM: "A LLM venceu a série." }[f.vencedor] || "A série terminou sem vencedor.";
    if (f.placar) texto += `\nPlacar final: você ${f.placar.humano} x ${f.placar.llm} LLM.`;
  }
  // O termo pede este código para retirar os dados: ele precisa ficar visível no fim.
  const codigo = st.idParticipante ? criar("div", { classe: "codigo-final" },
    criar("div", { texto: "Seu código de participante:" }),
    criar("div", { classe: "codigo-grande", texto: st.idParticipante }),
    criar("div", { classe: "codigo-dica", texto: "Anote se quiser, depois, pedir a retirada dos seus dados." })) : "";
  t.append(criar("div", { classe: "cartao" },
    criar("h1", { texto: "Obrigado por participar!" }),
    criar("p", { classe: "texto-rico", texto }),
    codigo,
    criar("div", { classe: "linha-botoes direita" }, botao("Próximo participante", novaSessao, true))));
}

// --- retirar a participação (qualquer tela depois do termo) ------------------------
function mostrarParticipante(id) {
  st.idParticipante = id;
  el("codigo-participante").textContent = id ? "Participante " + id : "";
  el("retirar").hidden = !id;
}

el("retirar").onclick = async () => {
  if (!st.idParticipante || st.etapa === "retirado") return;
  const ok = confirm("Retirar sua participação?\n\nTodas as suas respostas e jogadas serão APAGADAS " +
                     "agora e não entrarão na pesquisa. Isso não pode ser desfeito.");
  if (!ok) return;
  const id = st.idParticipante;
  st.etapa = "retirado";
  st.consultando = false;
  el("retirar").hidden = true;
  const t = limpar();
  t.append(criar("div", { classe: "cartao" }, criar("h1", { texto: "Apagando seus dados..." }),
    criar("p", { texto: "Isso leva alguns segundos." })));
  let texto = `Os dados do participante ${id} foram apagados e não entrarão na pesquisa.`;
  try { await api("POST", "/api/retirar"); }
  catch (e) { texto = `Não consegui apagar agora (${e.message}). Avise o pesquisador e informe o código ${id}.`; }
  limpar().append(criar("div", { classe: "cartao" },
    criar("h1", { texto: "Participação retirada" }),
    criar("p", { classe: "texto-rico", texto: texto + "\nObrigado pelo seu tempo." }),
    criar("div", { classe: "linha-botoes direita" }, botao("Voltar ao início", novaSessao, true))));
};

// --- sair da página no meio da série ---------------------------------------------
window.addEventListener("beforeunload", (e) => {
  if (st.etapa === "jogo" && st.consultando) { e.preventDefault(); e.returnValue = ""; }
});
window.addEventListener("pagehide", () => {
  if (st.token && ["antes", "instrucoes", "jogo"].includes(st.etapa)) {
    navigator.sendBeacon("/api/sair", new Blob([JSON.stringify({ token: st.token })], { type: "application/json" }));
  }
});

inicio().catch((e) => { limpar().append(criar("div", { classe: "cartao" }, criar("h1", { texto: "Erro" }), criar("p", { texto: e.message }))); });
