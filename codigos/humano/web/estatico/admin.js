"use strict";
const params = new URLSearchParams(location.search);
let chave = params.get("chave") || sessionStorage.getItem("chave_admin") || prompt("Chave de administrador:");
if (chave) { sessionStorage.setItem("chave_admin", chave); history.replaceState(null, "", location.pathname); }

function linha(celulas, cab = false) {
  const tr = document.createElement("tr");
  for (const c of celulas) {
    const td = document.createElement(cab ? "th" : "td");
    if (c instanceof Node) td.append(c); else td.textContent = c;
    tr.append(td);
  }
  return tr;
}
function marca(ok, texto) { const s = document.createElement("span"); s.className = ok ? "ok" : "ruim"; s.textContent = texto; return s; }

async function atualizar() {
  try {
    const r = await fetch("/api/admin/estado?" + new URLSearchParams({ chave }));
    const d = await r.json();
    if (!r.ok) throw new Error(d.erro);
    document.getElementById("erro").textContent = "";
    const ativos = d.sessoes.filter((s) => ["jogo", "instrucoes", "antes", "termo"].includes(s.etapa)).length;
    document.getElementById("resumo").textContent =
      `${ativos} participante(s) em andamento  |  vagas livres nas GPUs: ${d.capacidade_livre}`;
    const caixaLink = document.getElementById("link-sala");
    const livres = (d.links || []).filter((l) => !l.bloqueado);
    const principal = livres[0] || (d.links || [])[0];
    caixaLink.replaceChildren();
    if (principal) {
      const codigo = document.createElement("code");
      codigo.textContent = principal.url;
      caixaLink.append("Link para a sala: ", codigo);
      if (principal.bloqueado) caixaLink.append(" ", marca(false, "(bloqueado pelo firewall)"));
      for (const l of d.links.filter((x) => x !== principal)) {
        const s = document.createElement("div");
        s.className = "outro";
        s.textContent = `outra rede (${l.placa}, "${l.rede}"): ${l.url}` + (l.bloqueado ? " (bloqueado)" : "");
        caixaLink.append(s);
      }
    }
    const alertas = [];
    if (d.energia && d.energia.na_tomada === false)
      alertas.push(marca(false, `Notebook NA BATERIA (${d.energia.bateria}%): ligue na tomada.`));
    if (!d.backup) alertas.push(marca(false, "Backup desligado: os dados só existem neste notebook."));
    else if (d.backup.erro) alertas.push(marca(false, `Backup FALHOU: ${d.backup.erro}`));
    else alertas.push(marca(true, `Backup em ${d.backup.destino}` + (d.backup.ultimo ? ` (último: ${d.backup.ultimo})` : "")));
    const caixa = document.getElementById("alertas");
    caixa.replaceChildren();
    for (const a of alertas) { caixa.append(a, document.createElement("br")); }
    const ts = document.getElementById("servidores");
    ts.replaceChildren(linha(["Servidor", "Situação", "Em uso", "Ollama", "Modelo (digest)", "Observação"], true));
    for (const s of d.servidores) {
      ts.append(linha([s.nome + (s.reserva ? " (reserva)" : ""),
        marca(s.online && s.modelo_ok, s.online ? (s.modelo_ok ? "pronto" : "sem modelo") : "fora do ar"),
        `${s.em_uso} / ${s.max_jogadores}`, s.versao || "-", s.digest || "-", s.erro || ""]));
    }
    const tp = document.getElementById("sessoes");
    tp.replaceChildren(linha(["Participante", "Etapa", "Jogo", "Placar (pessoa x LLM)", "Servidor", "Sem sinal há"], true));
    for (const s of d.sessoes) {
      tp.append(linha([s.participante || "(no termo)", s.etapa, s.jogo ?? "-", s.placar, s.servidor, s.sem_sinal_s + " s"]));
    }
    document.getElementById("hora").textContent = new Date().toLocaleTimeString("pt-BR");
  } catch (e) {
    document.getElementById("erro").textContent = e.message;
    if (/chave/.test(e.message)) { sessionStorage.removeItem("chave_admin"); }
  }
}
atualizar();
setInterval(atualizar, 3000);
