// Tabuleiro 3D em <canvas> -- a mesma cena de codigos/humano/tabuleiro3d.py
// (projeção em perspectiva feita à mão, luz de Lambert, peças cilíndricas),
// para a versão web e a desktop ficarem iguais para o participante.
"use strict";

const BRANCO = 1;

const ELEVACAO_GRAUS = 52, DISTANCIA = 15.0, LUZ = [-0.45, 0.35, 0.82], AMBIENTE = 0.42;
const MOLDURA = 0.55, ESPESSURA = 0.42, RAIO_PECA = 0.37, ALTURA_PECA = 0.16;
const LADOS_CILINDRO = 22, ELEVACAO_SELECIONADA = 0.22;
const FUNDO_TOPO = [31, 42, 51], FUNDO_BASE = [74, 90, 104];
const CASA_CLARA = [236, 216, 180], CASA_ESCURA = [138, 92, 55], MADEIRA_MOLDURA = [92, 52, 28];
const PECA_BRANCA = [240, 233, 216], PECA_PRETA = [48, 40, 38], OURO = [224, 176, 40];
const COR_DESTINO = "#35b05a", COR_DESTINO_CAPTURA = "#e0a100", COR_SELECAO = "#2f7de1";
const COR_OBRIGATORIA = "#e03131", COR_ULTIMO_LANCE = "#f5c542";
const SEGUNDOS_POR_SALTO = 0.30, SEGUNDOS_POR_CASA_EXTRA = 0.06;

const hex = (rgb) => "#" + rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("");
const escala = (rgb, f) => rgb.map((v) => v * f);
const mistura = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
const normalizar = (v) => { const n = Math.hypot(...v); return v.map((c) => c / n); };
const LUZ_N = normalizar(LUZ);
function iluminar(rgb, normal) {
  const n = normalizar(normal);
  const difusa = Math.max(0, n[0] * LUZ_N[0] + n[1] * LUZ_N[1] + n[2] * LUZ_N[2]);
  return escala(rgb, AMBIENTE + (1 - AMBIENTE) * difusa);
}
const chave = (r, c) => r + "," + c;

class Tabuleiro3D {
  constructor(canvas, largura = 640, altura = 610) {
    this.canvas = canvas;
    this.largura = largura;
    this.altura = altura;
    this.dpr = window.devicePixelRatio || 1;
    canvas.width = largura * this.dpr;
    canvas.height = altura * this.dpr;
    canvas.style.width = largura + "px";
    canvas.style.aspectRatio = largura + " / " + altura;
    this.ctx = canvas.getContext("2d");
    this.theta = ELEVACAO_GRAUS * Math.PI / 180;
    this.animacao = null;
    this.poligonosCasas = new Map();
    this._ajustarEscala();
    this.fundo = document.createElement("canvas");
    this.fundo.width = canvas.width;
    this.fundo.height = canvas.height;
    this._desenharEstatico();
  }

  // --- projeção ------------------------------------------------------------
  _bruto(x, y, z) {
    const s = Math.sin(this.theta), c = Math.cos(this.theta);
    const prof = DISTANCIA - (y * c + z * s);
    const vertical = -y * s + z * c;
    return [x / prof, -vertical / prof, prof];
  }
  _ajustarEscala() {
    const lim = 4 + MOLDURA, xs = [], ys = [];
    for (const x of [-lim, lim]) for (const y of [-lim, lim]) for (const z of [0, -ESPESSURA, 1]) {
      const p = this._bruto(x, y, z); xs.push(p[0]); ys.push(p[1]);
    }
    const m = 18;
    this.foco = Math.min((this.largura - 2 * m) / (Math.max(...xs) - Math.min(...xs)),
                         (this.altura - 2 * m) / (Math.max(...ys) - Math.min(...ys)));
    this.cx = this.largura / 2 - this.foco * (Math.max(...xs) + Math.min(...xs)) / 2;
    this.cy = this.altura / 2 - this.foco * (Math.max(...ys) + Math.min(...ys)) / 2;
  }
  projetar(x, y, z = 0) {
    const p = this._bruto(x, y, z);
    return [this.cx + this.foco * p[0], this.cy + this.foco * p[1]];
  }
  // Giro de 180 graus: as Brancas (linhas 0-2 do motor) ficam embaixo, perto de quem joga.
  centroMundo(r, c) { return [(7 - c) - 3.5, (7 - r) - 3.5]; }
  _cantosCasa(r, c, z = 0, recuo = 0) {
    const [x, y] = this.centroMundo(r, c), m = 0.5 - recuo;
    return [[-m, -m], [m, -m], [m, m], [-m, m]].map(([dx, dy]) => this.projetar(x + dx, y + dy, z));
  }

  // --- primitivas ----------------------------------------------------------
  _poligono(ctx, pts, fill, stroke, largura = 1) {
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = largura; ctx.stroke(); }
  }
  _circulo(x, y, z, raio, n) {
    const pts = [];
    for (let i = 0; i < n; i++) {
      const a = 2 * Math.PI * i / n;
      pts.push(this.projetar(x + raio * Math.cos(a), y + raio * Math.sin(a), z));
    }
    return pts;
  }

  // --- cena fixa (desenhada uma vez numa camada própria) ------------------
  _desenharEstatico() {
    const ctx = this.fundo.getContext("2d");
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const grad = ctx.createLinearGradient(0, 0, 0, this.altura);
    grad.addColorStop(0, hex(FUNDO_TOPO));
    grad.addColorStop(1, hex(FUNDO_BASE));
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, this.largura, this.altura);

    const lim = 4 + MOLDURA;
    const sombra = [[-lim + 0.3, -lim + 0.6], [lim + 0.35, -lim + 0.6], [lim + 0.5, lim + 0.45], [-lim + 0.2, lim + 0.45]]
      .map(([x, y]) => this.projetar(x, y, -ESPESSURA));
    this._poligono(ctx, sombra, hex(escala(FUNDO_BASE, 0.55)));

    const topo = (sx, sy) => this.projetar(sx * lim, sy * lim, 0);
    const base = (sx, sy) => this.projetar(sx * lim, sy * lim, -ESPESSURA);
    const corFrente = iluminar(MADEIRA_MOLDURA, [0, 1, 0.1]);
    this._poligono(ctx, [topo(-1, 1), topo(1, 1), base(1, 1), base(-1, 1)], hex(corFrente), hex(escala(corFrente, 0.8)));

    const corTampo = iluminar(MADEIRA_MOLDURA, [0, 0, 1]);
    this._poligono(ctx, [topo(-1, -1), topo(1, -1), topo(1, 1), topo(-1, 1)], hex(corTampo));
    for (let i = 1; i < 16; i++) {
      const y = -lim + 2 * lim * i / 16, onda = 0.04 * Math.sin(i * 1.7);
      const p1 = this.projetar(-lim, y + onda), p2 = this.projetar(lim, y - onda);
      ctx.strokeStyle = hex(escala(corTampo, i % 2 ? 0.9 : 1.08));
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(...p1); ctx.lineTo(...p2); ctx.stroke();
    }

    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      const jogavel = (r + c) % 2 === 1;
      const variacao = 1 + 0.05 * Math.sin(r * 12.9898 + c * 78.233);
      const cor = escala(iluminar(jogavel ? CASA_ESCURA : CASA_CLARA, [0, 0, 1]), variacao);
      const pts = this._cantosCasa(r, c);
      this.poligonosCasas.set(chave(r, c), pts);
      this._poligono(ctx, pts, hex(cor));
    }
    this._poligono(ctx, [[-4, -4], [4, -4], [4, 4], [-4, 4]].map(([x, y]) => this.projetar(x, y)),
                   null, hex(escala(MADEIRA_MOLDURA, 0.55)), 2);

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "#f3e3c3";
    for (let i = 0; i < 8; i++) {
      let [, y] = this.centroMundo(i, 0);
      let [px, py] = this.projetar(-4 - MOLDURA / 2, y);
      ctx.font = `bold ${this._tamanhoFonte(y)}px "Segoe UI", system-ui, sans-serif`;
      ctx.fillText(String(i), px, py);
      const [x] = this.centroMundo(0, i);
      [px, py] = this.projetar(x, 4 + MOLDURA / 2);
      ctx.font = `bold ${this._tamanhoFonte(4)}px "Segoe UI", system-ui, sans-serif`;
      ctx.fillText(String(i), px, py);
    }
    const [px, py] = this.projetar(-4 - MOLDURA / 2, 4 + MOLDURA / 2);
    ctx.fillStyle = "#d9c4a0";
    ctx.font = `8px "Segoe UI", system-ui, sans-serif`;
    ctx.fillText("l\\c", px, py);
  }
  _tamanhoFonte(y) {
    return Math.max(8, Math.round(11 * DISTANCIA / this._bruto(0, y, 0)[2] * 0.9));
  }

  // --- cena variável -------------------------------------------------------
  // estado: {tabuleiro (8x8 de 0 ou [cor, dama]), legais: Map("r,c" -> Map("r,c" -> nCapturas)),
  //          selecionada: [r,c]|null, obrigatoria, ultimoLance: [[r,c],[r,c]]|null}
  desenhar(estado) {
    this.animacao = null;
    this._dinamico(estado, estado.tabuleiro, []);
  }

  _dinamico(estado, tabuleiro, extras) {
    const ctx = this.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(this.fundo, 0, 0);
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const sel = estado.selecionada;
    const legais = estado.legais || new Map();

    for (const casa of estado.ultimoLance || []) {
      this._poligono(ctx, this._cantosCasa(casa[0], casa[1], 0, 0.05), null, COR_ULTIMO_LANCE, 3);
    }
    if (estado.obrigatoria && !sel) {
      for (const k of legais.keys()) { const [r, c] = k.split(",").map(Number); this._anel(r, c, COR_OBRIGATORIA, 0.47, 4); }
    }
    if (sel) {
      this._anel(sel[0], sel[1], COR_SELECAO, 0.47, 4);
      for (const [k, n] of (legais.get(chave(sel[0], sel[1])) || new Map())) {
        const [r, c] = k.split(",").map(Number);
        const [x, y] = this.centroMundo(r, c);
        this._poligono(ctx, this._circulo(x, y, 0.005, n ? 0.2 : 0.15, 28), n ? COR_DESTINO_CAPTURA : COR_DESTINO, "#ffffff", 2);
      }
    }

    const pecas = [];
    if (tabuleiro) {
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        const p = tabuleiro[r][c];
        if (!p) continue;
        const [x, y] = this.centroMundo(r, c);
        const z = sel && sel[0] === r && sel[1] === c ? ELEVACAO_SELECIONADA : 0;
        pecas.push([y, x, z, p[0], p[1], 1]);
      }
    }
    pecas.push(...extras);
    pecas.sort((a, b) => a[0] - b[0]);
    for (const [y, x, z, cor, dama, esc] of pecas) this._peca(x, y, z, cor, dama, esc);
  }

  _anel(r, c, cor, raio, largura) {
    const [x, y] = this.centroMundo(r, c);
    this._poligono(this.ctx, this._circulo(x, y, 0.005, raio, 36), null, cor, largura);
  }

  _peca(x, y, z, cor, dama, esc = 1) {
    const ctx = this.ctx, raio = RAIO_PECA * esc;
    if (raio <= 0.01) return;
    const baseRgb = cor === BRANCO ? PECA_BRANCA : PECA_PRETA;
    const n = LADOS_CILINDRO;
    const angulos = Array.from({ length: n }, (_, i) => 2 * Math.PI * i / n);

    const desl = 0.10 + 0.35 * z;
    const sombra = angulos.map((a) => this.projetar(x + desl * 0.9 + raio * 1.02 * Math.cos(a),
                                                    y - desl * 0.6 + raio * 1.02 * Math.sin(a), 0.002));
    this._poligono(ctx, sombra, hex(escala(CASA_ESCURA, 0.45)));

    const andares = dama ? 2 : 1;
    for (let andar = 0; andar < andares; andar++) {
      const z0 = z + andar * ALTURA_PECA * esc, z1 = z0 + ALTURA_PECA * esc;
      const baixo = angulos.map((a) => this.projetar(x + raio * Math.cos(a), y + raio * Math.sin(a), z0));
      const cima = angulos.map((a) => this.projetar(x + raio * Math.cos(a), y + raio * Math.sin(a), z1));
      for (let i = 0; i < n; i++) {
        const aMeio = angulos[i] + Math.PI / n;
        if (Math.sin(aMeio) <= -0.05) continue;
        const j = (i + 1) % n;
        const corFatia = hex(iluminar(baseRgb, [Math.cos(aMeio), Math.sin(aMeio), 0.15]));
        this._poligono(ctx, [baixo[i], baixo[j], cima[j], cima[i]], corFatia, corFatia, 1);
      }
      ctx.strokeStyle = hex(escala(baseRgb, 0.45));
      ctx.lineWidth = 1;
      ctx.beginPath();
      baixo.slice(0, n / 2 + 1).forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
      ctx.stroke();
      const corTopo = iluminar(baseRgb, [0, 0, 1]);
      this._poligono(ctx, cima, hex(corTopo), hex(escala(corTopo, 0.75)), 1);
      if (andar === andares - 1) this._topo(x, y, z1, raio, baseRgb, corTopo, dama);
    }
  }

  _topo(x, y, z, raio, baseRgb, corTopo, dama) {
    const ctx = this.ctx;
    this._poligono(ctx, this._circulo(x, y, z, raio * 0.72, 24), null, hex(escala(corTopo, 0.82)), 1);
    this._poligono(ctx, this._circulo(x, y, z, raio * 0.45, 24), null, hex(escala(corTopo, 0.88)), 1);
    const bx = x - raio * 0.35, by = y - raio * 0.30;
    const brilho = Array.from({ length: 16 }, (_, i) => {
      const a = 2 * Math.PI * i / 16;
      return this.projetar(bx + raio * 0.22 * Math.cos(a), by + raio * 0.12 * Math.sin(a), z + 0.001);
    });
    this._poligono(ctx, brilho, hex(mistura(corTopo, [255, 255, 255], baseRgb === PECA_BRANCA ? 0.55 : 0.25)));
    if (dama) {
      this._poligono(ctx, this._circulo(x, y, z, raio * 0.62, 24), null, hex(OURO), 3);
      const pontas = Array.from({ length: 10 }, (_, i) => {
        const a = -Math.PI / 2 + Math.PI * i / 5, rr = raio * (i % 2 === 0 ? 0.36 : 0.17);
        return this.projetar(x + rr * Math.cos(a), y + rr * Math.sin(a), z + 0.002);
      });
      this._poligono(ctx, pontas, hex(OURO), hex(escala(OURO, 0.7)), 1);
    }
  }

  // --- clique ---------------------------------------------------------------
  casaNoPonto(px, py, tabuleiro) {
    if (tabuleiro) {
      const cand = [];
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        const p = tabuleiro[r][c];
        if (!p) continue;
        const [x, y] = this.centroMundo(r, c);
        cand.push([y, r, c, x, ALTURA_PECA * (p[1] ? 2 : 1)]);
      }
      cand.sort((a, b) => b[0] - a[0]);
      for (const [y, r, c, x, altura] of cand) {
        const [cx, cy] = this.projetar(x, y, altura);
        const [, by] = this.projetar(x, y, 0);
        const rx = Math.abs(this.projetar(x + RAIO_PECA, y, altura)[0] - cx);
        const ry = Math.abs(this.projetar(x, y + RAIO_PECA, altura)[1] - cy) + 1;
        if (Math.abs(px - cx) <= rx && cy - ry <= py && py <= by + ry) {
          const dy = cy <= py && py <= by ? 0 : Math.min(Math.abs(py - cy), Math.abs(py - by));
          if ((px - cx) ** 2 / rx ** 2 + dy ** 2 / ry ** 2 <= 1) return [r, c];
        }
      }
    }
    for (const [k, pts] of this.poligonosCasas) {
      if (pontoNoPoligono(px, py, pts)) return k.split(",").map(Number);
    }
    return null;
  }

  // --- animação de um lance -------------------------------------------------
  animar(estadoFinal, antes, origem, destino, aoTerminar) {
    const depois = estadoFinal.tabuleiro;
    const peca = antes ? antes[origem[0]][origem[1]] : null;
    if (!peca || !depois) { this.desenhar(estadoFinal); if (aoTerminar) aoTerminar(); return; }
    const cor = peca[0];
    const capturadas = [];
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      if (antes[r][c] && antes[r][c][0] !== cor && !depois[r][c]) capturadas.push([r, c]);
    }
    const caminho = caminhoDeCaptura(origem, destino, capturadas);
    const fim = depois[destino[0]][destino[1]];
    const damaNoFim = !!(fim && fim[1]);
    const base = antes.map((l) => l.slice());
    base[origem[0]][origem[1]] = 0;
    for (const [r, c] of capturadas) base[r][c] = 0;

    const saltos = [];
    let relogio = 0;
    for (let i = 0; i + 1 < caminho.length; i++) {
      const [r0, c0] = caminho[i], [r1, c1] = caminho[i + 1];
      const dur = SEGUNDOS_POR_SALTO + SEGUNDOS_POR_CASA_EXTRA * (Math.max(Math.abs(r1 - r0), 1) - 1);
      saltos.push([relogio, relogio + dur, this.centroMundo(r0, c0), this.centroMundo(r1, c1)]);
      relogio += dur;
    }
    const total = relogio, alturaSalto = capturadas.length ? 0.55 : 0.3;
    const posicao = (t) => {
      for (const [ini, fimS, [x0, y0], [x1, y1]] of saltos) {
        if (t <= fimS) {
          const u = (t - ini) / (fimS - ini), s = u * u * (3 - 2 * u);
          return [x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, alturaSalto * Math.sin(Math.PI * u)];
        }
      }
      const ult = saltos[saltos.length - 1][3];
      return [ult[0], ult[1], 0];
    };
    const estadoMov = { ...estadoFinal, tabuleiro: base, selecionada: null, legais: new Map(), obrigatoria: false };
    const marca = {};
    this.animacao = marca;
    const comeco = performance.now();
    const passo = () => {
      if (this.animacao !== marca) return;
      const t = (performance.now() - comeco) / 1000;
      if (t >= total) { this.desenhar(estadoFinal); if (aoTerminar) aoTerminar(); return; }
      const [x, y, z] = posicao(t), prog = t / total;
      const extras = [[y, x, z, cor, peca[1] || (damaNoFim && prog > 0.98), 1]];
      for (const [r, c] of capturadas) {
        const [cx, cy] = this.centroMundo(r, c), cap = antes[r][c];
        extras.push([cy, cx, -0.15 * prog, cap[0], cap[1], Math.max(0, 1 - prog ** 1.5)]);
      }
      this._dinamico(estadoMov, base, extras);
      requestAnimationFrame(passo);
    };
    passo();
  }

  get animando() { return this.animacao !== null; }
}

function caminhoDeCaptura(origem, destino, capturadas) {
  if (!capturadas.length) return [origem, destino];
  const caminho = [origem];
  let atual = origem;
  const restantes = capturadas.slice();
  while (restantes.length) {
    const naDiag = restantes.filter((p) => Math.abs(p[0] - atual[0]) === Math.abs(p[1] - atual[1]) && !(p[0] === atual[0] && p[1] === atual[1]));
    if (!naDiag.length) return [origem, destino];
    const alvo = naDiag.reduce((m, p) => (Math.abs(p[0] - atual[0]) < Math.abs(m[0] - atual[0]) ? p : m));
    const dr = Math.sign(alvo[0] - atual[0]), dc = Math.sign(alvo[1] - atual[1]);
    let pouso = [alvo[0] + dr, alvo[1] + dc];
    restantes.splice(restantes.indexOf(alvo), 1);
    if (!restantes.length) pouso = destino;
    caminho.push(pouso);
    atual = pouso;
  }
  const ult = caminho[caminho.length - 1];
  if (ult[0] !== destino[0] || ult[1] !== destino[1]) caminho.push(destino);
  return caminho;
}

function pontoNoPoligono(x, y, pts) {
  let dentro = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) dentro = !dentro;
  }
  return dentro;
}
