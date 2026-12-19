// Un lecteur en arrière-plan. Reçoit une page en niveaux de gris, renvoie le texte ligne par ligne.
'use strict';
importScripts('lecteur.js', 'vendor/ort.wasm.min.js');

let net = null, codec = null, lex = null;

// Dictionnaire : empreintes triées de mots vus dans de grands ouvrages classiques. Sert à signaler, jamais à corriger.
function known(w) {
  let h = 2166136261;
  for (let i = 0; i < w.length; i++) { h ^= w.charCodeAt(i) & 255; h = Math.imul(h, 16777619); h ^= w.charCodeAt(i) >> 8; h = Math.imul(h, 16777619); }
  h >>>= 0;
  let a = 0, b = lex.length - 1;
  while (a <= b) { const m = (a + b) >> 1, v = lex[m]; if (v === h) return true; if (v < h) a = m + 1; else b = m - 1; }
  return false;
}

async function start({model, codes, words}) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('vendor/', self.location.href).href;
  net = await ort.InferenceSession.create(model, {executionProviders: ['wasm']});
  codec = codes;
  lex = new Uint32Array(words);
}

const SURE = .75, HALF = .96;                 // sous SURE : mot douteux ; entre les deux : douteux si inconnu du dictionnaire
const COMMON = /[\ufdfa\ufd40\ufd41\ufd47\ufdff]/;  // formules courantes ; les autres se ressemblent trop, on les signale toujours

async function read(id, part, g, W, H) {
  const L = Lecteur, flat = L.flatten(g, W, H), S = L.segment(flat, W, H), P = S.P, out = [];
  for (let n = 0; n < S.lines.length; n++) {
    const l = S.lines[n], im = L.lineImage(S, W, H, l), inp = L.netInput(im);
    const r = await net.run({x: new ort.Tensor('float32', inp.x, [1, 1, 120, inp.W])}), [, T, C] = r.y.dims;
    const chars = L.decode(r.y.data, T, C, codec, r.h ? r.h.data : null);
    const px = t => im.X0 + (t * 8 + 4 - 16) * inp.scale;
    const words = [];
    let w = null, lastLeft = null, unread = 0;
    for (const c of chars) {
      if (c.c === ' ') { w = null; continue; }
      const x = px(c.t);
      if (!w) {
        const gap = words.length ? words[words.length - 1].x0 - x : 0;
        words.push(w = {s: [], p: 1, x0: x, x1: x, wide: gap > 2.2 * P});
      }
      w.s.push(c);
      if (/[\p{L}\p{N}\ue000-\ue00f]/u.test(c.c)) w.p = Math.min(w.solid ? w.p : 1, c.p), w.solid = true;
      else if (!w.solid) w.p = Math.min(w.p, c.p);
      w.x0 = Math.min(w.x0, px(c.t1)); w.x1 = Math.max(w.x1, px(c.t0)); w.x0 = Math.min(w.x0, x); w.x1 = Math.max(w.x1, x);
    }
    for (const [a, b] of L.unread(S, W, l, chars.filter(c => c.c !== ' ').flatMap(c => [px(c.t0), px(c.t1)]).sort((a, b) => a - b))) {   // zone d'encre non lue
      const at = words.findIndex(q => q.x1 < a + .3 * P), z = {s: [{c: '[؟]'}], p: 0, x0: a, x1: b};
      if (at < 0) words.push(z); else words.splice(at, 0, z);
    }
    let text = '', last = '';
    for (const q of words) {
      const letters = q.s.filter(c => L.isLetter(c.c)).map(c => c.c).join('');
      const all = q.s.map(c => c.c).join(''), formula = /[\ufd40-\ufd4f\ufdfa-\ufdff\ue000-\ue00f]/.test(all);
      const odd = formula ? !COMMON.test(all) || q.p < .6 : q.p < SURE || (q.p < HALF && letters.length > 1 && !known(letters));
      const raw = q.s.map(c => L.FORMULA[c.c] ? ' ' + L.FORMULA[c.c] + ' ' : c.c + (c.v || '')).join('').replace(/ {2,}/g, ' ').trim();
      let t = L.tidy(raw);
      // la ponctuation se colle au mot voisin, comme d'usage
      const sep = !text || /^[،؛:.؟!)\]»\ufd3e]/.test(raw) || /[(\[«\ufd3f]$/.test(last) ? '' : q.wide ? '    ' : ' ';
      last = raw;
      if (odd) {
        const y = x => (l.box[1] + l.box[3]) / 2 + S.sl * (x - W / 2);
        const m = .35 * P, b = [q.x0 - m, y(q.x0) - (l.box[3] - l.box[1]) / 2, q.x1 + m, y(q.x1) + (l.box[3] - l.box[1]) / 2];
        t = '\u0001' + [b[0] / W, b[1] / H, b[2] / W, b[3] / H].map(v => Math.max(0, Math.min(1, v)).toFixed(4)).join(',') + '\u0003' + t + '\u0002';
      }
      text += sep + t;
    }
    const bare = text.replace(/\u0001[^\u0003]*\u0003|\u0002|[\s\u064b-\u0652]/g, '');
    if (bare.length > 7 && new Set(bare).size < 4) text = '* * *';             // filet décoratif
    if (text) out.push({t: text, x0: l.box[0], x1: l.box[2], y0: l.box[1], y1: l.box[3], y: l.y});
    postMessage({type: 'line', id, part, n: n + 1, of: S.lines.length});
  }
  return layout(out, S, W, H);
}

// Paragraphes : retrait, ligne courte avant, ou blanc plus grand. Un filet devient un trait avant les notes.
function layout(ls, S, W, H) {
  if (!ls.length) return '';
  const q = (a, p) => a.slice().sort((x, y) => x - y)[Math.floor(p * (a.length - 1))], P = S.P;
  const R = q(ls.map(l => l.x1), .7), left = q(ls.map(l => l.x0), .3);
  const gap = i => i > 0 && i < ls.length ? ls[i].y - ls[i - 1].y : Infinity;
  let t = ls[0].t;
  for (let i = 1; i < ls.length; i++) {
    const a = ls[i - 1], b = ls[i];
    const rule = S.rules.find(r => r[1] > a.y && r[1] < b.y0 + .3 * P && r[1] > .3 * H && r[2] < .75 * (R - left));
    if (rule) { t += '\n\n__________\n\n' + b.t; continue; }
    const para = b.x1 < R - .5 * P || a.x0 > left + 1.6 * P || a.x1 < R - 2.5 * P || gap(i) > 1.35 * Math.min(gap(i - 1), gap(i + 1));
    t += (para ? '\n\n' : '\n') + b.t;
  }
  return t;
}

onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === 'start') { await start(m); postMessage({type: 'ready'}); return; }
    const parts = [];
    for (let i = 0; i < m.parts.length; i++) { const p = m.parts[i]; const t = await read(m.id, i, new Uint8Array(p.g), p.W, p.H); if (t) parts.push([i, t]); }
    postMessage({type: 'done', id: m.id, parts});
  } catch (err) { postMessage({type: m.type === 'start' ? 'broken' : 'failed', id: m.id, why: String(err && err.message || err)}); }
};
