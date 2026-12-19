// Un lecteur en arrière-plan. Reçoit une page en niveaux de gris, renvoie le texte ligne par ligne.
'use strict';
importScripts('lecteur.js' + self.location.search, 'vendor/ort.wasm.min.js');

let net = null, nums = null, codec = null, lex = null;

// Dictionnaire : empreintes triées de mots vus dans de grands ouvrages classiques. Sert à signaler, jamais à corriger.
function known(w) {
  let h = 2166136261;
  for (let i = 0; i < w.length; i++) { h ^= w.charCodeAt(i) & 255; h = Math.imul(h, 16777619); h ^= w.charCodeAt(i) >> 8; h = Math.imul(h, 16777619); }
  h >>>= 0;
  let a = 0, b = lex.length - 1;
  while (a <= b) { const m = (a + b) >> 1, v = lex[m]; if (v === h) return true; if (v < h) a = m + 1; else b = m - 1; }
  return false;
}

async function start({model, digits, codes, words}) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('vendor/', self.location.href).href;
  net = await ort.InferenceSession.create(model, {executionProviders: ['wasm']});
  nums = digits ? await ort.InferenceSession.create(digits, {executionProviders: ['wasm']}) : null;
  codec = codes;
  lex = new Uint32Array(words);
}

const SURE = .75, HALF = .96;                 // sous SURE : mot douteux ; entre les deux : douteux si inconnu du dictionnaire
const COMMON = /[\ufdfa\ufd40\ufd41\ufd47\ufdff]/;  // formules courantes ; les autres se ressemblent trop, on les signale toujours

/* ---------- Numéros : relus en gros plan par un second réseau ---------- */
const DIGIT = /[0-9٠-٩]/, SIGN = /[\ufd40-\ufd4f\ufdfa-\ufdff\ue000-\ue00f]/;
const LIKE = /[هاأ|]/;                        // signes que le grand réseau confond avec ٥ ou ١
const NUMBER = /[(\[]?[0-9٠-٩هاأ|\/\-.:،\ufd40-\ufd4f\ufdfa-\ufdff\ue000-\ue00f]+[)\]]?/g;
const value = s => s.replace(/[٠-٩]/g, c => c.charCodeAt(0) - 0x660).replace(/[^0-9]/g, '');
const within = (a, b) => { let i = 0; for (const c of b) if (c === a[i]) i++; return i === a.length; };   // a = b avec des chiffres en moins

async function numbers(S, W, H, l, chars, want) {
  const L = Lecteur, s = chars.map(c => c.c).join(''), jobs = [], letter = i => i >= 0 && i < s.length && L.isLetter(s[i]);
  const solid = chars.filter(c => L.isLetter(c.c) && !LIKE.test(c.c)).length;
  if ((!solid || (solid < 3 && !DIGIT.test(s))) && l.box[2] - l.box[0] < 4 * S.P) jobs.push({a: 0, b: chars.length, alone: true, least: solid ? .9 : .5});
  else for (const m of s.matchAll(NUMBER)) {
    let a = m.index, b = a + m[0].length;
    const extra = i => LIKE.test(s[i]) || (SIGN.test(s[i]) && chars[i].p < .9), off = i => /[.:،\-|]/.test(s[i]) || (SIGN.test(s[i]) && chars[i].p >= .9);
    while (a < b && (off(a) || (extra(a) && letter(a - 1)))) a++;           // ponctuation, ou fin du mot d'avant
    while (b > a && (off(b - 1) || (extra(b - 1) && letter(b)))) b--;
    const t = s.slice(a, b);
    if (DIGIT.test(t) || /^[(\[][ها|]?[)\]]$/.test(t)) jobs.push({a, b, least: .5});
    else if (t === 'ه' && !/[0-9٠-٩] ?$/.test(s.slice(0, a))) jobs.push({a, b, five: true});   // « الآية ه » : sans doute un ٥ ; « ٥٠٥ هـ » : l'année
  }
  for (const j of jobs.reverse()) {                                         // de la fin vers le début : les indices restent justes
    const old = chars.slice(j.a, j.b), M = old.map(c => c.c).join('');
    let lo = -1e9, hi = 1e9;
    if (!j.alone) {                                                         // à mi-chemin des signes voisins
      const x0 = Math.min(...old.map(c => c.a)), x1 = Math.max(...old.map(c => c.b));
      for (let i = j.a - 1; i >= 0; i--) if (chars[i].c !== ' ') { hi = (chars[i].a + x1) / 2; break; }
      for (let i = j.b; i < chars.length; i++) if (chars[i].c !== ' ') { lo = (chars[i].b + x0) / 2; break; }
      lo = Math.max(lo, x0 - .45 * S.P); hi = Math.min(hi, x1 + .45 * S.P);
    }
    const z = L.numInput(S, W, H, l, lo, hi);
    if (!z || z.W > 900) continue;
    const r = await nums.run({x: new ort.Tensor('float32', z.x, [1, 1, 40, z.W])}), N = L.decodeNumber(r.y.data, r.y.dims[1], r.y.dims[2], want);
    const pm = Math.min(1, ...old.filter(c => c.c !== ' ').map(c => c.p)), vm = value(M), vn = value(N.s);
    if (!vn) { if (vm && pm < .9) for (const c of old) c.odd = true; continue; }
    if (j.five && !(vn === '5' && N.p > .93)) continue;
    if (vm === vn) {
      const mixed = /[0-9]/.test(M) && /[٠-٩]/.test(M);
      for (const c of old) if (DIGIT.test(c.c)) {
        c.p = Math.max(c.p, N.p);
        if (mixed || want === (N.ar ? 1 : -1)) c.c = String.fromCharCode((N.ar ? 0x660 : 48) + +value(c.c));   // une seule écriture des chiffres
      }
      if (/^\(\d+\)$/.test(N.s.replace(/[٠-٩]/g, '0')) && /^(\(\d+|\d+\))$/.test(M.replace(/[٠-٩]/g, '0'))) {                // parenthèse oubliée
        const q = M[0] === '(' ? ')' : '(', e = q === ')' ? old[old.length - 1] : old[0];
        chars.splice(q === ')' ? j.b : j.a, 0, {c: q, p: N.p, x: e.x, a: e.a, b: e.b});
      }
      continue;
    }
    // les deux réseaux ne sont pas d'accord : le plus sûr l'emporte, le mot est signalé
    for (const c of old) c.odd = true;
    const take = !vm ? N.p > (j.least || .5) : within(vm, vn) ? N.p > .55 : within(vn, vm) ? pm < .5 && N.p > .8 : N.p > pm;
    if (!take) continue;
    const x0 = z.box[0], x1 = z.box[2], open = /[(\[]/.exec(M), shut = /[)\]]/.exec(M);
    let t = N.s;
    if (!j.alone && vm.length === vn.length && !/[^0-9٠-٩()\[\]\/\-.:،]/.test(M)) { let i = 0; const d = t.replace(/[^0-9٠-٩]/g, ''); t = M.replace(/[0-9٠-٩]/g, () => d[i++]); }
    else if (!j.alone) { if (open && !/[(\[]/.test(t)) t = open[0] + t; if (shut && !/[)\]]/.test(t)) t += shut[0]; }
    chars.splice(j.a, j.b - j.a, ...t.split('').map((c, i) => { const x = x1 - (i + .5) * (x1 - x0) / t.length; return {c, p: N.p, x, a: x, b: x, odd: true}; }));
  }
}

async function read(id, part, g, W, H) {
  const L = Lecteur, flat = L.flatten(g, W, H), S = L.segment(flat, W, H), P = S.P, out = [], seen = [];
  let want = 0;
  for (let n = 0; n < S.lines.length; n++) {
    const l = S.lines[n];
    const im = L.lineImage(S, W, H, l), inp = L.netInput(im);
    const r = await net.run({x: new ort.Tensor('float32', inp.x, [1, 1, 120, inp.W])}), [, T, C] = r.y.dims;
    const chars = L.decode(r.y.data, T, C, codec, r.h ? r.h.data : null), px = t => im.X0 + (t * 8 + 4 - 16) * inp.scale;
    for (const c of chars) { c.x = px(c.t); c.a = px(c.t0); c.b = px(c.t1); if (c.p > .85) want += c.c >= '٠' && c.c <= '٩' ? 1 : c.c >= '2' && c.c <= '9' ? -1 : 0; }
    seen.push([l, chars]);
    postMessage({type: 'line', id, part, n: n + 1, of: S.lines.length});
  }
  for (const [l, chars] of seen) {
    if (nums) await numbers(S, W, H, l, chars, Math.sign(want));
    if (l.lone && chars.length < 3 && chars.every(c => c.p < .5)) continue;           // tache
    const words = [];
    let w = null;
    for (const c of chars) {
      if (c.c === ' ') { w = null; continue; }
      if (!w) {
        const gap = words.length ? words[words.length - 1].x0 - c.x : 0;
        words.push(w = {s: [], p: 1, x0: c.x, x1: c.x, wide: gap > 2.2 * P});
      }
      w.s.push(c);
      if (c.odd) w.odd = true;
      if (/[\p{L}\p{N}\ue000-\ue00f]/u.test(c.c)) w.p = Math.min(w.solid ? w.p : 1, c.p), w.solid = true;
      else if (!w.solid) w.p = Math.min(w.p, c.p);
      w.x0 = Math.min(w.x0, c.a, c.x, c.b); w.x1 = Math.max(w.x1, c.a, c.x, c.b);
    }
    for (const [a, b] of L.unread(S, W, l, chars.filter(c => c.c !== ' ').flatMap(c => [c.a, c.b]).sort((a, b) => a - b))) {   // zone d'encre non lue
      const at = words.findIndex(q => q.x1 < a + .3 * P), z = {s: [{c: '[؟]'}], p: 0, x0: a, x1: b};
      if (at < 0) words.push(z); else words.splice(at, 0, z);
    }
    const cut = l.box[1] <= 2 || l.box[3] >= H - 2;                            // ligne coupée par le bord de l'image
    let text = '', last = '';
    for (const q of words) {
      const letters = q.s.filter(c => L.isLetter(c.c)).map(c => c.c).join('');
      const all = q.s.map(c => c.c).join(''), formula = /[\ufd40-\ufd4f\ufdfa-\ufdff\ue000-\ue00f]/.test(all);
      const odd = q.odd || (cut && l.lone) || (formula ? !COMMON.test(all) || q.p < .6 : q.p < SURE || (q.p < HALF && letters.length > 1 && !known(letters)));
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
    const sure = chars.filter(c => L.isLetter(c.c));
    if (text && cut && sure.reduce((a, c) => a + c.p, 0) < .75 * sure.length) text = '\u0001' + [l.box[0] / W, l.box[1] / H, l.box[2] / W, l.box[3] / H].map(v => v.toFixed(4)).join(',') + '\u0003[؟]\u0002';
    if (text) out.push({t: text, x0: l.box[0], x1: l.box[2], y0: l.box[1], y1: l.box[3], y: l.y});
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
