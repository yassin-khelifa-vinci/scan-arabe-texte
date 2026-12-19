// Lecture d'une page arabe imprimée, entièrement dans le navigateur.
// Étapes : aplatir le fond -> trouver les lignes -> préparer chaque ligne -> réseau de neurones -> texte.
// Fonctions pures, utilisées par lecteur-worker.js (et testables dans Node).
'use strict';
(function (root) {

/* ---------- Outils image (Uint8Array / Float32Array en niveaux de gris) ---------- */

// Aplatit le fond : papier jauni, ombre de la reliure, éclairage inégal
function flatten(g, W, H) {
  const B = 24, w = Math.ceil(W / B), h = Math.ceil(H / B);
  let bg = new Float32Array(w * h);
  const hist = new Uint16Array(256);
  for (let by = 0; by < h; by++) for (let bx = 0; bx < w; bx++) {          // papier = 85e centile du bloc
    hist.fill(0);
    let k = 0;
    const y1 = Math.min(H, by * B + B), x1 = Math.min(W, bx * B + B);
    for (let y = by * B; y < y1; y += 2) for (let x = bx * B; x < x1; x += 2) { hist[g[y * W + x]]++; k++; }
    let v = 255, left = k * .15;
    while (v > 0 && (left -= hist[v]) > 0) v--;
    bg[by * w + bx] = v;
  }
  for (const max of [true, false]) {                                        // comble les gros titres, puis lisse
    const o = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let m = 0, s = 0;
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) {
        const v = bg[Math.max(0, Math.min(h - 1, y + a)) * w + Math.max(0, Math.min(w - 1, x + b))];
        if (v > m) m = v;
        s += v;
      }
      o[y * w + x] = max ? m : s / 9;
    }
    bg = o;
  }
  const out = new Uint8Array(W * H), dark = new Uint8Array(w * h).fill(255);
  for (let y = 0; y < H; y++) {
    const fy = Math.max(0, Math.min(h - 1.001, (y + .5) / B - .5)), y0 = fy | 0, ty = fy - y0, y1 = Math.min(h - 1, y0 + 1), r = ((y / B) | 0) * w;
    for (let x = 0; x < W; x++) {
      const fx = Math.max(0, Math.min(w - 1.001, (x + .5) / B - .5)), x0 = fx | 0, tx = fx - x0, x1 = Math.min(w - 1, x0 + 1);
      const p = (bg[y0 * w + x0] * (1 - tx) + bg[y0 * w + x1] * tx) * (1 - ty) + (bg[y1 * w + x0] * (1 - tx) + bg[y1 * w + x1] * tx) * ty;
      const v = g[y * W + x], o = p < 40 ? v : Math.min(255, v * 245 / p), q = r + ((x / B) | 0);
      out[y * W + x] = o;
      if (o < dark[q]) dark[q] = o;
    }
  }
  // Encre pâle : étire le contraste. Niveau d'encre = point le plus sombre des blocs qui contiennent du texte
  const t = Array.from(dark).filter(v => v < 215).sort((a, b) => a - b);
  const ink = t.length > 20 ? t[Math.floor(.18 * (t.length - 1))] : 0, k = Math.min(3, 205 / Math.max(1, 245 - ink));
  if (k > 1.12) for (let i = 0; i < out.length; i++) out[i] = Math.max(0, Math.min(255, 245 - (245 - out[i]) * k));
  return out;
}

function otsu(g) {
  const h = new Float64Array(256);
  for (let i = 0; i < g.length; i++) h[g[i]]++;
  let sum = 0, n = g.length, w0 = 0, s0 = 0, best = -1, t = 127;
  for (let i = 0; i < 256; i++) sum += i * h[i];
  for (let i = 0; i < 256; i++) {
    w0 += h[i]; s0 += i * h[i];
    const w1 = n - w0;
    if (!w0 || !w1) continue;
    const d = s0 / w0 - (sum - s0) / w1, v = w0 * w1 * d * d;
    if (v > best) { best = v; t = i; }
  }
  return t;
}

// Composantes connexes (8 voisins). Renvoie les étiquettes et [x, y, largeur, hauteur, surface] pour chacune.
function components(b, W, H) {
  const lab = new Int32Array(W * H), par = [0];
  const find = a => { while (par[a] !== a) { par[a] = par[par[a]]; a = par[a]; } return a; };
  for (let y = 0; y < H; y++) for (let x = 0, i = y * W; x < W; x++, i++) {
    if (!b[i]) continue;
    let m = 0;
    const see = j => {
      const l = lab[j];
      if (!l) return;
      const r = find(l);
      if (!m) m = r; else if (r !== m) { if (r < m) { par[m] = r; m = r; } else par[r] = m; }
    };
    if (x) see(i - 1);
    if (y) { if (x) see(i - W - 1); see(i - W); if (x < W - 1) see(i - W + 1); }
    if (!m) { m = par.length; par.push(m); }
    lab[i] = m;
  }
  const id = new Int32Array(par.length);
  let n = 1;
  for (let i = 1; i < par.length; i++) { const r = find(i); if (r === i) id[i] = n++; }
  for (let i = 1; i < par.length; i++) id[i] = id[find(i)];
  const x0 = new Int32Array(n).fill(1e9), y0 = new Int32Array(n).fill(1e9), x1 = new Int32Array(n).fill(-1), y1 = new Int32Array(n).fill(-1), area = new Int32Array(n);
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    if (!lab[i]) continue;
    const l = lab[i] = id[lab[i]];
    area[l]++;
    if (x < x0[l]) x0[l] = x;
    if (x > x1[l]) x1[l] = x;
    if (y < y0[l]) y0[l] = y;
    if (y > y1[l]) y1[l] = y;
  }
  return {n, lab, x: x0, y: y0, w: x1.map((v, i) => v - x0[i] + 1), h: y1.map((v, i) => v - y0[i] + 1), a: area};
}

// Binarise et retire bords noirs, cadres et filets
function clean(g, W, H) {
  const t = otsu(g), b = new Uint8Array(W * H);
  for (let i = 0; i < b.length; i++) b[i] = g[i] <= t ? 1 : 0;
  const c = components(b, W, H), ok = new Uint8Array(c.n), rules = [];
  for (let i = 1; i < c.n; i++) {
    const w = c.w[i], h = c.h[i], x = c.x[i], y = c.y[i];
    if (c.a[i] < 6) continue;
    if ((w > .3 * W && h > .12 * H) || h > .2 * H) continue;
    if ((x <= 1 || y <= 1 || x + w >= W - 1 || y + h >= H - 1) && (h > .05 * H || w > .05 * W)) continue;
    if (w > .06 * W && h < .012 * H && w > 12 * h) { rules.push([x, y, w, h]); continue; }
    if (h > .05 * H && w < .012 * W) continue;
    ok[i] = 1;
  }
  const ink = new Uint8Array(W * H);
  for (let i = 0; i < ink.length; i++) ink[i] = ok[c.lab[i]];
  return {b, c, ok, ink, rules};
}

// Moyenne par blocs de s x s
function shrink(b, W, H, s) {
  const w = Math.floor(W / s), h = Math.floor(H / s), o = new Float32Array(w * h), k = 1 / (s * s);
  for (let y = 0; y < h * s; y++) { const r = ((y / s) | 0) * w; for (let x = 0; x < w * s; x++) if (b[y * W + x]) o[r + ((x / s) | 0)] += k; }
  return {d: o, w, h};
}

// Pente des lignes (page scannée de travers)
function skew(ink, W, H) {
  const {d, w, h} = shrink(ink, W, H, 4), xs = [], ys = [], v = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (d[y * w + x] > .1) { xs.push(x); ys.push(y); v.push(d[y * w + x]); }
  if (xs.length < 50) return 0;
  const p = new Float64Array(h * 3 + w);
  const score = t => {
    p.fill(0);
    const off = h + Math.ceil(Math.abs(t) * w);
    for (let i = 0; i < xs.length; i++) p[Math.round(ys[i] + xs[i] * t) + off] += v[i];
    let s = 0;
    for (let i = 0; i < p.length; i++) s += p[i] * p[i];
    return s;
  };
  let best = -1, bt = 0;
  const go = t => { const s = score(t); if (s > best) { best = s; bt = t; } };
  for (let k = -16; k <= 16; k++) go(k * .005);
  const c = bt;
  for (let k = -4; k <= 4; k++) go(c + k * .001);
  return -bt;
}

// Redresse par glissement vertical des colonnes
function shear(g, W, H, sl) {
  const o = new Uint8Array(W * H);
  for (let x = 0; x < W; x++) {
    const d = sl * x - sl * W / 2;
    for (let y = 0; y < H; y++) {
      const s = y + d, a = Math.floor(s), t = s - a;
      const p = a >= 0 && a < H ? g[a * W + x] : 245, q = a + 1 >= 0 && a + 1 < H ? g[(a + 1) * W + x] : 245;
      o[y * W + x] = p * (1 - t) + q * t + .5;
    }
  }
  return o;
}

function gauss(sig) {
  const r = Math.max(1, Math.round(sig * 4)), k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) s += k[i + r] = Math.exp(-i * i / (2 * sig * sig));
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return {k, r};
}

// Hauteur typique des lettres : médiane pondérée par l'encre
function letterHeight(c, ok) {
  const o = [];
  let n = 0;
  for (let i = 1; i < c.n; i++) if (ok[i] && c.a[i] >= 12) { o.push([c.h[i], c.a[i]]); n += c.a[i]; }
  if (!o.length) return 25;
  o.sort((a, b) => a[0] - b[0]);
  let s = 0;
  for (const [h, a] of o) { s += a; if (s >= n / 2) return Math.max(8, h); }
}

// Interligne, par autocorrélation du profil d'encre ; la hauteur des lettres évite de prendre le double interligne
function pitch(ink, W, H, lh) {
  const p = new Float64Array(H), q = new Float64Array(H), {k, r} = gauss(1.5);
  for (let y = 0; y < H; y++) { let s = 0; for (let x = 0; x < W; x++) s += ink[y * W + x]; p[y] = s; }
  let m = 0;
  for (let y = 0; y < H; y++) { let s = 0; for (let i = -r; i <= r; i++) { let j = y + i; if (j < 0) j = -j - 1; if (j >= H) j = 2 * H - j - 1; s += p[j] * k[i + r]; } q[y] = s; m += s / H; }
  for (let y = 0; y < H; y++) q[y] -= m;
  const n = Math.min(260, H >> 1), ac = new Float64Array(n);
  for (let d = 0; d < n; d++) { let s = 0; for (let y = 0; y < H - d; y++) s += q[y] * q[y + d]; ac[d] = s / (H - d); }
  const z = ac[0] + 1e-9, c = [];
  let top = 0;
  for (let d = 24; d < n - 1; d++) if (ac[d] >= ac[d - 1] && ac[d] >= ac[d + 1] && ac[d] / z > .05) { c.push([ac[d] / z, d]); top = Math.max(top, ac[d] / z); }
  let best = null;
  for (const e of c) if (e[1] >= 1.7 * lh && e[1] <= 3.6 * lh && e[0] >= .3 * top && (!best || e[0] >= best[0])) best = e;
  return best ? Math.min(best[1], 3.2 * lh) : 2.6 * lh;
}

// Crêtes d'encre = lignes de base de l'écriture
function ridges(ink, W, H, P) {
  const s = 2, {d, w, h} = shrink(ink, W, H, s), p = P / s, gx = gauss(.9 * p), gy = gauss(.17 * p), step = Math.max(2, Math.floor(p * .25));
  let act = [];
  const done = [], tmp = new Float32Array(h), col = new Float32Array(h);
  for (let cx = step >> 1; cx < w; cx += step) {
    for (let y = 0; y < h; y++) {
      let t = 0;
      const o = y * w;
      for (let i = -gx.r; i <= gx.r; i++) { let x = cx + i; if (x < 0) x = -x; if (x >= w) x = 2 * w - x - 2; if (x >= 0 && x < w) t += d[o + x] * gx.k[i + gx.r]; }
      tmp[y] = t;
    }
    for (let y = 0; y < h; y++) {
      let t = 0;
      for (let i = -gy.r; i <= gy.r; i++) { let j = y + i; if (j < 0) j = -j; if (j >= h) j = 2 * h - j - 2; t += tmp[j] * gy.k[i + gy.r]; }
      col[y] = t;
    }
    const pk = [];
    for (let y = 1; y < h - 1; y++) if (col[y] > col[y - 1] && col[y] >= col[y + 1] && col[y] > .035) pk.push(y);
    pk.sort((a, b) => col[b] - col[a]);
    const keep = [];
    for (const y of pk) if (keep.every(z => Math.abs(y - z) > .62 * p)) keep.push(y);
    const used = new Set();
    act.sort((a, b) => b.length - a.length);
    for (const r of act) {
      let by = -1, bd = .3 * p + 1e-9;
      const ly = r[r.length - 1][1];
      for (const y of keep) if (!used.has(y) && Math.abs(y - ly) <= bd) { const dd = Math.abs(y - ly); if (by < 0 || dd < bd) { by = y; bd = dd; } }
      if (by >= 0) { used.add(by); r.push([cx, by, col[by]]); }
    }
    const next = [];
    for (const r of act) (r[r.length - 1][0] < cx - 3 * step ? done : next).push(r);
    for (const y of keep) if (!used.has(y)) next.push([[cx, y, col[y]]]);
    act = next;
  }
  return done.concat(act).filter(r => r.length >= 2 || r[0][2] > .12).map(r => r.map(q => [q[0] * s, q[1] * s, q[2]]));
}

function interp(x, r) {
  if (x <= r[0][0]) return r[0][1];
  for (let i = 1; i < r.length; i++) if (x <= r[i][0]) { const t = (x - r[i - 1][0]) / (r[i][0] - r[i - 1][0]); return r[i - 1][1] + t * (r[i][1] - r[i - 1][1]); }
  return r[r.length - 1][1];
}

/* ---------- Découpage en lignes ---------- */
// g : page grise aplatie. Renvoie la page redressée, le propriétaire de chaque pixel d'encre et les lignes.
function segment(g, W, H) {
  let k = clean(g, W, H);
  const sl = skew(k.ink, W, H);
  if (Math.abs(sl) > .0025) { g = shear(g, W, H, sl); k = clean(g, W, H); }
  const lh = letterHeight(k.c, k.ok), P = pitch(k.ink, W, H, lh), c = k.c;
  const R = ridges(k.ink, W, H, P).map(r => {
    let m = 0, y = 0;
    for (const q of r) { m += q[2]; y += q[1] * q[2]; }
    return {x0: r[0][0], x1: r[r.length - 1][0], pts: r, m, y: y / m};
  });
  R.sort((a, b) => b.m - a.m);
  const rows = [];
  for (const r of R) {
    const q = rows.find(q => Math.abs(q.y - r.y) < .42 * P && !q.r.some(o => Math.min(r.x1, o.x1) - Math.max(r.x0, o.x0) > .5 * P));
    if (q) q.r.push(r); else rows.push({y: r.y, r: [r]});
  }
  const at = (q, x) => {
    let b = null, bd = 1e9;
    for (const r of q.r) { const d = Math.max(r.x0 - x, x - r.x1, 0); if (d < bd) { bd = d; b = r; } }
    return [interp(x, b.pts), bd];
  };
  const own = new Int32Array(c.n).fill(-1), split = [];
  const assign = i => {
    const y = c.y[i], h = c.h[i], cx = c.x[i] + c.w[i] / 2, my = y + h / 2;
    let bd = 1e9, bi = -1;
    for (let j = 0; j < rows.length; j++) {
      if (Math.abs(rows[j].y - my) > 4 * P) continue;
      const [yb, dx] = at(rows[j], cx);
      if (Math.abs(yb - my) > 2.2 * P || dx > 1.6 * P) continue;
      const yc = yb - .12 * P;
      let d = Math.max(y - yc, yc - (y + h), 0) + .15 * Math.abs(yc - my) + .25 * dx;
      if (y <= yb && yb <= y + h) d -= .2 * P;
      if (d < bd) { bd = d; bi = j; }
    }
    if (bi >= 0 && bd < .75 * P) own[i] = bi;
  };
  for (let i = 1; i < c.n; i++) if (k.ok[i]) { assign(i); if (c.h[i] > 1.5 * P) split.push(i); }
  // Encre restée sans ligne (numéro de page isolé, texte coupé par le bord de l'image) : elle a droit à la sienne
  const lone = [];
  for (let i = 1; i < c.n; i++) {
    if (!k.ok[i] || own[i] >= 0 || c.h[i] < .3 * lh || c.w[i] < 4 || c.a[i] < 25 || c.x[i] < .02 * W || c.x[i] + c.w[i] > .98 * W) continue;
    const y = c.y[i] + c.h[i] / 2, a = c.x[i], b = a + c.w[i];
    const q = lone.find(q => Math.abs(q.y - y) < .45 * P && a - q.x1 < 4 * P && q.x0 - b < 4 * P);
    if (q) { q.y = (q.y * q.a + y * c.a[i]) / (q.a + c.a[i]); q.a += c.a[i]; q.x0 = Math.min(q.x0, a); q.x1 = Math.max(q.x1, b); q.h = Math.max(q.h, c.h[i]); }
    else lone.push({y, a: c.a[i], x0: a, x1: b, h: c.h[i]});
  }
  for (let i = 0; i < lone.length; i++) for (let j = lone.length - 1; j > i; j--) {     // réunit les morceaux d'une même ligne
    const p = lone[i], q = lone[j];
    if (Math.abs(p.y - q.y) > .45 * P || p.x0 - q.x1 > 4 * P || q.x0 - p.x1 > 4 * P) continue;
    p.y = (p.y * p.a + q.y * q.a) / (p.a + q.a); p.a += q.a; p.x0 = Math.min(p.x0, q.x0); p.x1 = Math.max(p.x1, q.x1); p.h = Math.max(p.h, q.h);
    lone.splice(j, 1); j = lone.length;
  }
  const first = rows.length;
  for (const q of lone) if (q.a >= 45 && q.h >= .45 * lh) { const y = q.y + .12 * P; rows.push({y, r: [{x0: q.x0, x1: q.x1, pts: [[q.x0, y], [q.x1, y]], y, m: 0}]}); }
  if (rows.length > first) for (let i = 1; i < c.n; i++) if (k.ok[i] && own[i] < 0) assign(i);
  const px = new Int16Array(W * H).fill(-1);
  for (let i = 0; i < px.length; i++) if (k.b[i]) px[i] = own[c.lab[i]];
  for (const i of split) {                                                  // trait qui touche plusieurs lignes : coupe à mi-chemin
    const x = c.x[i], y = c.y[i], w = c.w[i], h = c.h[i], yy = [];
    rows.forEach((q, j) => { const [yb, dx] = at(q, x + w / 2); if (dx < P && y - .2 * P < yb && yb < y + h + .2 * P) yy.push([yb, j]); });
    if (!yy.length) continue;
    yy.sort((a, b) => a[0] - b[0]);
    let n = 0;
    for (let r = y; r < y + h; r++) {
      while (n < yy.length - 1 && r >= Math.floor((yy[n][0] + yy[n + 1][0]) / 2 + .08 * P - y) + y) n++;
      for (let q = x; q < x + w; q++) if (c.lab[r * W + q] === i) px[r * W + q] = yy[n][1];
    }
  }
  const box = rows.map(() => [1e9, 1e9, -1, -1, 0]);
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    const o = px[i];
    if (o < 0) continue;
    const b = box[o];
    if (x < b[0]) b[0] = x;
    if (y < b[1]) b[1] = y;
    if (x >= b[2]) b[2] = x + 1;
    if (y >= b[3]) b[3] = y + 1;
    b[4]++;
  }
  const lines = rows.map((q, i) => ({i, y: q.y, box: box[i], lone: i >= first})).filter(l => l.box[4] >= 12).sort((a, b) => a.y - b.y);
  return {g, px, lines, P, lh, c, sl, rules: k.rules};
}

/* ---------- Image d'une ligne, comme à l'entraînement : ses propres traits, noir autour ---------- */
function slide(a, r, max) {                                                 // min ou max glissant
  const n = a.length, o = new Float64Array(n);
  for (let i = 0; i < n; i++) { let v = a[i]; for (let j = Math.max(0, i - r); j <= Math.min(n - 1, i + r); j++) if (max ? a[j] > v : a[j] < v) v = a[j]; o[i] = v; }
  return o;
}
function mean(a, size) {                                                    // moyenne glissante, bords en miroir (comme scipy)
  const n = a.length, o = new Float64Array(n), l = size >> 1;
  for (let i = 0; i < n; i++) { let s = 0; for (let j = i - l; j < i - l + size; j++) { let q = j; while (q < 0 || q >= n) q = q < 0 ? -q - 1 : 2 * n - q - 1; s += a[q]; } o[i] = s / size; }
  return o;
}
function fill(v, bad) {                                                     // interpole les trous
  const n = v.length;
  let a = -1;
  for (let i = 0; i <= n; i++) if (i === n || !bad[i]) {
    for (let j = a + 1; j < i; j++) v[j] = a < 0 ? v[i] : i === n ? v[a] : v[a] + (v[i] - v[a]) * (j - a) / (i - a);
    a = i;
  }
}
function lineImage(S, W, H, l) {
  const {g, px, P} = S, e = Math.floor(.12 * P), [x0, y0, x1, y1] = l.box;
  const X0 = Math.max(0, x0 - e), X1 = Math.min(W, x1 + e), Y0 = Math.max(0, y0 - e), Y1 = Math.min(H, y1 + e), w = X1 - X0, h = Y1 - Y0;
  const s = new Float32Array(w * h), T = new Float64Array(w).fill(h), B = new Float64Array(w).fill(-1);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y + Y0) * W + x + X0;
    let other = false, mine = false;
    for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) {
      const yy = y + a, xx = x + b;
      if (yy < 0 || xx < 0 || yy >= h || xx >= w) continue;
      const o = px[(yy + Y0) * W + xx + X0];
      if (o === l.i) mine = true; else if (o !== -1) other = true;
    }
    s[y * w + x] = other && !mine ? 250 : g[i];
    if (px[i] === l.i) { if (T[x] === h) T[x] = y; B[x] = y; }
  }
  const k = Math.max(1, Math.floor(.22 * P)), t = slide(T, k, false), b = slide(B, k, true), bad = t.map((v, i) => v > b[i] ? 1 : 0);
  if (bad.some(v => !v)) {
    fill(t, bad); fill(b, bad);
    const tt = mean(t, k), bb = mean(b, k);
    for (let x = 0; x < w; x++) { const lo = tt[x] - .1 * P, hi = bb[x] + .1 * P; for (let y = 0; y < h; y++) if (y < lo || y > hi) s[y * w + x] = 0; }
  }
  return {s, w, h, X0, Y0};
}

// Redimensionnement Lanczos (même calcul que Pillow, utilisé à l'entraînement)
function lanczos(src, w, h, W, H) {
  const coef = (n, N) => {
    const sc = n / N, f = Math.max(sc, 1), sup = 3 * f, o = [];
    for (let i = 0; i < N; i++) {
      const c = (i + .5) * sc, a = Math.max(0, Math.floor(c - sup + .5)), b = Math.min(n, Math.floor(c + sup + .5)), k = new Float32Array(b - a);
      let s = 0;
      for (let j = a; j < b; j++) { const x = (j + .5 - c) / f, v = x === 0 ? 1 : Math.abs(x) < 3 ? 3 * Math.sin(Math.PI * x) * Math.sin(Math.PI * x / 3) / (Math.PI * Math.PI * x * x) : 0; k[j - a] = v; s += v; }
      for (let j = 0; j < k.length; j++) k[j] /= s;
      o.push([a, k]);
    }
    return o;
  };
  const cx = coef(w, W), cy = coef(h, H), t = new Float32Array(W * h), o = new Float32Array(W * H);
  const q = v => v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
  for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) { const [a, k] = cx[x]; let s = 0; for (let j = 0; j < k.length; j++) s += src[y * w + a + j] * k[j]; t[y * W + x] = q(s); }
  for (let y = 0; y < H; y++) { const [a, k] = cy[y]; for (let x = 0; x < W; x++) { let s = 0; for (let j = 0; j < k.length; j++) s += t[(a + j) * W + x] * k[j]; o[y * W + x] = q(s); } }
  return o;
}

// Entrée du réseau : 120 px de haut, 16 px de blanc de chaque côté, encre = 1
function netInput(L) {
  const w = Math.max(16, Math.round(L.w * 120 / L.h)), r = lanczos(L.s, L.w, L.h, w, 120), W = w + 32, x = new Float32Array(120 * W);
  for (let y = 0; y < 120; y++) for (let i = 0; i < w; i++) x[y * W + i + 16] = 1 - r[y * w + i] / 255;
  return {x, W, scale: L.h / 120};
}

// Entrée du second réseau, qui ne lit que les numéros : l'encre de la ligne l entre lo et hi, agrandie à 30 px de haut
function numInput(S, W, H, l, lo, hi) {
  const {c, px, g} = S, ids = new Set(), [bx0, by0, bx1, by1] = l.box;
  let x0 = 1e9, y0 = 1e9, x1 = -1, y1 = -1;
  if (S.byLine !== l) {                                                     // composantes de cette ligne, gardées d'un numéro à l'autre
    S.byLine = l; S.mine = [];
    for (let i = 1; i < c.n; i++) {
      if (c.a[i] < 6 || c.x[i] >= bx1 || c.x[i] + c.w[i] <= bx0 || c.y[i] >= by1 || c.y[i] + c.h[i] <= by0) continue;
      let o = -1;
      for (let y = c.y[i] + (c.h[i] >> 1), x = c.x[i]; x < c.x[i] + c.w[i] && o < 0; x++) if (c.lab[y * W + x] === i) o = px[y * W + x];
      if (o === l.i) S.mine.push(i);
    }
  }
  for (const i of S.mine) {
    const m = c.x[i] + c.w[i] / 2;
    if (m < lo || m > hi) continue;
    ids.add(i);
    x0 = Math.min(x0, c.x[i]); y0 = Math.min(y0, c.y[i]); x1 = Math.max(x1, c.x[i] + c.w[i]); y1 = Math.max(y1, c.y[i] + c.h[i]);
  }
  if (!ids.size) return null;
  const p = 4, w = x1 - x0 + 2 * p, h = y1 - y0 + 2 * p, t = new Float32Array(w * h).fill(245);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const X = x + x0 - p, Y = y + y0 - p;
    if (X < 1 || Y < 1 || X >= W - 1 || Y >= H - 1) continue;
    let near = false;
    for (let b = -1; b < 2 && !near; b++) for (let a = -1; a < 2; a++) if (ids.has(c.lab[(Y + b) * W + X + a])) { near = true; break; }
    if (near) t[y * w + x] = Math.min(245, g[Y * W + X]);
  }
  const f = 30 / (y1 - y0), N = 40, rw = Math.max(8, Math.round(w * f)), rh = Math.max(1, Math.round(h * f)), r = lanczos(t, w, h, rw, rh);
  let m = 0;
  for (let i = 0; i < r.length; i++) { r[i] = Math.max(0, Math.min(1, 1 - r[i] / 245)); if (r[i] > m) m = r[i]; }
  const V = rw + 8, x = new Float32Array(N * V), top = Math.floor((N - rh) / 2);
  for (let y = 0; y < rh; y++) { const Y = y + top; if (Y >= 0 && Y < N) for (let i = 0; i < rw; i++) x[Y * V + i + 4] = m > .15 ? r[y * rw + i] / m : r[y * rw + i]; }
  return {x, W: V, box: [x0, y0, x1, y1]};
}


/* ---------- Texte : des probabilités du réseau aux mots ---------- */
// Formules imprimées en un seul signe : ﷺ et ﷻ s'affichent partout, les autres sont écrites en toutes lettres.
const FORMULA = {'\ufd40': 'رحمه الله', '\ufd41': 'رضي الله عنه', '\ufd42': 'رضي الله عنها', '\ufd43': 'رضي الله عنهم', '\ufd44': 'رضي الله عنهما', '\ufd45': 'رضي الله عنهن',
  '\ufd46': 'صلى الله عليه وآله', '\ufd47': 'عليه السلام', '\ufd48': 'عليهم السلام', '\ufd49': 'عليهما السلام', '\ufd4a': 'عليه الصلاة والسلام', '\ufd4c': 'صلى الله عليه وآله وسلم',
  '\ufd4e': 'تبارك وتعالى', '\ufd4f': 'رحمهم الله', '\ufdfe': 'سبحانه وتعالى', '\ufdff': 'عز وجل', '\ue000': 'جل وعلا', '\ue001': 'رحمها الله', '\ue002': 'رحمهما الله', '\ue004': 'تعالى'};
const HARAKA = ['', '\u064e', '\u064f', '\u0650', '\u0652', '\u0651', '\u0651\u064e', '\u0651\u064f', '\u0651\u0650', '\u064b', '\u064c', '\u064d', '\u0651\u064b', '\u0651\u064c', '\u0651\u064d', '\u0670'];
const MIRROR = {'(': ')', ')': '(', '[': ']', ']': '[', '{': '}', '}': '{', '<': '>', '>': '<', '«': '»', '»': '«', '\ufd3e': '\ufd3f', '\ufd3f': '\ufd3e'};
const COMPOSE = {'ا\u0654': 'أ', 'ا\u0653': 'آ', 'و\u0654': 'ؤ', 'ي\u0654': 'ئ', 'ى\u0654': 'ئ', 'ا\u0655': 'إ'};
const ARAB = {'ک': 'ك', 'ی': 'ي', 'ہ': 'ه', 'ھ': 'ه', 'ۀ': 'ة', '۔': '.', '٫': '،'};
for (let i = 0; i < 10; i++) ARAB[String.fromCharCode(0x6f0 + i)] = String.fromCharCode(0x660 + i);     // chiffres persans -> arabes
const isLetter = c => c >= '\u0621' && c <= '\u064a' && c !== '\u0640';
const NUM = /[A-Za-z0-9]+(?:[./:,،\-][A-Za-z0-9]+)*%?|[٠-٩]+(?:[./:,،][٠-٩]+)*/g;

// y : probabilités des signes (T x C), hv : voyelles (T x 16) ou null. Renvoie les signes en ordre de lecture.
function decode(y, T, C, codec, hv) {
  let out = [], prev = 0;
  for (let t = 0; t < T; t++) {
    let k = 0, m = -1;
    for (let c = 0; c < C; c++) { const v = y[t * C + c]; if (v > m) { m = v; k = c; } }
    if (k && k === prev) { const o = out[out.length - 1]; if (m > o.p) { o.p = m; o.t = t; } o.t1 = t; }
    else if (k) {
      let second = 0;
      for (let c = 1; c < C; c++) if (c !== k && y[t * C + c] > second) second = y[t * C + c];
      out.push({c: codec[k], p: m, t, t0: t, t1: t});
    }
    prev = k;
  }
  // gauche -> droite devient ordre de lecture ; les nombres gardent leur sens
  out.reverse();
  for (const o of out) o.c = ARAB[o.c] || MIRROR[o.c] || o.c;
  const s = out.map(o => o.c).join('');
  for (const m of s.matchAll(NUM)) { const a = m.index, b = a + m[0].length, r = out.slice(a, b).reverse(); for (let i = a; i < b; i++) out[i] = r[i - a]; }
  // recolle hamza et madda sur leur lettre
  const res = [];
  for (const o of out) {
    const l = res[res.length - 1];
    if ((o.c === '\u0653' || o.c === '\u0654' || o.c === '\u0655') && l) { const z = COMPOSE[l.c + o.c]; if (z) { l.c = z; l.p = Math.min(l.p, o.p); } continue; }
    if (o.c >= '\u064b' && o.c <= '\u0652') continue;                      // voyelles : lues par la seconde sortie
    res.push(o);
  }
  if (hv) for (const o of res) if (isLetter(o.c)) {
    let k = 0, m = -1e9;
    for (let c = 0; c < 16; c++) { const v = hv[o.t * 16 + c]; if (v > m) { m = v; k = c; } }
    o.v = HARAKA[k];
  }
  return res;
}

// Sortie du réseau des numéros -> numéro en ordre de lecture. Chiffres arabes ou latins, jamais mélangés ;
// want : écriture dominante de la page (1 arabe, -1 latine, 0 inconnue), qui départage ١ / 1 ou ٥ / 0.
const NSIGNS = ['', ...'0123456789٠١٢٣٤٥٦٧٨٩()[]/-،.:'];
function decodeNumber(y, T, C, want) {
  let best = null;
  for (const ar of [true, false]) {
    let s = '', p = 1, score = (want ? 2 * want : 1) * (ar ? 1 : -1), prev = 0;
    const ps = [];
    for (let t = 0; t < T; t++) {
      let k = 0, m = -1;
      for (let c = 0; c < C; c++) { if (c >= (ar ? 1 : 11) && c <= (ar ? 10 : 20)) continue; const v = y[t * C + c]; if (v > m) { m = v; k = c; } }
      score += Math.log(Math.max(1e-6, m));
      if (k && k === prev) ps[ps.length - 1] = Math.max(ps[ps.length - 1], m);
      else if (k) { s += NSIGNS[k]; ps.push(m); }
      prev = k;
    }
    for (let i = 0; i < s.length; i++) if (/[0-9٠-٩]/.test(s[i])) p = Math.min(p, ps[i]);
    if (!best || score > best.score) best = {s, p, score, ar};
  }
  best.s = best.s.split('').reverse().map(c => MIRROR[c] || c).join('').replace(NUM, m => m.split('').reverse().join(''));
  return best;
}

// Encre qu'aucun signe lu n'explique (symbole inconnu, ornement) : rien ne doit être sauté en silence.
// xs : positions des signes lus, de gauche à droite. Renvoie [x0, x1] de chaque zone non lue.
function unread(S, W, l, xs) {
  const [x0, y0, x1, y1] = l.box, P = S.P, n = x1 - x0, col = new Float32Array(n), out = [];
  for (let y = y0; y < y1; y++) for (let x = 0; x < n; x++) if (S.px[y * W + x0 + x] === l.i) col[x]++;
  const pts = [x0 - .5 * P, ...xs, x1 + .5 * P];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i];
    if (b - a < .8 * P) continue;
    const p = Math.max(0, Math.round(a + .2 * P - x0)), q = Math.min(n, Math.round(b - .2 * P - x0));
    if (q - p < .3 * P) continue;
    let full = 0, ink = 0;
    for (let x = p; x < q; x++) { if (col[x]) full++; ink += col[x]; }
    if (full > .7 * (q - p) && ink / (q - p) > .2 * P) out.push([x0 + p, x0 + q]);
  }
  return out;
}

// Espaces d'usage autour de la ponctuation (le contenu ne change pas)
const tidy = t => t
  .replace(/ +(?=[،؛:.؟!)\]»\ufd3e])/g, '')
  .replace(/([(\[«\ufd3f]) +/g, '$1')
  .replace(/([\u0621-\u0652:])(?=[\[«\ufd3f]|\((?![٠-٩0-9]+\)))/g, '$1 ')
  .replace(/([،؛])(?=[\u0621-\u064a])/g, '$1 ')
  .replace(/([)\]»\ufd3e])(?=[\u0621-\u064a])/g, '$1 ');

root.Lecteur = {decode, decodeNumber, unread, tidy, FORMULA, isLetter, flatten, otsu, components, clean, skew, shear, pitch, letterHeight, ridges, segment, lineImage, lanczos, netInput, numInput};
})(typeof self !== 'undefined' ? self : globalThis);
