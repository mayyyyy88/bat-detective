// Few-shot bat ID - in-browser engine for methods A (CNN), B (HOG + SVM) and C (EfficientNet prototypes).
// Each step copies the Python pipeline used in the report (numpy/scipy/skimage/Pillow), checked file by file.
const Engine = (() => {
  // ---------------------------------------------------------------- decoding helpers
  function b64f32(s) { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new Float32Array(u.buffer); }
  function b64f16(s) {
    const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
    const h = new Uint16Array(u.buffer), out = new Float32Array(h.length);
    for (let i = 0; i < h.length; i++) {
      const x = h[i], s2 = x & 0x8000 ? -1 : 1, e = (x >> 10) & 31, f = x & 1023;
      out[i] = e === 0 ? s2 * f * Math.pow(2, -24) : e === 31 ? (f ? NaN : s2 * Infinity) : s2 * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }
  function parseWav(buf) {
    const dv = new DataView(buf), tag = (o) => String.fromCharCode(dv.getUint8(o), dv.getUint8(o + 1), dv.getUint8(o + 2), dv.getUint8(o + 3));
    if (dv.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Please choose a .wav sound or a .jpg / .png photo');
    let o = 12, fmt = null, data = null;
    while (o + 8 <= dv.byteLength) {
      const id = tag(o), size = dv.getUint32(o + 4, true);
      if (id === 'fmt ') fmt = { format: dv.getUint16(o + 8, true), ch: dv.getUint16(o + 10, true), sr: dv.getUint32(o + 12, true), bits: dv.getUint16(o + 22, true) };
      if (id === 'data') { data = { off: o + 8, size: Math.min(size, dv.byteLength - o - 8) }; break; }
      o += 8 + size + (size % 2);
    }
    if (!fmt || !data) throw new Error('Could not read this WAV file');
    let { format, ch, sr, bits } = fmt; if (format === 0xFFFE) format = bits >= 32 ? 3 : 1;
    const bps = bits / 8, n = Math.floor(data.size / (bps * ch)), y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let c = 0; c < ch; c++) {
        const p = data.off + (i * ch + c) * bps; let v;
        if (format === 3) v = bits === 64 ? dv.getFloat64(p, true) : dv.getFloat32(p, true);
        else if (bits === 8) v = (dv.getUint8(p) - 128) / 128;
        else if (bits === 16) v = dv.getInt16(p, true) / 32768;
        else if (bits === 24) v = (dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getInt8(p + 2) << 16)) / 8388608;
        else v = dv.getInt32(p, true) / 2147483648;
        s += v;
      }
      y[i] = s / ch;
    }
    return { sr, y };
  }
  function resampleLinear(y, from, to) {
    if (from === to) return y;
    const n = Math.round(y.length * to / from), out = new Float64Array(n);
    for (let i = 0; i < n; i++) { const x = i * from / to, i0 = Math.floor(x), t = x - i0; out[i] = (y[i0] || 0) * (1 - t) + (y[i0 + 1] || 0) * t; }
    return out;
  }

  // ---------------------------------------------------------------- audio: STFT -> mel -> dB (librosa-equivalent)
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
    for (let len = 2; len <= n; len <<= 1) {
      const a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const j = i + k + len / 2, vr = re[j] * cr - im[j] * ci, vi = re[j] * ci + im[j] * cr;
          re[j] = re[i + k] - vr; im[j] = im[i + k] - vi; re[i + k] += vr; im[i + k] += vi;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  const hz2mel = (f) => { const a = 200 / 3, mh = 1000, mm = mh / a, ls = Math.log(6.4) / 27; return f >= mh ? mm + Math.log(f / mh) / ls : f / a; };
  const mel2hz = (m) => { const a = 200 / 3, mh = 1000, mm = mh / a, ls = Math.log(6.4) / 27; return m >= mm ? mh * Math.exp(ls * (m - mm)) : a * m; };
  const melCache = {};
  function melFilters(sr, nfft, nm) {
    const key = sr + '|' + nfft + '|' + nm; if (melCache[key]) return melCache[key];
    const nb = nfft / 2 + 1, lo = hz2mel(0), hi = hz2mel(sr / 2), mf = [];
    for (let i = 0; i < nm + 2; i++) mf.push(mel2hz(lo + (hi - lo) * i / (nm + 1)));
    const W = [];
    for (let m = 0; m < nm; m++) {
      const row = new Float64Array(nb), en = 2 / (mf[m + 2] - mf[m]);
      for (let k = 0; k < nb; k++) { const f = k * sr / nfft, l = (f - mf[m]) / (mf[m + 1] - mf[m]), u = (mf[m + 2] - f) / (mf[m + 2] - mf[m + 1]); row[k] = Math.max(0, Math.min(l, u)) * en; }
      W.push(row);
    }
    return (melCache[key] = W);
  }
  function melDb(y, sr, nfft, hop, nm) {
    const half = nfft / 2, nb = half + 1, yp = new Float64Array(y.length + nfft); yp.set(y, half);
    const nf = 1 + Math.floor((yp.length - nfft) / hop), W = melFilters(sr, nfft, nm);
    const win = new Float64Array(nfft); for (let i = 0; i < nfft; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / nfft);
    const S = Array.from({ length: nm }, () => new Float64Array(nf)), re = new Float64Array(nfft), im = new Float64Array(nfft), pw = new Float64Array(nb);
    for (let t = 0; t < nf; t++) {
      for (let i = 0; i < nfft; i++) { re[i] = yp[t * hop + i] * win[i]; im[i] = 0; }
      fft(re, im); for (let k = 0; k < nb; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
      for (let m = 0; m < nm; m++) { let a = 0; const w = W[m]; for (let k = 0; k < nb; k++) a += w[k] * pw[k]; S[m][t] = a; }
    }
    let mx = 0; for (const r of S) for (const v of r) if (v > mx) mx = v;
    const ref = 10 * Math.log10(Math.max(1e-10, mx)); let top = -Infinity;
    for (const r of S) for (let t = 0; t < nf; t++) { r[t] = 10 * Math.log10(Math.max(1e-10, r[t])) - ref; if (r[t] > top) top = r[t]; }
    for (const r of S) for (let t = 0; t < nf; t++) r[t] = Math.max(r[t], top - 80);
    return S;   // [mel][frame], dB
  }

  // ---------------------------------------------------------------- skimage.transform.resize(anti_aliasing=True), order 1, mode 'reflect'
  const mirror = (i, n) => { if (n === 1) return 0; const p = 2 * (n - 1); i = Math.abs(i) % p; return i >= n ? p - i : i; };
  function gauss1d(sigma) { const r = Math.floor(4 * sigma + 0.5), k = []; let s = 0; for (let x = -r; x <= r; x++) { const v = Math.exp(-0.5 * x * x / (sigma * sigma)); k.push(v); s += v; } return { r, k: k.map((v) => v / s) }; }
  function skResize(img, oh, ow) {
    const H = img.length, W = img[0].length; let mn = Infinity, mx = -Infinity;
    for (const r of img) for (const v of r) { if (v < mn) mn = v; if (v > mx) mx = v; }
    let a = img.map((r) => Float64Array.from(r));
    const sr = Math.max(0, (H / oh - 1) / 2), sc = Math.max(0, (W / ow - 1) / 2);
    if (sc > 0) { const { r, k } = gauss1d(sc); a = a.map((row) => { const o = new Float64Array(W); for (let x = 0; x < W; x++) { let s = 0; for (let j = -r; j <= r; j++) s += k[j + r] * row[mirror(x + j, W)]; o[x] = s; } return o; }); }
    if (sr > 0) { const { r, k } = gauss1d(sr), b = Array.from({ length: H }, () => new Float64Array(W)); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let s = 0; for (let j = -r; j <= r; j++) s += k[j + r] * a[mirror(y + j, H)][x]; b[y][x] = s; } a = b; }
    const lin = (n, o) => Array.from({ length: o }, (_, i) => { const c = (i + 0.5) * n / o - 0.5, i0 = Math.floor(c); return [mirror(i0, n), mirror(i0 + 1, n), c - i0]; });
    const cy = lin(H, oh), cx = lin(W, ow), out = [];
    for (let y = 0; y < oh; y++) {
      const [y0, y1, ty] = cy[y], row = new Float64Array(ow);
      for (let x = 0; x < ow; x++) { const [x0, x1, tx] = cx[x]; let v = (1 - ty) * ((1 - tx) * a[y0][x0] + tx * a[y0][x1]) + ty * ((1 - tx) * a[y1][x0] + tx * a[y1][x1]); row[x] = Math.min(mx, Math.max(mn, v)); }
      out.push(row);
    }
    return out;
  }

  // ---------------------------------------------------------------- skimage.feature.hog (9 orientations, 8x8 cells, 2x2 blocks, L2-Hys)
  function hogFeat(img) {
    const H = img.length, W = img[0].length, mag = [], ori = [];
    for (let y = 0; y < H; y++) {
      const mr = new Float64Array(W), orr = new Float64Array(W);
      for (let x = 0; x < W; x++) {
        const gr = y === 0 || y === H - 1 ? 0 : img[y + 1][x] - img[y - 1][x], gc = x === 0 || x === W - 1 ? 0 : img[y][x + 1] - img[y][x - 1];
        mr[x] = Math.hypot(gc, gr); let o = Math.atan2(gr, gc) * 180 / Math.PI; o = ((o % 180) + 180) % 180; orr[x] = o;
      }
      mag.push(mr); ori.push(orr);
    }
    const nr = Math.floor(H / 8), nc = Math.floor(W / 8), hist = new Float64Array(nr * nc * 9), per = 180 / 9;
    for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) for (let i = 0; i < 9; i++) {
      const os = per * (i + 1), oe = per * i; let t = 0;
      for (let y = r * 8; y < r * 8 + 8; y++) for (let x = c * 8; x < c * 8 + 8; x++) { const o = ori[y][x]; if (o >= os || o < oe) continue; t += mag[y][x]; }
      hist[(r * nc + c) * 9 + i] = t / 64;
    }
    const out = [];
    for (let r = 0; r < nr - 1; r++) for (let c = 0; c < nc - 1; c++) {
      const blk = [];
      for (let br = 0; br < 2; br++) for (let bc = 0; bc < 2; bc++) for (let i = 0; i < 9; i++) blk.push(hist[((r + br) * nc + c + bc) * 9 + i]);
      let s = 0; for (const v of blk) s += v * v; let n = Math.sqrt(s + 1e-10);
      const b2 = blk.map((v) => Math.min(v / n, 0.2)); s = 0; for (const v of b2) s += v * v; n = Math.sqrt(s + 1e-10);
      for (const v of b2) out.push(v / n);
    }
    return out;
  }

  // ---------------------------------------------------------------- Pillow resize (8-bit, fixed point), BILINEAR / BICUBIC
  const FILT = { bilinear: { s: 1, f: (x) => { x = Math.abs(x); return x < 1 ? 1 - x : 0; } },
                 bicubic: { s: 2, f: (x) => { const a = -0.5; x = Math.abs(x); return x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0; } } };
  function pilCoeffs(inSize, outSize, flt) {
    const scale = inSize / outSize, fs = Math.max(scale, 1), sup = flt.s * fs, res = [];
    for (let xx = 0; xx < outSize; xx++) {
      const center = (xx + 0.5) * scale; let xmin = Math.trunc(center - sup + 0.5); if (xmin < 0) xmin = 0;
      let xmax = Math.trunc(center + sup + 0.5); if (xmax > inSize) xmax = inSize; xmax -= xmin;
      const k = []; let ww = 0; for (let x = 0; x < xmax; x++) { const w = flt.f((x + xmin - center + 0.5) / fs); k.push(w); ww += w; }
      res.push({ xmin, k: k.map((w) => { const v = ww !== 0 ? w / ww : w; return Math.trunc(v < 0 ? -0.5 + v * 4194304 : 0.5 + v * 4194304); }) });
    }
    return res;
  }
  const clip8 = (ss) => Math.min(255, Math.max(0, Math.floor(ss / 4194304)));
  function pilResize(ch, w, h, ow, oh, name) {   // ch: Uint8Array (w*h), returns Uint8Array (ow*oh)
    const flt = FILT[name]; let src = ch, sw = w;
    if (ow !== w) { const cx = pilCoeffs(w, ow, flt), t = new Uint8Array(ow * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < ow; x++) { const { xmin, k } = cx[x]; let ss = 2097152; for (let i = 0; i < k.length; i++) ss += src[y * w + xmin + i] * k[i]; t[y * ow + x] = clip8(ss); }
      src = t; sw = ow; }
    if (oh !== h) { const cy = pilCoeffs(h, oh, flt), t = new Uint8Array(sw * oh);
      for (let y = 0; y < oh; y++) { const { xmin, k } = cy[y]; for (let x = 0; x < sw; x++) { let ss = 2097152; for (let i = 0; i < k.length; i++) ss += src[(xmin + i) * sw + x] * k[i]; t[y * sw + x] = clip8(ss); } }
      src = t; }
    return src;
  }

  // ---------------------------------------------------------------- inputs per method
  function audioInputs(wav) {
    const y32 = resampleLinear(wav.y, wav.sr, 32000), n = 64000, y = new Float64Array(n); y.set(y32.subarray(0, Math.min(n, y32.length)));
    const S = melDb(y, 32000, 1024, 320, 128); let s = 0, ss = 0, N = 0;
    for (const r of S) for (const v of r) { s += v; N++; } const mu = s / N; for (const r of S) for (const v of r) ss += (v - mu) * (v - mu);
    const sd = Math.sqrt(ss / N) + 1e-6, F = S[0].length, cnn = new Float64Array(128 * F);
    for (let m = 0; m < 128; m++) for (let t = 0; t < F; t++) cnn[m * F + t] = (S[m][t] - mu) / sd;
    const Sb = melDb(wav.y, wav.sr, 1024, 256, 128), sp = skResize(Sb, 128, 128); let mn = Infinity, mx = -Infinity;
    for (const r of sp) for (const v of r) { if (v < mn) mn = v; if (v > mx) mx = v; }
    const hogIn = sp.map((r) => r.map((v) => (v - mn) / (mx - mn + 1e-8)));
    return { cnn: { data: cnn, C: 1, H: 128, W: F }, hog: hogFeat(hogIn), spec: Sb };
  }
  function photoInputs(rgba, w, h) {
    const R = new Uint8Array(w * h), G = new Uint8Array(w * h), B = new Uint8Array(w * h), L = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) { R[i] = rgba[i * 4]; G[i] = rgba[i * 4 + 1]; B[i] = rgba[i * 4 + 2]; L[i] = (R[i] * 19595 + G[i] * 38470 + B[i] * 7471 + 0x8000) >> 16; }
    const cnn = new Float64Array(3 * 128 * 128);
    [R, G, B].forEach((c, ci) => { const r = pilResize(c, w, h, 128, 128, 'bilinear'); for (let i = 0; i < 128 * 128; i++) cnn[ci * 16384 + i] = (r[i] / 255 - 0.5) / 0.5; });
    const l = pilResize(L, w, h, 128, 128, 'bicubic'), img = [];
    for (let y = 0; y < 128; y++) img.push(Float64Array.from(l.subarray(y * 128, y * 128 + 128)));
    return { cnn: { data: cnn, C: 3, H: 128, W: 128 }, hog: hogFeat(img) };
  }

  // ---------------------------------------------------------------- A: CompactCNN forward (eval mode)
  function cnnForward(net, inp) {
    let x = inp.data, C = inp.C, H = inp.H, W = inp.W;
    for (let L = 0; L < 4; L++) {
      const w = net.w['w' + L], [O] = net.shape['w' + L], g = net.w['g' + L], b = net.w['b' + L], rm = net.rm[L], rv = net.rv[L];
      const out = new Float64Array(O * H * W);
      for (let o = 0; o < O; o++) {
        const acc = new Float64Array(H * W);
        for (let c = 0; c < C; c++) {
          const xi = c * H * W, wi = (o * C + c) * 9;
          for (let ky = -1; ky <= 1; ky++) for (let kx = -1; kx <= 1; kx++) {
            const wv = w[wi + (ky + 1) * 3 + kx + 1]; if (wv === 0) continue;
            for (let y = Math.max(0, -ky); y < Math.min(H, H - ky); y++) { const row = xi + (y + ky) * W + kx, ar = y * W; for (let xx = Math.max(0, -kx); xx < Math.min(W, W - kx); xx++) acc[ar + xx] += wv * x[row + xx]; }
          }
        }
        const sc = g[o] / Math.sqrt(rv[o] + 1e-5), sh = b[o] - rm[o] * sc, oo = o * H * W;
        for (let i = 0; i < H * W; i++) { const v = acc[i] * sc + sh; out[oo + i] = v > 0 ? v : 0; }
      }
      if (L < 3) { const H2 = Math.floor(H / 2), W2 = Math.floor(W / 2), p = new Float64Array(O * H2 * W2);
        for (let o = 0; o < O; o++) for (let y = 0; y < H2; y++) for (let xx = 0; xx < W2; xx++) { const base = o * H * W + 2 * y * W + 2 * xx; p[(o * H2 + y) * W2 + xx] = Math.max(out[base], out[base + 1], out[base + W], out[base + W + 1]); }
        x = p; H = H2; W = W2; } else x = out;
      C = O;
    }
    const feat = new Float64Array(C); for (let c = 0; c < C; c++) { let s = 0; for (let i = 0; i < H * W; i++) s += x[c * H * W + i]; feat[c] = s / (H * W); }
    const fw = net.w.fw, fb = net.w.fb, nC = fb.length, logits = new Float64Array(nC);
    for (let k = 0; k < nC; k++) { let s = fb[k]; for (let c = 0; c < C; c++) s += fw[k * C + c] * feat[c]; logits[k] = s; }
    return { logits, feat };
  }

  // ---------------------------------------------------------------- shared alarm maths
  const softmax = (z, T = 1) => { const m = Math.max(...z.map((v) => v / T)), e = z.map((v) => Math.exp(v / T - m)), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  function protoDist(x, P, d) { let n = 0; for (const v of x) n += v * v; n = Math.sqrt(n) + 1e-12; const D = [];
    for (let c = 0; c < P.length / d; c++) { let dot = 0; for (let i = 0; i < d; i++) dot += x[i] * P[c * d + i]; D.push(Math.max(0, 2 - 2 * dot / n)); } return D; }
  function decide(probsOrNull, pred, conf, dist, m) { return { pred, conf, dist, flagConf: conf < m.t_conf, flagDist: dist > m.t_dist }; }

  function runA(net, inp) { const { logits, feat } = cnnForward(net, inp), p = softmax(Array.from(logits)), D = protoDist(feat, net.proto, feat.length);
    return decide(p, p.indexOf(Math.max(...p)), Math.max(...p), Math.min(...D), net); }
  function runB(md, x) {
    const d = x.length, nC = 6, ovo = []; for (let p = 0; p < md.b.length; p++) { let s = md.b[p]; for (let i = 0; i < d; i++) s += md.coef[p * d + i] * x[i]; ovo.push(s); }
    const votes = new Array(nC).fill(0), sc = new Array(nC).fill(0); let k = 0;
    for (let i = 0; i < nC; i++) for (let j = i + 1; j < nC; j++) { const conf = -ovo[k], predJ = ovo[k] < 0; sc[i] -= conf; sc[j] += conf; if (predJ) votes[j]++; else votes[i]++; k++; }
    const dec = votes.map((v, i) => v + sc[i] / (3 * (Math.abs(sc[i]) + 1))), p = softmax(dec, md.T), D = protoDist(x, md.proto, d);
    return decide(p, dec.indexOf(Math.max(...dec)), Math.max(...p), Math.min(...D), md); }
  function runC(md, e) { const D = protoDist(e, md.proto, e.length), p = softmax(D.map((v) => -v), md.T);
    return decide(p, D.indexOf(Math.min(...D)), Math.max(...p), Math.min(...D), md); }

  function prepare(M) {   // decode base64 weights once
    for (const key in M.models) { const md = M.models[key];
      const A = md.A; for (const n in A.w) if (typeof A.w[n] === 'string') A.w[n] = b64f32(A.w[n]);
      if (typeof A.proto === 'string') { A.proto = b64f32(A.proto); A.rm = A.rm.map(b64f32); A.rv = A.rv.map(b64f32); }
      if (typeof md.B.coef === 'string') { md.B.coef = b64f32(md.B.coef); md.B.proto = b64f32(md.B.proto); }
      if (typeof md.C.proto === 'string') md.C.proto = b64f32(md.C.proto); }
    if (typeof M.emb === 'string') M.emb = b64f16(M.emb);
    return M;
  }
  function embedding(M, hash) { const r = M.emb_index[hash]; if (!r) return null; const d = M.emb_dim; return { modality: r[0], e: M.emb.subarray(r[1] * d, r[1] * d + d) }; }
  return { parseWav, audioInputs, photoInputs, runA, runB, runC, prepare, embedding, b64f32, pilResize };
})();

