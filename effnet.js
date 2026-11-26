// EfficientNet-B0 (ImageNet weights, as torchvision) running in the browser.
// Same preprocessing as Method C: letterbox to 224x224 (bicubic, black padding), ImageNet normalisation, 1280-d average-pooled features.
const Effnet = (() => {
  const LAYERS = [{"t":"stem","w":[0,864],"b":[864,32],"o":32},{"t":"blk","s":1,"dw":[[896,288],[1184,32],3],"pj":[[1216,512],[1728,16],16],"se":[[1744,256],[2000,8],8,[2008,256],[2264,32]]},{"t":"blk","s":2,"ex":[[2296,1536],[3832,96],96],"dw":[[3928,864],[4792,96],3],"pj":[[4888,2304],[7192,24],24],"se":[[7216,384],[7600,4],4,[7604,384],[7988,96]]},{"t":"blk","s":1,"ex":[[8084,3456],[11540,144],144],"dw":[[11684,1296],[12980,144],3],"pj":[[13124,3456],[16580,24],24],"se":[[16604,864],[17468,6],6,[17474,864],[18338,144]]},{"t":"blk","s":2,"ex":[[18482,3456],[21938,144],144],"dw":[[22082,3600],[25682,144],5],"pj":[[25826,5760],[31586,40],40],"se":[[31626,864],[32490,6],6,[32496,864],[33360,144]]},{"t":"blk","s":1,"ex":[[33504,9600],[43104,240],240],"dw":[[43344,6000],[49344,240],5],"pj":[[49584,9600],[59184,40],40],"se":[[59224,2400],[61624,10],10,[61634,2400],[64034,240]]},{"t":"blk","s":2,"ex":[[64274,9600],[73874,240],240],"dw":[[74114,2160],[76274,240],3],"pj":[[76514,19200],[95714,80],80],"se":[[95794,2400],[98194,10],10,[98204,2400],[100604,240]]},{"t":"blk","s":1,"ex":[[100844,38400],[139244,480],480],"dw":[[139724,4320],[144044,480],3],"pj":[[144524,38400],[182924,80],80],"se":[[183004,9600],[192604,20],20,[192624,9600],[202224,480]]},{"t":"blk","s":1,"ex":[[202704,38400],[241104,480],480],"dw":[[241584,4320],[245904,480],3],"pj":[[246384,38400],[284784,80],80],"se":[[284864,9600],[294464,20],20,[294484,9600],[304084,480]]},{"t":"blk","s":1,"ex":[[304564,38400],[342964,480],480],"dw":[[343444,12000],[355444,480],5],"pj":[[355924,53760],[409684,112],112],"se":[[409796,9600],[419396,20],20,[419416,9600],[429016,480]]},{"t":"blk","s":1,"ex":[[429496,75264],[504760,672],672],"dw":[[505432,16800],[522232,672],5],"pj":[[522904,75264],[598168,112],112],"se":[[598280,18816],[617096,28],28,[617124,18816],[635940,672]]},{"t":"blk","s":1,"ex":[[636612,75264],[711876,672],672],"dw":[[712548,16800],[729348,672],5],"pj":[[730020,75264],[805284,112],112],"se":[[805396,18816],[824212,28],28,[824240,18816],[843056,672]]},{"t":"blk","s":2,"ex":[[843728,75264],[918992,672],672],"dw":[[919664,16800],[936464,672],5],"pj":[[937136,129024],[1066160,192],192],"se":[[1066352,18816],[1085168,28],28,[1085196,18816],[1104012,672]]},{"t":"blk","s":1,"ex":[[1104684,221184],[1325868,1152],1152],"dw":[[1327020,28800],[1355820,1152],5],"pj":[[1356972,221184],[1578156,192],192],"se":[[1578348,55296],[1633644,48],48,[1633692,55296],[1688988,1152]]},{"t":"blk","s":1,"ex":[[1690140,221184],[1911324,1152],1152],"dw":[[1912476,28800],[1941276,1152],5],"pj":[[1942428,221184],[2163612,192],192],"se":[[2163804,55296],[2219100,48],48,[2219148,55296],[2274444,1152]]},{"t":"blk","s":1,"ex":[[2275596,221184],[2496780,1152],1152],"dw":[[2497932,28800],[2526732,1152],5],"pj":[[2527884,221184],[2749068,192],192],"se":[[2749260,55296],[2804556,48],48,[2804604,55296],[2859900,1152]]},{"t":"blk","s":1,"ex":[[2861052,221184],[3082236,1152],1152],"dw":[[3083388,10368],[3093756,1152],3],"pj":[[3094908,368640],[3463548,320],320],"se":[[3463868,55296],[3519164,48],48,[3519212,55296],[3574508,1152]]},{"t":"head","w":[3575660,409600],"b":[3985260,1280],"o":1280}];
  let P = null, loading = null;
  function half2float(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) { const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024); }
    return out;
  }
  function load(url) {
    if (P) return Promise.resolve();
    if (!loading) loading = fetch(url || 'data/effnet_b0.f16').then((r) => { if (!r.ok) throw new Error('weights'); return r.arrayBuffer(); })
      .then((buf) => { P = half2float(new Uint16Array(buf)); });
    return loading;
  }
  const W = (r) => P.subarray(r[0], r[0] + r[1]);
  const silu = (a) => { for (let i = 0; i < a.length; i++) { const v = a[i]; a[i] = v / (1 + Math.exp(-v)); } return a; };
  function pw(x, C, Pn, w, b, O) {   // 1x1 conv
    const out = new Float32Array(O * Pn);
    for (let o = 0; o < O; o++) { const ro = out.subarray(o * Pn, o * Pn + Pn); ro.fill(b[o]);
      for (let c = 0; c < C; c++) { const wv = w[o * C + c]; if (wv === 0) continue; const xc = x.subarray(c * Pn, c * Pn + Pn); for (let p = 0; p < Pn; p++) ro[p] += wv * xc[p]; } }
    return out;
  }
  function dw(x, C, H, Wd, w, b, k, s) {
    const pad = k >> 1, Ho = Math.floor((H + 2 * pad - k) / s) + 1, Wo = Math.floor((Wd + 2 * pad - k) / s) + 1, out = new Float32Array(C * Ho * Wo);
    for (let c = 0; c < C; c++) { const xc = c * H * Wd, oc = c * Ho * Wo, wc = c * k * k;
      for (let i = 0; i < Ho; i++) for (let j = 0; j < Wo; j++) { let acc = b[c];
        for (let u = 0; u < k; u++) { const y = i * s + u - pad; if (y < 0 || y >= H) continue;
          for (let v = 0; v < k; v++) { const xx = j * s + v - pad; if (xx < 0 || xx >= Wd) continue; acc += w[wc + u * k + v] * x[xc + y * Wd + xx]; } }
        out[oc + i * Wo + j] = acc; } }
    return { out, Ho, Wo };
  }
  function stem(x, w, b) {   // 3x3 stride 2, 3 -> 32
    const H = 224, Wd = 224, Ho = 112, Wo = 112, out = new Float32Array(32 * Ho * Wo);
    for (let o = 0; o < 32; o++) for (let i = 0; i < Ho; i++) for (let j = 0; j < Wo; j++) { let acc = b[o];
      for (let c = 0; c < 3; c++) for (let u = 0; u < 3; u++) { const y = i * 2 + u - 1; if (y < 0 || y >= H) continue;
        for (let v = 0; v < 3; v++) { const xx = j * 2 + v - 1; if (xx < 0 || xx >= Wd) continue; acc += w[((o * 3 + c) * 3 + u) * 3 + v] * x[c * H * Wd + y * Wd + xx]; } }
      out[o * Ho * Wo + i * Wo + j] = acc; }
    return out;
  }
  function se(x, C, Pn, L) {
    const [rw, rb, R, ew, eb] = L.se, wr = W(rw), br = W(rb), we = W(ew), be = W(eb), m = new Float32Array(C), z = new Float32Array(R);
    for (let c = 0; c < C; c++) { let s = 0; for (let p = 0; p < Pn; p++) s += x[c * Pn + p]; m[c] = s / Pn; }
    for (let r = 0; r < R; r++) { let s = br[r]; for (let c = 0; c < C; c++) s += wr[r * C + c] * m[c]; z[r] = s / (1 + Math.exp(-s)); }
    for (let c = 0; c < C; c++) { let s = be[c]; for (let r = 0; r < R; r++) s += we[c * R + r] * z[r]; const g = 1 / (1 + Math.exp(-s)); for (let p = 0; p < Pn; p++) x[c * Pn + p] *= g; }
  }
  function forward(x) {   // x: Float32Array 3*224*224 (normalised)
    let C = 32, H = 112, Wd = 112, L0 = LAYERS[0];
    let cur = silu(stem(x, W(L0.w), W(L0.b)));
    for (let li = 1; li < LAYERS.length - 1; li++) { const L = LAYERS[li], inp = cur, Cin = C; let t = cur;
      if (L.ex) { t = silu(pw(t, C, H * Wd, W(L.ex[0]), W(L.ex[1]), L.ex[2])); C = L.ex[2]; }
      const d = dw(t, C, H, Wd, W(L.dw[0]), W(L.dw[1]), L.dw[2], L.s); t = silu(d.out); H = d.Ho; Wd = d.Wo;
      se(t, C, H * Wd, L);
      t = pw(t, C, H * Wd, W(L.pj[0]), W(L.pj[1]), L.pj[2]); C = L.pj[2];
      if (L.s === 1 && C === Cin) for (let i = 0; i < t.length; i++) t[i] += inp[i];
      cur = t; }
    const Lh = LAYERS[LAYERS.length - 1], h = silu(pw(cur, C, H * Wd, W(Lh.w), W(Lh.b), 1280)), Pn = H * Wd, e = new Float32Array(1280);
    for (let c = 0; c < 1280; c++) { let s = 0; for (let p = 0; p < Pn; p++) s += h[c * Pn + p]; e[c] = s / Pn; }
    return e;
  }
  const pyRound = (v) => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
  function preprocess(rgba, w, h, resize) {   // resize(ch, w, h, ow, oh) -> Uint8Array  (Pillow bicubic)
    const r = 224 / Math.max(w, h), nw = Math.max(1, pyRound(w * r)), nh = Math.max(1, pyRound(h * r)), ox = (224 - nw) >> 1, oy = (224 - nh) >> 1;
    const M = [0.485, 0.456, 0.406], S = [0.229, 0.224, 0.225], x = new Float32Array(3 * 224 * 224);
    for (let c = 0; c < 3; c++) { const ch = new Uint8Array(w * h); for (let i = 0; i < w * h; i++) ch[i] = rgba[i * 4 + c];
      const rs = resize(ch, w, h, nw, nh, 'bicubic'), base = c * 224 * 224, zero = (0 - M[c]) / S[c];
      x.subarray(base, base + 224 * 224).fill(zero);
      for (let y = 0; y < nh; y++) for (let xx = 0; xx < nw; xx++) x[base + (y + oy) * 224 + xx + ox] = (rs[y * nw + xx] / 255 - M[c]) / S[c]; }
    return x;
  }
  async function embed(rgba, w, h, resize) { await load(); return forward(preprocess(rgba, w, h, resize)); }
  return { load, embed, forward, preprocess, ready: () => !!P };
})();
if (typeof module !== 'undefined') module.exports = Effnet;
