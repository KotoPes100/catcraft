(function () {
  "use strict";
  const DIR = "textures/skins/", KEY = "catcraft_skin";
  const SKIN_FILES = [];

  function humanoid(slim, legacy) {
    const a = slim ? 3 : 4;
    const bone = (name, pivot, origin, size, uv, over, infl, mirror) => ({
      name, pivot, cubes: [{ origin, size, uv, mirror, opaque: true }]
        .concat(over && !legacy ? [{ origin, size, uv: over, inflate: infl, mirror }] : [])
    });
    const head = bone("head", [0, 24, 0], [-4, 24, -4], [8, 8, 8], [0, 0]);
    head.cubes.push({ origin: [-4, 24, -4], size: [8, 8, 8], uv: [32, 0], inflate: 0.5 });
    return { tw: 64, th: legacy ? 32 : 64, bones: [
      head,
      bone("body", [0, 24, 0], [-4, 12, -2], [8, 12, 4], [16, 16], [16, 32], 0.25),
      bone("rightArm", [-5, 22, 0], [-4 - a, 12, -2], [a, 12, 4], [40, 16], [40, 32], 0.25),
      bone("leftArm", [5, 22, 0], [4, 12, -2], [a, 12, 4], legacy ? [40, 16] : [32, 48], [48, 48], 0.25, legacy),
      bone("rightLeg", [-1.9, 12, 0], [-3.9, 0, -2], [4, 12, 4], [0, 16], [0, 32], 0.25),
      bone("leftLeg", [1.9, 12, 0], [-0.1, 0, -2], [4, 12, 4], legacy ? [0, 16] : [16, 48], [0, 48], 0.25, legacy)
    ] };
  }

  function findGeometry(json, id) {
    if (!json) return null;
    const list = json["minecraft:geometry"];
    if (list) {
      const g = list.find(x => x.description.identifier === id) || (!id && list[0]);
      return g ? { tw: g.description.texture_width || 64, th: g.description.texture_height || 64, bones: g.bones || [] } : null;
    }
    const names = Object.keys(json).filter(k => k.startsWith("geometry."));
    const key = names.find(k => k.split(":")[0] === id) || (!id && names[0]);
    if (!key) return null;
    const g = json[key], parentId = key.split(":")[1];
    const parent = parentId && (findGeometry(json, parentId) || humanoid(/slim/i.test(parentId)));
    const bones = new Map((parent ? parent.bones : []).map(b => [b.name, b]));
    (g.bones || []).forEach(b => bones.set(b.name, b.reset ? b : Object.assign({}, bones.get(b.name), b)));
    return { tw: g.texturewidth || 64, th: g.textureheight || 64, bones: [...bones.values()] };
  }

  function loadImage(src) {
    return new Promise((ok, fail) => {
      const img = new Image();
      img.onload = () => ok(img);
      img.onerror = () => fail(new Error("Cannot read this image."));
      img.src = src;
    });
  }

  async function prepare(rec) {
    const img = await loadImage(rec.data);
    const w = img.width, h = img.height;
    if (!rec.geo && !(w >= 64 && w % 64 === 0 && (h === w || h * 2 === w)))
      throw new Error("A skin must be 64×32, 64×64, 128×128 (or a larger multiple).");
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const px = ctx.getImageData(0, 0, w, h).data;
    let geo = rec.geo, slim = false;
    if (!geo) {
      const s = w / 64, legacy = h * 2 === w;
      const alpha = (x, y) => px[(y * s * w + x * s) * 4 + 3];
      slim = rec.arms === "slim" || (rec.arms !== "classic" && !legacy && alpha(54, 20) === 0);
      geo = humanoid(slim, legacy);
      if (legacy) {
        let solid = true;
        for (let y = 0; y < 16; y++) for (let x = 32; x < 64; x++) if (alpha(x, y) < 255) solid = false;
        if (solid) geo.bones[0].cubes.pop();
      }
    }
    return { name: rec.name, record: rec, canvas: c, pixels: px, geo, slim };
  }

  const rad = d => d * Math.PI / 180;
  function rotate(p, pivot, x, y, z) {
    let a = p[0] - pivot[0], b = p[1] - pivot[1], c = p[2] - pivot[2], t, s, k;
    s = Math.sin(x); k = Math.cos(x); t = b * k - c * s; c = b * s + c * k; b = t;
    s = Math.sin(y); k = Math.cos(y); t = a * k + c * s; c = c * k - a * s; a = t;
    s = Math.sin(z); k = Math.cos(z); t = a * k - b * s; b = a * s + b * k; a = t;
    return [a + pivot[0], b + pivot[1], c + pivot[2]];
  }
  const flip = v => [v[0], v[1], -v[2]];
  const turn = (p, pivot, r) => rotate(p, flip(pivot || [0, 0, 0]), rad(r[0]), rad(-r[1]), rad(-r[2]));

  function faces(cube, boneMirror, boneInflate) {
    const [w, h, d] = cube.size, o = cube.origin;
    const i = cube.inflate !== undefined ? cube.inflate : boneInflate || 0;
    const x0 = o[0] - i, x1 = o[0] + w + i, y0 = o[1] - i, y1 = o[1] + h + i;
    const z0 = -(o[2] + d) - i, z1 = -o[2] + i;
    const q = {
      north: [[x0, y1, z1], [x1, y1, z1], [x0, y0, z1]],
      south: [[x1, y1, z0], [x0, y1, z0], [x1, y0, z0]],
      east:  [[x0, y1, z0], [x0, y1, z1], [x0, y0, z0]],
      west:  [[x1, y1, z1], [x1, y1, z0], [x1, y0, z1]],
      up:    [[x0, y1, z0], [x1, y1, z0], [x0, y1, z1]],
      down:  [[x0, y0, z1], [x1, y0, z1], [x0, y0, z0]]
    };
    let uv = cube.uv || [0, 0];
    const mirror = cube.mirror !== undefined ? cube.mirror : boneMirror;
    if (Array.isArray(uv)) {
      const [u, v] = uv, W = Math.floor(w), H = Math.floor(h), D = Math.floor(d);
      const f = (a, b, c, e) => mirror ? { uv: [a + c, b], uv_size: [-c, e] } : { uv: [a, b], uv_size: [c, e] };
      const right = f(u, v + D, D, H), left = f(u + D + W, v + D, D, H);
      uv = { north: f(u + D, v + D, W, H), south: f(u + 2 * D + W, v + D, W, H),
             east: mirror ? left : right, west: mirror ? right : left,
             up: f(u + D, v, W, D), down: f(u + D + W, v, W, D) };
    }
    return Object.keys(q).filter(n => uv[n]).map(n => ({
      p: q[n], uv: uv[n].uv, size: uv[n].uv_size || (n === "up" || n === "down" ? [w, d] : n === "east" || n === "west" ? [d, h] : [w, h])
    }));
  }

  function render(canvas, skin, yaw, pitch, spin = 0) {
    const { geo, pixels, canvas: tex } = skin;
    const W = canvas.width, H = canvas.height, ctx = canvas.getContext("2d");
    const out = ctx.createImageData(W, H), depth = new Float32Array(W * H).fill(-1e9);
    const scale = Math.min(W / 20, H / 36);
    const byName = new Map(geo.bones.map(b => [b.name.toLowerCase(), b]));
    for (const bone of geo.bones) {
      if (bone.neverRender || !bone.cubes) continue;
      const chain = [];
      for (let b = bone; b && !chain.includes(b);) {
        chain.push(b);
        const parent = b.parent || (/^hat$/i.test(b.name) ? "head" : "");
        b = byName.get(parent.toLowerCase());
      }
      for (const cube of bone.cubes) for (const face of faces(cube, bone.mirror, bone.inflate)) {
        const pts = face.p.map(p => {
          if (cube.rotation) p = turn(p, cube.pivot, cube.rotation);
          for (const b of chain) {
            const r = b.rotation || b.bind_pose_rotation;
            if (r) p = turn(p, b.pivot, r);
            if (b.name.toLowerCase() === "head") p = rotate(p, flip(b.pivot || [0, 24, 0]), pitch * 0.8, yaw * 0.65, 0);
          }
          p = rotate(p, [0, 16, 0], 0, yaw * 0.35 + spin, 0);
          p = rotate(p, [0, 16, 0], 0.08, 0, 0);
          return [W / 2 + p[0] * scale, H / 2 - (p[1] - 16) * scale, p[2]];
        });
        const [a, b, c] = pts;
        const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1];
        const det = ux * vy - uy * vx;
        if (Math.abs(det) < 1e-6) continue;
        const xs = [a[0], b[0], c[0], b[0] + vx], ys = [a[1], b[1], c[1], b[1] + vy];
        const nx = (b[1] - a[1]) / scale * (c[2] - a[2]) + (b[2] - a[2]) * (c[1] - a[1]) / -scale;
        const ny = (b[2] - a[2]) * (c[0] - a[0]) / scale - (b[0] - a[0]) / scale * (c[2] - a[2]);
        const nz = det / (scale * scale);
        const shade = 0.7 + 0.3 * Math.abs(nz) / (Math.hypot(nx, ny, nz) || 1);
        const ku = tex.width / geo.tw, kv = tex.height / geo.th;
        for (let y = Math.max(0, Math.floor(Math.min(...ys))); y < Math.min(H, Math.ceil(Math.max(...ys))); y++)
          for (let x = Math.max(0, Math.floor(Math.min(...xs))); x < Math.min(W, Math.ceil(Math.max(...xs))); x++) {
            const dx = x + 0.5 - a[0], dy = y + 0.5 - a[1];
            const s = (dx * vy - dy * vx) / det, t = (dy * ux - dx * uy) / det;
            if (s < 0 || s > 1 || t < 0 || t > 1) continue;
            const z = a[2] + s * (b[2] - a[2]) + t * (c[2] - a[2]), n = y * W + x;
            if (z <= depth[n]) continue;
            const tx = Math.floor((face.uv[0] + face.size[0] * Math.min(s, 0.999)) * ku);
            const ty = Math.floor((face.uv[1] + face.size[1] * Math.min(t, 0.999)) * kv);
            if (tx < 0 || ty < 0 || tx >= tex.width || ty >= tex.height) continue;
            const q = (ty * tex.width + tx) * 4;
            if (!cube.opaque && pixels[q + 3] < 26) continue;
            depth[n] = z;
            for (let k = 0; k < 3; k++) out.data[n * 4 + k] = pixels[q + k] * shade;
            out.data[n * 4 + 3] = 255;
          }
      }
    }
    ctx.putImageData(out, 0, 0);
  }

  let defaultCache = null;
  async function defaultRecord() {
    if (defaultCache) return defaultCache;
    try {
      const r = await fetch(DIR + "default.png");
      if (r.ok) {
        const rec = { name: "Default", data: await dataURL(await r.blob()), arms: "auto" };
        await prepare(rec);
        return (defaultCache = rec);
      }
    } catch (e) {}
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    const fill = (color, x, y, w, h) => { g.fillStyle = color; g.fillRect(x, y, w, h); };
    const skin = "#c99470", hair = "#3d2a1d";
    fill(skin, 0, 0, 32, 16);
    fill(hair, 8, 0, 8, 8); fill(hair, 0, 8, 32, 2); fill(hair, 24, 10, 8, 5);
    fill("#fff", 9, 12, 2, 1); fill("#fff", 13, 12, 2, 1);
    fill("#2f4a7a", 10, 12, 1, 1); fill("#2f4a7a", 13, 12, 1, 1); fill("#8a5a44", 11, 14, 2, 1);
    for (const [x, y] of [[40, 16], [32, 48]]) { fill(skin, x, y, 16, 16); fill("#4c8f5a", x, y, 16, 8); }
    fill("#4c8f5a", 16, 16, 24, 16);
    for (const [x, y] of [[0, 16], [16, 48]]) { fill("#3b4a66", x, y, 16, 16); fill("#54565c", x, y + 13, 16, 3); }
    return (defaultCache = { name: "Default", data: c.toDataURL(), arms: "classic" });
  }

  async function getSkin() {
    try {
      const rec = JSON.parse(localStorage.getItem(KEY));
      if (rec && rec.data && rec.name !== "Ginger cat") return await prepare(rec);
    } catch (e) {}
    return prepare(await defaultRecord());
  }

  async function unzip(file) {
    const buf = await file.arrayBuffer(), v = new DataView(buf), files = [];
    let e = buf.byteLength - 22;
    while (e >= 0 && v.getUint32(e, true) !== 0x06054b50) e--;
    if (e < 0) throw new Error("This archive is damaged.");
    let p = v.getUint32(e + 16, true);
    for (let i = v.getUint16(e + 10, true); i > 0; i--) {
      const method = v.getUint16(p + 10, true), size = v.getUint32(p + 20, true);
      const n = v.getUint16(p + 28, true), local = v.getUint32(p + 42, true);
      const path = new TextDecoder().decode(new Uint8Array(buf, p + 46, n));
      const start = local + 30 + v.getUint16(local + 26, true) + v.getUint16(local + 28, true);
      let blob = new Blob([new Uint8Array(buf, start, size)]);
      if (method === 8) blob = await new Response(blob.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
      if (!path.endsWith("/")) files.push(new File([blob], path.split("/").pop()));
      p += 46 + n + v.getUint16(p + 30, true) + v.getUint16(p + 32, true);
    }
    return files;
  }
  const dataURL = blob => new Promise(ok => {
    const r = new FileReader();
    r.onload = () => ok(r.result.replace(/^data:[^;]*/, "data:image/png"));
    r.readAsDataURL(blob);
  });
  const parseJSON = text => JSON.parse(text.replace(/^\uFEFF/, "").replace(/("(?:\\.|[^"\\])*")|\/\/.*|\/\*[\s\S]*?\*\//g, (m, s) => s || ""));

  async function packRecords(manifest, geometry, getData) {
    const out = [];
    for (const s of manifest.skins) {
      try {
        const slim = /slim/i.test(s.geometry || "");
        const custom = /humanoid\.custom(Slim)?$/.test(s.geometry || "") ? null : findGeometry(geometry, s.geometry);
        out.push({ name: s.localization_name || s.texture, data: await getData(s.texture),
                   arms: slim ? "slim" : s.geometry ? "classic" : "auto", geo: custom || undefined });
      } catch (e) {}
    }
    return out;
  }

  async function fromFiles(list) {
    let files = [];
    for (const f of list) files = files.concat(/\.(mcpack|mcaddon|zip)$/i.test(f.name) ? await unzip(f) : [f]);
    let manifest = null, geometry = {};
    for (const f of files.filter(f => /\.json$/i.test(f.name))) {
      const j = parseJSON(await f.text());
      if (Array.isArray(j.skins)) manifest = j;
      else if (j["minecraft:geometry"] || Object.keys(j).some(k => k.startsWith("geometry."))) Object.assign(geometry, j);
    }
    const pngs = files.filter(f => /\.png$/i.test(f.name));
    if (manifest) return packRecords(manifest, geometry, n => {
      const f = pngs.find(p => p.name === n);
      if (!f) throw new Error("missing");
      return dataURL(f);
    });
    const geo = findGeometry(geometry) || undefined;
    return Promise.all(pngs.map(async f => ({ name: f.name.replace(/\.png$/i, ""), data: await dataURL(f), arms: "auto", geo })));
  }

  async function folderRecords() {
    const get = async n => {
      const r = await fetch(DIR + n);
      if (!r.ok) throw new Error(n);
      return r;
    };
    const png = async n => dataURL(await (await get(n)).blob());
    let names = SKIN_FILES;
    try {
      const j = parseJSON(await (await get("skins.json")).text());
      if (Array.isArray(j)) names = j;
      else {
        let geometry = null;
        try { geometry = parseJSON(await (await get("geometry.json")).text()); } catch (e) {}
        return packRecords(j, geometry, png);
      }
    } catch (e) {
      try {
        const html = await (await get("")).text();
        const found = [...html.matchAll(/href="([^"?]+\.png)"/gi)].map(m => decodeURIComponent(m[1].split("/").pop()));
        if (found.length) names = found;
      } catch (e2) {}
    }
    const out = await Promise.all(names.map(async n => {
      try { return { name: n.replace(/\.png$/i, ""), data: await png(n), arms: "auto" }; } catch (e) { return null; }
    }));
    return out.filter(Boolean);
  }

  window.CatSkins = { getSkin, render, prepare, faces, turn, flip };

  const nick = document.getElementById("nickBox");
  if (!nick) return;

  const style = document.createElement("style");
  style.textContent = `
  #csProfile{position:fixed;right:12px;top:50%;transform:translateY(-50%);width:170px;display:flex;flex-direction:column;align-items:center;gap:8px}
  #csProfile #nickBox{position:static;transform:none}
  #csModel{height:min(260px,48vh);aspect-ratio:3/5;cursor:pointer;image-rendering:pixelated}
  #csDialog{position:fixed;inset:0;z-index:45000;display:none;align-items:center;justify-content:center;background:rgba(0,10,30,.7)}
  #csDialog.open{display:flex}
  #csDialog *{color:#fff}
  #csBox{width:min(760px,calc(100vw - 16px));height:min(520px,calc(100% - 16px));display:flex;flex-direction:column;background:#0b2a4a;border:2px solid deepskyblue;font-family:monospace}
  #csDialog button{position:static;width:auto;height:auto;margin:0;font:14px monospace;cursor:pointer;background:#14446e;border:1px solid deepskyblue}
  #csDialog button:focus-visible{outline:2px solid #fff;outline-offset:-4px}
  #csHead{display:flex;align-items:center;justify-content:space-between;padding:8px 8px 8px 14px;border-bottom:1px solid deepskyblue}
  #csHead h2{margin:0;font-size:18px}
  #csDialog #csClose{width:36px;height:36px;font-size:20px}
  #csBody{flex:1;min-height:0;display:flex}
  #csSide{width:230px;flex:none;display:flex;flex-direction:column;align-items:center;gap:8px;padding:12px;background:#081f38;min-height:0}
  #csPreview{flex:1;min-height:0;width:100%;object-fit:contain;touch-action:none;cursor:grab;image-rendering:pixelated}
  #csName{max-width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:14px}
  #csArms{display:flex;width:100%}
  #csDialog #csArms button{flex:1;height:34px}
  #csDialog #csArms button[aria-pressed=true]{background:deepskyblue;color:#032}
  #csDialog #csArms button:disabled{opacity:.4;cursor:default}
  #csList{flex:1;min-width:0;overflow-y:auto;padding:12px;display:grid;grid-template-columns:repeat(auto-fill,minmax(92px,1fr));grid-auto-rows:146px;gap:10px;align-content:start}
  .csCard{position:relative;min-width:0}
  #csDialog .csPick{width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;padding:6px}
  #csDialog .csPick[aria-pressed=true]{background:#1d6aa5;border:3px solid #fff}
  .csPick canvas{width:66px;height:110px}
  .csPick span{width:100%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:12px}
  .csPick b{font-size:44px;font-weight:normal;line-height:1}
  #csDialog .csDel{position:absolute;top:4px;right:4px;width:26px;height:26px;background:#8c2f36;border-color:#f77}
  #csFoot{display:flex;align-items:center;gap:10px;padding:8px 12px;border-top:1px solid deepskyblue}
  #csMsg{flex:1;text-align:left;font-size:12px}
  #csDialog #csDone{min-width:120px;height:40px;background:#2e8b45;border-color:#8f8}
  @media (max-width:560px){
    #csBody{flex-direction:column}
    #csSide{width:auto;height:45%}
  }
  @media (orientation:portrait) and (max-width:900px){
    #menu{flex-direction:column;gap:6px}
    #csProfile{position:static;transform:none;flex:none}
    #csModel{height:min(150px,20vh)}
    #menu #panel{max-height:calc(100vh - 20vh - 90px)}
  }`;
  document.head.appendChild(style);

  const profile = document.createElement("div");
  profile.id = "csProfile";
  profile.innerHTML = '<canvas id="csModel" width="180" height="300" role="button" tabindex="0" aria-label="Change skin" title="Change skin"></canvas>';
  nick.before(profile);
  profile.appendChild(nick);

  const dialog = document.createElement("div");
  dialog.id = "csDialog";
  dialog.innerHTML = `<div id="csBox" role="dialog" aria-modal="true" aria-label="Skins">
    <div id="csHead"><h2>Skins</h2><button id="csClose" aria-label="Close">×</button></div>
    <div id="csBody">
      <div id="csSide"><canvas id="csPreview" width="240" height="400" title="Drag to rotate"></canvas><div id="csName"></div>
        <div id="csArms"><button data-arms="classic">Classic</button><button data-arms="slim">Slim</button></div></div>
      <div id="csList"></div>
    </div>
    <div id="csFoot"><div id="csMsg" role="status"></div><button id="csDone">Done</button></div>
    <input type="file" id="csFile" multiple accept=".png,.json,.mcpack,.mcaddon,.zip" hidden></div>`;
  document.body.appendChild(dialog);

  const $ = id => document.getElementById(id);
  const LIB = "catcraft_skins";
  let current = null, folder = null, library = [], yaw = 0, pitch = 0, spin = 0.4, dragX = null, queued = false;
  try { library = JSON.parse(localStorage.getItem(LIB)) || []; } catch (e) {}

  const isOpen = () => dialog.classList.contains("open");
  const say = text => { $("csMsg").textContent = text; };
  function store(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); }
    catch (e) { say("Not enough storage: this skin will reset after reload."); }
  }

  function draw() {
    if (queued || !current) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      if ($("menu").classList.contains("hidden")) return;
      if (isOpen()) render($("csPreview"), current, 0, 0, spin);
      else render($("csModel"), current, yaw, pitch);
    });
  }
  addEventListener("pointermove", e => {
    if (isOpen()) {
      if (dragX === null) return;
      spin += (e.clientX - dragX) / 60;
      dragX = e.clientX;
    } else {
      const r = $("csModel").getBoundingClientRect();
      yaw = Math.atan((e.clientX - r.left - r.width / 2) / 200);
      pitch = Math.atan((e.clientY - r.top - r.height * 0.22) / 250);
    }
    draw();
  });
  $("csPreview").onpointerdown = e => { dragX = e.clientX; };
  addEventListener("pointerup", () => { dragX = null; });
  addEventListener("pointercancel", () => { dragX = null; });

  function refresh() {
    $("csName").textContent = current.name;
    for (const b of $("csArms").children) {
      b.disabled = !!current.record.geo;
      b.setAttribute("aria-pressed", !current.record.geo && (b.dataset.arms === "slim") === current.slim);
    }
    for (const b of $("csList").querySelectorAll(".csPick[data-skin]"))
      b.setAttribute("aria-pressed", b.dataset.skin === current.record.data);
    draw();
  }

  async function select(rec) {
    try { current = await prepare(rec); } catch (e) { say(e.message); return; }
    say("");
    store(KEY, rec);
    refresh();
  }

  function card(label) {
    const wrap = document.createElement("div"), b = document.createElement("button"), span = document.createElement("span");
    wrap.className = "csCard";
    b.className = "csPick";
    b.title = span.textContent = label;
    b.appendChild(span);
    wrap.appendChild(b);
    $("csList").appendChild(wrap);
    return b;
  }

  async function fillList() {
    const base = await defaultRecord();
    $("csList").textContent = "";
    const add = card("Add skin");
    add.insertAdjacentHTML("afterbegin", "<b>+</b>");
    add.onclick = () => { $("csFile").value = ""; $("csFile").click(); };
    const own = new Set(library.map(r => r.data));
    const rest = (folder || []).filter(r => !/^default$/i.test(r.name) && !own.has(r.data));
    for (const rec of [base, ...library, ...rest]) {
      let skin;
      try { skin = await prepare(rec); } catch (e) { continue; }
      const b = card(rec.name), c = document.createElement("canvas");
      c.width = 132; c.height = 220;
      render(c, skin, 0, 0, 0.4);
      b.prepend(c);
      b.dataset.skin = rec.data;
      b.onclick = () => select(Object.assign({}, rec));
      if (!own.has(rec.data)) continue;
      const del = document.createElement("button");
      del.className = "csDel";
      del.textContent = "×";
      del.setAttribute("aria-label", "Delete " + rec.name);
      del.onclick = async () => {
        library = library.filter(r => r.data !== rec.data);
        store(LIB, library);
        if (current.record.data === rec.data) await select(Object.assign({}, base));
        fillList();
      };
      b.parentNode.appendChild(del);
    }
    refresh();
  }

  async function open() {
    dialog.classList.add("open");
    say("");
    spin = 0.4;
    await fillList();
    if (!folder) { folder = await folderRecords(); await fillList(); }
  }
  function close() { dialog.classList.remove("open"); draw(); $("csModel").focus(); }

  $("csModel").onclick = open;
  $("csModel").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } };
  $("csDone").onclick = $("csClose").onclick = close;
  addEventListener("keydown", e => { if (e.key === "Escape" && isOpen()) close(); });
  for (const b of $("csArms").children) b.onclick = () => {
    const rec = Object.assign({}, current.record, { arms: b.dataset.arms });
    const own = library.findIndex(r => r.data === rec.data);
    if (own >= 0) { library[own] = rec; store(LIB, library); }
    select(rec);
  };
  $("csFile").onchange = async () => {
    try {
      const recs = await fromFiles($("csFile").files);
      if (!recs.length) throw new Error("No skins found. Choose a PNG or a skin pack (.mcpack).");
      await prepare(recs[0]);
      const added = new Set(recs.map(r => r.data));
      library = recs.concat(library.filter(r => !added.has(r.data)));
      await select(Object.assign({}, recs[0]));
      store(LIB, library);
      await fillList();
    } catch (e) { say(e.message); }
  };
  new MutationObserver(draw).observe($("menu"), { attributes: true });
  addEventListener("resize", draw);

  getSkin().then(async s => {
    current = s;
    draw();
    const base = await defaultRecord();
    if (s.record.data !== base.data && !library.some(r => r.data === s.record.data)) {
      library.unshift(s.record);
      store(LIB, library);
    }
  });
})();
