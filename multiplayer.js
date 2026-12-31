(function () {
  "use strict";
  const params = new URLSearchParams(location.search);
  const joinId = params.get("join");
  const nick = params.get("playerN") || "Player";

  // Заглушка для гостя: висит, пока хост не прислал мир.
  const netScreen = joinId ? makeNetScreen() : null;
  function makeNetScreen() {
    const el = document.createElement("div");
    el.id = "netScreen";
    el.setAttribute("role", "status");
    el.style.cssText = 'position:fixed;inset:0;z-index:99998;display:flex;align-items:center;justify-content:center;padding:10px;font-family:monospace;background:#87ceeb url("wallpaper-winter.jpg") center/cover;';
    el.innerHTML = '<div style="width:min(420px,100%);max-height:100%;overflow:auto;display:flex;flex-direction:column;align-items:center;gap:16px;padding:24px 16px;background:rgba(0,50,100,.75);border:1.5px solid deepskyblue;backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px)">' +
      '<div style="color:#dff7ff;font:bold 42px \'Times New Roman\';letter-spacing:8px">CATCRAFT</div>' +
      '<div style="color:#dff7ff;font-size:15px;max-width:320px"></div>' +
      '<div style="color:#dff7ff;font-size:18px">=^•~•^=</div>' +
      '<button style="color:#dff7ff;position:static;width:auto;height:auto;min-width:180px;padding:12px 20px;font:16px monospace;cursor:pointer">Exit to menu</button></div>';
    el.querySelector("button").onclick = () => parent.postMessage({type:"catcraft-exit"}, "*");
    el.firstChild.children[2].animate([{opacity:1}, {opacity:.25}, {opacity:1}], {duration:1600, iterations:Infinity});
    document.body.appendChild(el);
    return el;
  }
  let netTimer = 0;
  function netStatus(text, failed) {
    if (!netScreen || !netScreen.isConnected) return;
    netScreen.firstChild.children[1].textContent = text;
    if (failed) {
      clearTimeout(netTimer);
      netScreen.firstChild.children[2].style.display = "none";
    }
  }
  function netDone() {
    clearTimeout(netTimer);
    if (netScreen) netScreen.remove();
  }
  netStatus("Connecting to server...");

  if (!window.Peer) {
    netStatus("Multiplayer library could not load. Check your internet connection.", true);
    return;
  }
  if (netScreen) netTimer = setTimeout(() => netStatus("This is taking longer than usual. You can keep waiting or exit."), 20000);

  let peer = null, hostConn = null;
  const isHost = !joinId;
  const connections = new Set();
  const remotePlayers = new Map();

  const sceneRef = () => typeof scene !== "undefined" ? scene : null;
  const lambert = color => new THREE.MeshLambertMaterial({color});
  function faceTexture(rows, colors) {
    const c = document.createElement("canvas"); c.width = c.height = 8;
    const g = c.getContext("2d");
    rows.forEach((row, y) => [...row].forEach((ch, x) => { g.fillStyle = colors[ch]; g.fillRect(x, y, 1, 1); }));
    const t = new THREE.CanvasTexture(c);
    t.magFilter = t.minFilter = THREE.NearestFilter;
    return new THREE.MeshLambertMaterial({map:t});
  }
  function makeAvatar(name) {
    const group = new THREE.Group(), u = 1.8 / 32;
    let hash = 0; for (const ch of String(name)) hash = (hash * 31 + ch.charCodeAt(0)) % 360;
    const shirt = new THREE.Color().setHSL(hash / 360, .65, .45).getHex();
    const skin = lambert(0xc68e6a), hair = lambert(0x3b2414), cloth = lambert(shirt), pants = lambert(0x3b3f9e), shoes = lambert(0x555555);
    const box = (parent, w, h, d, mat, x, y, z) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(w*u, h*u, d*u), mat);
      mesh.position.set(x*u, y*u, z*u); mesh.raycast = () => {}; parent.add(mesh); return mesh;
    };
    const pivot = (x, y) => { const p = new THREE.Group(); p.position.set(x*u, y*u, 0); group.add(p); return p; };
    box(group, 8, 12, 4, cloth, 0, 18, 0);
    const head = pivot(0, 24);
    const face = faceTexture(["hhhhhhhh","hhhhhhhh","hssssssh","ssssssss","swbssbws","sssnnsss","ssmssmss","ssmmmmss"],
      {h:"#3b2414", s:"#c68e6a", w:"#ffffff", b:"#41328f", n:"#8a5a44", m:"#5a3525"});
    box(head, 8, 8, 8, [hair, hair, hair, skin, hair, face], 0, 4, 0); // лицо на стороне -Z
    const limbs = [];
    for (const side of [-1, 1]) {
      const arm = pivot(side*6, 23);
      box(arm, 4, 5, 4, cloth, 0, -1.5, 0); box(arm, 4, 7, 4, skin, 0, -7.5, 0);
      const leg = pivot(side*2, 12);
      box(leg, 4, 10, 4, pants, 0, -5, 0); box(leg, 4, 2, 4, shoes, 0, -11, 0);
      limbs.push({part:arm, dir:side}, {part:leg, dir:-side});
    }
    group.userData = {head, limbs, phase:0, swing:0};
    const canvas = document.createElement("canvas");
    canvas.width = 256; canvas.height = 64;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "rgba(0,20,50,.8)"; ctx.fillRect(0,0,256,64);
    ctx.fillStyle = "#fff"; ctx.font = "28px monospace"; ctx.textAlign = "center";
    ctx.fillText(String(name).slice(0,16),128,42);
    const tex = new THREE.CanvasTexture(canvas);
    const label = new THREE.Sprite(new THREE.SpriteMaterial({map:tex, transparent:true}));
    label.scale.set(2,.5,1); label.position.y=2.15; group.add(label);
    return group;
  }

  window.catcraftIsClient = !isHost;
  const synced = new WeakSet(); // клиенты, уже получившие снимок мира
  let joined = isHost, pending = [], lastState = "", lastMobs = "";

  function deliver(c, data) {
    if (!c || !c.open) return;
    const lossy = data.type === "state" || data.type === "mobs";
    if (lossy && c.dataChannel && c.dataChannel.bufferedAmount > 256 * 1024) return;
    try {
      c.send(data.type === "changes" ? {type:"changes", json:JSON.stringify(data.data)} : data);
      return true;
    } catch (err) {
      console.error("Multiplayer send:", err);
      if (data.type === "changes" && typeof window.chatPrint === "function") window.chatPrint("World sync error: " + err.message);
    }
  }
  const skins = new Map();
  let mySkin = null;
  const mySkinReady = window.CatSkins
    ? window.CatSkins.getSkin().then(s => { mySkin = {data:s.record.data, arms:s.record.arms, geo:s.record.geo}; }).catch(() => {})
    : Promise.resolve();

  async function wearSkin(avatar, rec) {
    const {faces, turn, flip, prepare} = window.CatSkins;
    const skin = await prepare(rec), {geo} = skin;
    const tex = new THREE.CanvasTexture(skin.canvas);
    tex.magFilter = tex.minFilter = THREE.NearestFilter;
    const solid = new THREE.MeshLambertMaterial({map:tex, side:THREE.DoubleSide});
    const layer = new THREE.MeshLambertMaterial({map:tex, side:THREE.DoubleSide, alphaTest:.1});
    const unit = 1.8 / 32, root = new THREE.Group(), pivots = {}, parts = new Map();
    root.rotation.y = Math.PI;
    root.scale.set(unit, unit, unit);
    const byName = new Map(geo.bones.map(b => [b.name.toLowerCase(), b]));
    const moving = ["head","rightarm","leftarm","rightleg","leftleg"];
    for (const bone of geo.bones) {
      if (bone.neverRender || !bone.cubes) continue;
      const chain = [];
      for (let b = bone; b && !chain.includes(b);) {
        chain.push(b);
        b = byName.get(String(b.parent || (/^hat$/i.test(b.name) ? "head" : "")).toLowerCase());
      }
      const owner = chain.find(b => moving.includes(b.name.toLowerCase()));
      const name = owner ? owner.name.toLowerCase() : "body";
      if (!pivots[name]) {
        const p = new THREE.Group(), at = owner ? flip(owner.pivot || [0,0,0]) : [0,0,0];
        p.position.set(at[0], at[1], at[2]); root.add(p); pivots[name] = p;
      }
      const at = pivots[name].position;
      for (const cube of bone.cubes) for (const face of faces(cube, bone.mirror, bone.inflate)) {
        const corners = face.p.map(p => {
          if (cube.rotation) p = turn(p, cube.pivot, cube.rotation);
          for (const b of chain) { const r = b.rotation || b.bind_pose_rotation; if (r) p = turn(p, b.pivot, r); }
          return [p[0]-at.x, p[1]-at.y, p[2]-at.z];
        });
        const [tl, tr, bl] = corners, br = tr.map((v, i) => v + bl[i] - tl[i]);
        const u0 = face.uv[0]/geo.tw, u1 = (face.uv[0]+face.size[0])/geo.tw;
        const v0 = 1 - face.uv[1]/geo.th, v1 = 1 - (face.uv[1]+face.size[1])/geo.th;
        const key = name + (cube.opaque ? "|s" : "|l");
        const part = parts.get(key) || parts.set(key, {name, mat:cube.opaque ? solid : layer, pos:[], uv:[]}).get(key);
        part.pos.push(...tl, ...bl, ...tr, ...tr, ...bl, ...br);
        part.uv.push(u0,v0, u0,v1, u1,v0, u1,v0, u0,v1, u1,v1);
      }
    }
    for (const part of parts.values()) {
      const g = new THREE.BufferGeometry(), set = (g.setAttribute || g.addAttribute).bind(g);
      set("position", new THREE.BufferAttribute(new Float32Array(part.pos), 3));
      set("uv", new THREE.BufferAttribute(new Float32Array(part.uv), 2));
      g.computeVertexNormals();
      const mesh = new THREE.Mesh(g, part.mat);
      mesh.raycast = () => {};
      pivots[part.name].add(mesh);
    }
    for (const child of avatar.children.slice()) if (child.type !== "Sprite") avatar.remove(child);
    avatar.add(root);
    const a = avatar.userData;
    a.head = pivots.head || new THREE.Group();
    a.headSign = -1;
    a.limbs = [["rightarm",1],["leftarm",-1],["rightleg",-1],["leftleg",1]]
      .filter(([n]) => pivots[n]).map(([n, dir]) => ({part:pivots[n], dir}));
  }
  function dress(id) {
    const p = remotePlayers.get(id), rec = skins.get(id);
    if (p && rec && window.CatSkins) wearSkin(p.mesh, rec).catch(err => console.warn("Skin:", err));
  }

  function send(data, except) { for (const c of connections) if (c !== except) deliver(c, data); }
  function sendToHost(data) { deliver(hostConn, data); }
  function sendWorld(data) {
    if (!isHost) return sendToHost({type:"changes", data});
    for (const c of connections) if (synced.has(c)) deliver(c, {type:"changes", data});
  }
  function flush() {
    if (!joined || !window.catcraftWorldLoaded) return;
    const data = window.catcraftCollectChanges();
    if (data) sendWorld(data);
  }
  let reloading = false;
  let inventoryKey = null;
  const inventory = () => [hotbarItems, hotbarCounts, storageItems, storageCounts];
  function restoreInventory(key) {
    inventoryKey = key;
    try {
      const saved = JSON.parse(localStorage.getItem(key));
      if (!saved) return;
      const items = Array.isArray(saved) ? saved : saved.items; // старый формат — только инвентарь
      inventory().forEach((list, i) => list.splice(0, Infinity, ...items[i]));
      if (saved.pos) {
        const [x, y, z, savedYaw, savedPitch] = saved.pos;
        camera.position.set(x, y, z);
        yaw = savedYaw; pitch = savedPitch;
        resetFall();
      }
      selectedItem = hotbarItems[selectedSlot] || "";
      renderHotbar();
    } catch (err) { console.warn("Inventory:", err); }
  }
  function saveInventory() {
    if (!inventoryKey) return;
    try { const p = camera.position;
      localStorage.setItem(inventoryKey, JSON.stringify({items:inventory(), pos:[p.x, p.y, p.z, yaw, pitch]})); } catch (_) {}
  }
  window.addEventListener("pagehide", saveInventory);
  setInterval(saveInventory, 1000);

  function applyFromHost(data) {
    if (reloading) return;
    if (data.full && data.seed !== seed) {
      reloading = true; joined = false;
      const url = new URL(location.href);
      url.searchParams.set("seed", data.seed); url.searchParams.set("mode", data.env[0]);
      parent.postMessage({type:"catcraft-seed", seed:data.seed}, "*");
      location.replace(url.href);
      return;
    }
    window.catcraftApplyChanges(data);
    if (data.full) { if (!inventoryKey) restoreInventory("catcraft-inv:" + data.worldId + ":" + data.seed); joined = true; netDone(); if (typeof window.chatPrint === "function") window.chatPrint("World synchronized with host."); }
  }
  window.addEventListener("catcraft-world-loaded", () => { pending.splice(0).forEach(applyFromHost); });
  window.catcraftMobHit = id => { if (!isHost) sendToHost({type:"mob-hit", id}); };

  function removePlayer(id) {
    const p = remotePlayers.get(id);
    if (p && p.mesh.parent) p.mesh.parent.remove(p.mesh);
    remotePlayers.delete(id);
  }

  function handleData(conn, data) {
    if (!data || typeof data !== "object") return;
    if (data.type === "changes") {
      try { data = {type:"changes", data:JSON.parse(data.json)}; } catch (_) { return; }
    }
    if (data.type === "changes" || data.type === "mobs") {
      if (!isHost) {
        if (conn !== hostConn) return;
        if (!window.catcraftWorldLoaded) { pending.push(data.data); return; }
        flush(); // сначала отправляем своё, чтобы его не затёрло
        applyFromHost(data.data);
      } else if (data.type === "changes" && synced.has(conn) && window.catcraftWorldLoaded) {
        flush();
        window.catcraftApplyChanges(data.data);
        sendWorld(data.data);
      }
      return;
    }
    if (data.type === "mob-hit") { if (isHost && synced.has(conn)) window.catcraftHitMob(data.id); return; }
    if (data.type === "left") { if (!isHost) { removePlayer(data.peerId); skins.delete(data.peerId); } return; }
    if (data.type === "skin") {
      const id = isHost ? conn.peer : (data.peerId || conn.peer);
      if (!data.rec || !String(data.rec.data).startsWith("data:image/")) return;
      skins.set(id, data.rec); dress(id);
      if (isHost) send({type:"skin", peerId:id, rec:data.rec}, conn);
      return;
    }
    if (data.type === "state") {
      if (isHost) send({...data, peerId:conn.peer}, conn);
      const remoteId = data.peerId || conn.peer;
      let p = remotePlayers.get(remoteId);
      if (!p) {
        const scene = sceneRef(); if (!scene) return;
        p = {mesh:makeAvatar(data.name || "Player")};
        scene.add(p.mesh); remotePlayers.set(remoteId,p);
        dress(remoteId);
      }
      p.mesh.position.set(Number(data.x)||0, Number(data.y)||0, Number(data.z)||0);
      p.mesh.rotation.y = THREE.MathUtils.degToRad(Number(data.yaw)||0); // yaw в игре в градусах
      p.mesh.userData.head.rotation.x = (p.mesh.userData.headSign || 1) * THREE.MathUtils.degToRad(Number(data.pitch)||0);
      return;
    }
    if (data.type === "chat") {
      if (typeof window.chatPrint === "function") window.chatPrint((data.name || "Player") + ": " + String(data.text || "").slice(0,180));
      if (isHost) send(data, conn);
    }
  }

  function addConnection(conn) {
    if (connections.has(conn)) return;
    connections.add(conn);
    conn.on("data", data => handleData(conn, data));
    conn.on("close", () => {
      connections.delete(conn);
      removePlayer(conn.peer);
      skins.delete(conn.peer);
      if (isHost) send({type:"left", peerId:conn.peer});
    });
    conn.on("error", () => {});
    conn.on("open", () => {
      lastState = "";
      mySkinReady.then(() => {
        if (mySkin) deliver(conn, {type:"skin", rec:mySkin});
        if (isHost) for (const [id, rec] of skins) if (id !== conn.peer) deliver(conn, {type:"skin", peerId:id, rec});
      });
      if (!isHost) return;
      const sendInitial = () => {
        if (!conn.open) return;
        flush();
        if (deliver(conn, {type:"changes", data:window.catcraftExportFull()})) synced.add(conn);
      };
      if (window.catcraftWorldLoaded) sendInitial();
      else window.addEventListener("catcraft-world-loaded", sendInitial, {once:true});
    });
  }

  peer = new Peer(undefined, {debug:0});
  peer.on("open", id => {
    window.catcraftPeerId = id;
    if (isHost) {
      if (typeof window.chatPrint === "function") window.chatPrint("Multiplayer ready. Press Invite to share your link.");
    } else {
      netStatus("Looking for the host...");
      hostConn = peer.connect(joinId, {reliable:true});
      addConnection(hostConn);
      hostConn.on("open", () => {
        netStatus("Connected. Loading the host's world...");
        if (typeof window.chatPrint === "function") window.chatPrint("Connected. Waiting for host world...");
      });
      hostConn.on("close", () => netStatus("The host closed the connection.", true));
      hostConn.on("error", () => {
        netStatus("Could not connect to host.", true);
        if (typeof window.chatPrint === "function") window.chatPrint("Could not connect to host.");
      });
    }
  });
  peer.on("connection", conn => { if (isHost) addConnection(conn); });
  peer.on("error", err => {
    netStatus(err.type === "peer-unavailable" ? "Host not found. Ask your friend for a new invite link." : "Could not connect: " + (err.type || "connection error"), true);
    if (typeof window.chatPrint === "function") window.chatPrint("Multiplayer: " + (err.type || "connection error"));
  });

  window.catcraftInvite = function () {
    if (!isHost || !window.catcraftPeerId) {
      if (typeof window.chatPrint === "function") window.chatPrint("Only the world host can create an invite.");
      return;
    }
    parent.postMessage({type:"catcraft-invite", peerId:window.catcraftPeerId}, "*");
  };

  // Шаги: руки и ноги качаются, пока фигурка движется.
  let lastFrame = performance.now();
  (function animate(now) {
    const dt = Math.min(.1, Math.max(0, (now - lastFrame) / 1000)); lastFrame = now;
    for (const {mesh} of remotePlayers.values()) {
      const a = mesh.userData, moved = a.last ? Math.hypot(mesh.position.x - a.last.x, mesh.position.z - a.last.z) : 0;
      a.last = {x:mesh.position.x, z:mesh.position.z};
      if (moved > 0) a.movedAt = now;
      a.swing += ((now - a.movedAt < 120 ? .7 : 0) - a.swing) * Math.min(1, dt * 10);
      a.phase += dt * 9;
      for (const {part, dir} of a.limbs) part.rotation.x = Math.sin(a.phase) * a.swing * dir;
    }
    requestAnimationFrame(animate);
  })(lastFrame);

  let tick = 0;
  setInterval(() => {
    if (!peer || !peer.open) return;
    tick++;
    if (typeof camera !== "undefined" && typeof yaw !== "undefined") {
      const pos = camera.position;
      const packet = {type:"state", name:nick, x:pos.x, y:pos.y-1.6, z:pos.z, yaw:Number(yaw)||0, pitch:Number(pitch)||0};
      const json = JSON.stringify(packet);
      if (json !== lastState) { lastState = json; if (isHost) send(packet); else sendToHost(packet); }
    }
    flush();
    if (!isHost || !window.catcraftWorldLoaded || !connections.size) return;
    if (tick % 2 === 0) {
      const mobs = window.catcraftExportMobs(), json = JSON.stringify(mobs);
      if (json !== lastMobs || tick % 20 === 0) { lastMobs = json; for (const c of connections) if (synced.has(c)) deliver(c, {type:"mobs", data:{mobs}}); }
    }
    if (tick % 20 === 0) sendWorld({clock:window.catcraftClock()});
  }, 50);

  const input = document.getElementById("chatInput");
  if (input) input.addEventListener("keydown", ev => {
    if (ev.key === "Enter" && input.value.trim() && input.value[0] !== "/") {
      const packet = {type:"chat", name:nick, text:input.value.trim().slice(0,180)};
      if (isHost) send(packet); else sendToHost(packet);
    }
  });
  window.addEventListener("beforeunload", () => { try { peer && peer.destroy(); } catch (_) {} });
})();
