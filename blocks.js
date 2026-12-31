const Blocks = (() => {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", "blocks.json", false);
  xhr.send();
  if (xhr.status !== 200) throw new Error("blocks.json failed: " + xhr.status);
  const { geometries, blocks: defs } = JSON.parse(xhr.responseText);
  const entries = Object.entries(defs);
  const DIRS = ["px", "nx", "pz", "nz"];

  const stairsName = (base, dir) => (base === "planks" ? "stairs_" : "stairs_" + base + "_") + dir;
  const hasVariants = (def) => ["stairs", "door", "window", "bed", "slab"].includes(def?.model);
  const variants = new Map();
  for (const [id, d] of entries) {
    if (!hasVariants(d)) continue;
    for (const dir of DIRS) {
      if (d.model === "stairs") variants.set(stairsName(d.base, dir), { item: id, dir });
      else if (d.model === "slab") for (const half of ["bottom", "top"]) variants.set(`${id}_${half}`, { item: id, half });
      else if (d.model === "window") variants.set(`${id}_${dir}`, { item: id, dir, half: "full" });
      else if (d.model === "bed") for (const half of ["foot", "head"]) variants.set(`${id}_${dir}_${half}`, { item: id, dir, half });
      else for (const open of [false, true]) for (const half of ["bottom", "top"]) {
        variants.set(`${id}_${dir}_${open ? "open" : "closed"}_${half}`, { item: id, dir, open, half });
      }
    }
  }

  const itemOf = (type) => (variants.has(type) ? variants.get(type).item : type);
  const get = (type) => defs[itemOf(type)];
  const variant = (type) => variants.get(type);
  const isThin = (type) => !!variants.get(type)?.half;

  function rotate([x0, y0, z0, x1, y1, z1], dir, open) {
    if (open) [x0, z0, x1, z1] = [z0, x0, z1, x1];
    if (dir === "nz") [z0, z1] = [1 - z1, 1 - z0];
    if (dir === "px") [x0, z0, x1, z1] = [z0, x0, z1, x1];
    if (dir === "nx") [x0, z0, x1, z1] = [1 - z1, x0, 1 - z0, x1];
    return [x0, y0, z0, x1, y1, z1];
  }
  const cache = new Map();
  function parts(type) {
    if (!cache.has(type)) {
      const v = variants.get(type), def = defs[v.item];
      cache.set(type, geometries[def.model][v.half].map((part) => ({
        block: def[part.material],
        boxes: part.boxes.map((box) => rotate(box, v.dir, v.open))
      })));
    }
    return cache.get(type);
  }

  const actions = {
    openChest(x, y, z) { openChest(x, y, z); playClickSound(); },
    openCrafting() { openCrafting(); playClickSound(); },
    harvestBush(x, y, z) { harvestBush(x, y, z); },
    toggleDoor(x, y, z) { toggleDoor(x, y, z); },
    sleep(x, y, z) { sleepInBed(x, y, z); }
  };

  const icons = {
    bed(g, draw) {
      g.beginPath(); g.rect(1, 6, 14, 5); g.clip(); draw(); g.restore();
      g.fillStyle = "#8a6236"; g.fillRect(1, 11, 14, 2); g.fillRect(1, 13, 2, 2); g.fillRect(13, 13, 2, 2);
    },
    door(g, draw) {
      g.beginPath(); g.rect(4, 1, 8, 14); g.clip(); draw(); g.restore();
      g.fillStyle = "rgba(170,215,255,0.8)"; g.fillRect(5, 3, 2, 3); g.fillRect(9, 3, 2, 3);
      g.fillStyle = "#555"; g.fillRect(10, 9, 1, 2);
    },
    window(g, draw, def) {
      g.beginPath(); g.rect(1, 1, 14, 14); g.clip(); draw(); g.restore();
      g.clearRect(3, 3, 4, 10); g.clearRect(9, 3, 4, 10);
      g.fillStyle = def.pane === "ice" ? "rgba(130,185,255,0.9)" : "rgba(190,230,255,0.45)";
      g.fillRect(3, 3, 4, 10); g.fillRect(9, 3, 4, 10);
    },
    table(g, draw) {
      g.beginPath(); g.rect(1, 4, 14, 3); g.rect(2, 7, 2, 8); g.rect(12, 7, 2, 8); g.clip();
      draw(); g.restore();
      g.fillStyle = "rgba(0,0,0,0.3)";
      g.fillRect(2, 7, 2, 8); g.fillRect(12, 7, 2, 8); g.fillRect(1, 6, 14, 1);
      g.fillStyle = "rgba(255,255,255,0.18)";
      g.fillRect(1, 4, 14, 1);
    },
    slab(g, draw, def) {
      g.beginPath(); g.rect(1, 8, 14, 7); g.clip();
      if (def.base === "glass") { g.fillStyle = "rgba(170,215,255,0.35)"; g.fillRect(0, 0, 16, 16); }
      draw(); g.restore();
      g.fillStyle = "rgba(0,0,0,0.22)"; g.fillRect(1, 13, 14, 2);
      g.fillStyle = "rgba(255,255,255,0.18)"; g.fillRect(1, 8, 14, 1);
    },
    stairs(g, draw, def) {
      g.beginPath(); g.rect(1, 8, 14, 7); g.rect(8, 2, 7, 6); g.clip();
      if (def.base === "glass") { g.fillStyle = "rgba(170,215,255,0.35)"; g.fillRect(0, 0, 16, 16); }
      draw(); g.restore();
      g.fillStyle = "rgba(0,0,0,0.22)"; g.fillRect(1, 13, 14, 2);
      g.fillStyle = "rgba(255,255,255,0.18)"; g.fillRect(1, 8, 7, 1); g.fillRect(8, 2, 7, 1);
    }
  };

  function buildIcons(textureMap, onReady) {
    for (const [id, def] of entries) {
      if (!def.icon) continue;
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = 16; c.height = 16;
        const g = c.getContext("2d");
        g.imageSmoothingEnabled = false;
        g.save();
        icons[def.icon](g, () => g.drawImage(img, 0, 0, 16, 16), def);
        textureMap[id] = c.toDataURL("image/png");
        onReady();
      };
      img.src = def.textures.all || def.textures.top;
    }
  }

  const textureMap = {};
  for (const [id, d] of entries) {
    if (d.inventory !== false) textureMap[id] = d.textures.all || d.textures.side;
  }

  return {
    geometries, entries, get, itemOf, variant, isThin, hasVariants, parts, stairsName, actions, buildIcons, textureMap,
    geometry: (type) => geometries[get(type)?.model],
    stairsDir: (type) => variants.get(type).dir,
    isStairs: (type) => get(type)?.model === "stairs" && variants.has(type),
    inventory: entries.filter(([, d]) => d.inventory !== false).map(([id]) => id),
    worldTypes: entries.filter(([, d]) => d.model && !hasVariants(d)).map(([id]) => id).concat([...variants.keys()]),
    recipes: entries.flatMap(([id, d]) => (d.recipes || []).map((pattern) => ({ result: id, pattern, count: d.craftCount || 1 })))
  };
})();
