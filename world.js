const _worldParams = new URLSearchParams(location.search);
const worldId = _worldParams.get("world") || "default";
const _seedParam = Number(_worldParams.get("seed"));
const seed = Number.isFinite(_seedParam) && _worldParams.get("seed") !== null ? _seedParam : 67;
const saveKey = worldId === "default" ? "autosave" : "autosave:" + worldId;
const playerNick = _worldParams.get("playerN") || "Player";

const GAME_MODES = ["survival", "creative"];
let gameMode = _worldParams.get("mode") === "creative" ? "creative" : "survival";
const CREATIVE_BREAK_TIME = 0.1;
const MAX_STACK = 32;
function isSurvival() { return gameMode === "survival"; }
function maxStackFor(item) { return Blocks.get(item)?.maxStack ?? MAX_STACK; }

const BUSH_FULL = "blueberry_bush";
const BUSH_EMPTY = "blueberry_bush_empty";
const BERRY_GROW_SECONDS = 120;
const bushRipeAt = new Map();
const SAPLING_GROW_SECONDS = 120;
const saplingGrowAt = new Map();
let saplingClock = 0;
let saplingCheckTimer = 0;
let berryClock = 0;
let berryCheckTimer = 0;

function rand(x, z) {
  const s = Math.sin(x * 374761 + z * 668265 + seed) * 43758.5453;
  return s - Math.floor(s);
}

function blockKey(x, y, z) {
  return `${x},${y},${z}`;
}

const MICROBRAIN_LEARNING_RATE = 0.06;
const MICROBRAIN_UPDATE_INTERVAL = 4.5;
const MICROBRAIN_WEIGHT_CLAMP = 3;

function mulberry32(seedVal) {
  let a = seedVal >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class MicroBrain {
  constructor(inputSize, hiddenSize, outputSize, rngSeed) {
    this.inputSize = inputSize;
    this.hiddenSize = hiddenSize;
    this.outputSize = outputSize;
    const rng = mulberry32(rngSeed);

    this.w1 = new Float32Array(inputSize * hiddenSize);
    this.b1 = new Float32Array(hiddenSize);
    this.w2 = new Float32Array(hiddenSize * outputSize);
    this.b2 = new Float32Array(outputSize);

    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng() * 2 - 1) * 0.6;
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng() * 2 - 1) * 0.6;

    this.avgReward = 0;
    this.updateTimer = MICROBRAIN_UPDATE_INTERVAL;

    this._expInputs = [];
    this._expActions = [];
    this._expRewards = [];
    this._hiddenBuffer = new Float32Array(hiddenSize);
    this._logitsBuffer = new Float32Array(outputSize);
    this._probsBuffer = new Float32Array(outputSize);
    this._gradLogitsBuffer = new Float32Array(outputSize);
    this._gradHiddenBuffer = new Float32Array(hiddenSize);
    this._forwardResult = {
      hidden: this._hiddenBuffer,
      logits: this._logitsBuffer,
      probs: this._probsBuffer
    };
  }

  forward(input) {
    const hidden = this._hiddenBuffer;
    const logits = this._logitsBuffer;
    const probs = this._probsBuffer;
    for (let h = 0; h < this.hiddenSize; h++) {
      let sum = this.b1[h];
      for (let i = 0; i < this.inputSize; i++) {
        sum += input[i] * this.w1[i * this.hiddenSize + h];
      }
      hidden[h] = Math.tanh(sum);
    }

    for (let o = 0; o < this.outputSize; o++) {
      let sum = this.b2[o];
      for (let h = 0; h < this.hiddenSize; h++) {
        sum += hidden[h] * this.w2[h * this.outputSize + o];
      }
      logits[o] = sum;
    }

    let maxLogit = -Infinity;
    for (let o = 0; o < this.outputSize; o++) if (logits[o] > maxLogit) maxLogit = logits[o];
    let expSum = 0;
    for (let o = 0; o < this.outputSize; o++) {
      probs[o] = Math.exp(logits[o] - maxLogit);
      expSum += probs[o];
    }
    for (let o = 0; o < this.outputSize; o++) probs[o] /= expSum || 1;

    return this._forwardResult;
  }

  act(input, randFn) {
    const { probs } = this.forward(input);
    const r = randFn();
    let acc = 0;
    for (let o = 0; o < this.outputSize; o++) {
      acc += probs[o];
      if (r <= acc) return o;
    }
    return this.outputSize - 1;
  }

  recordExperience(input, action, reward) {
    this._expInputs.push(input);
    this._expActions.push(action);
    this._expRewards.push(reward);
    if (this._expInputs.length > 64) {
      this._expInputs.splice(0, this._expInputs.length - 64);
      this._expActions.splice(0, this._expActions.length - 64);
      this._expRewards.splice(0, this._expRewards.length - 64);
    }
  }

  maybeTrain(dtSeconds) {
    this.updateTimer -= dtSeconds;
    if (this.updateTimer > 0) return false;
    this.updateTimer = MICROBRAIN_UPDATE_INTERVAL;

    if (this._expInputs.length === 0) return false;

    for (let n = 0; n < this._expInputs.length; n++) {
      const input = this._expInputs[n];
      const action = this._expActions[n];
      const reward = this._expRewards[n];

      const advantage = reward - this.avgReward;
      this.avgReward = this.avgReward * 0.9 + reward * 0.1;

      const { hidden, probs } = this.forward(input);

      const gradLogits = this._gradLogitsBuffer;
      for (let o = 0; o < this.outputSize; o++) {
        const onehot = o === action ? 1 : 0;
        gradLogits[o] = (onehot - probs[o]) * advantage;
      }

      for (let o = 0; o < this.outputSize; o++) {
        this.b2[o] += MICROBRAIN_LEARNING_RATE * gradLogits[o];
        for (let h = 0; h < this.hiddenSize; h++) {
          this.w2[h * this.outputSize + o] += MICROBRAIN_LEARNING_RATE * gradLogits[o] * hidden[h];
        }
      }

      const gradHidden = this._gradHiddenBuffer;
      for (let h = 0; h < this.hiddenSize; h++) {
        let sum = 0;
        for (let o = 0; o < this.outputSize; o++) {
          sum += gradLogits[o] * this.w2[h * this.outputSize + o];
        }
        gradHidden[h] = sum * (1 - hidden[h] * hidden[h]);
      }

      for (let h = 0; h < this.hiddenSize; h++) {
        this.b1[h] += MICROBRAIN_LEARNING_RATE * gradHidden[h];
        for (let i = 0; i < this.inputSize; i++) {
          this.w1[i * this.hiddenSize + h] += MICROBRAIN_LEARNING_RATE * gradHidden[h] * input[i];
        }
      }
    }

    this._clampWeights();

    this._expInputs.length = 0;
    this._expActions.length = 0;
    this._expRewards.length = 0;
    return true;
  }

  _clampWeights() {
    const c = MICROBRAIN_WEIGHT_CLAMP;
    for (let i = 0; i < this.w1.length; i++) this.w1[i] = Math.max(-c, Math.min(c, this.w1[i]));
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = Math.max(-c, Math.min(c, this.w2[i]));
    for (let i = 0; i < this.b1.length; i++) this.b1[i] = Math.max(-c, Math.min(c, this.b1[i]));
    for (let i = 0; i < this.b2.length; i++) this.b2[i] = Math.max(-c, Math.min(c, this.b2[i]));
  }

  serialize() {
    return {
      w1: Array.from(this.w1), b1: Array.from(this.b1),
      w2: Array.from(this.w2), b2: Array.from(this.b2),
      avgReward: this.avgReward
    };
  }

  loadFrom(data) {
    if (!data) return;
    if (data.w1 && data.w1.length === this.w1.length) this.w1.set(data.w1);
    if (data.b1 && data.b1.length === this.b1.length) this.b1.set(data.b1);
    if (data.w2 && data.w2.length === this.w2.length) this.w2.set(data.w2);
    if (data.b2 && data.b2.length === this.b2.length) this.b2.set(data.b2);
    if (typeof data.avgReward === "number") this.avgReward = data.avgReward;
  }
}

const foxBrain = new MicroBrain(6, 5, 4, 1337);
const catBrain = new MicroBrain(6, 5, 4, 4242);
const fishBrain = new MicroBrain(5, 5, 4, 9999);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x87ceeb);

const camera = new THREE.PerspectiveCamera(
  75,
  window.innerWidth / window.innerHeight,
  0.1,
  1000
);
camera.position.set(20, 5, 20);

const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.setSize(window.innerWidth, window.innerHeight);
document.getElementById("container").appendChild(renderer.domElement);

const light = new THREE.DirectionalLight(0xfff0d8, 1);
scene.add(light);
scene.add(light.target);

const ambient = new THREE.AmbientLight(0xeeeeee, 0.3);
scene.add(ambient);

const torchPositions = new Map();
const torchKeysByChunk = new Map();
const torchLightPool = [];
let torchLightUpdateTimer = 0;

function ensureTorchLightPoolSize(requiredSize) {
  while (torchLightPool.length < requiredSize) {
    const torchLight = new THREE.PointLight(0xffad55, 1.8, 11, 2);
    torchLight.visible = false;
    scene.add(torchLight);
    torchLightPool.push(torchLight);
  }
}

let time = 1;
const daySpeed = 0.000075;

const skyDay = new THREE.Color(0x87ceeb);
const skySunset = new THREE.Color(0xff7f50);
const skyNight = new THREE.Color(0x050510);
const ambientDayStart = new THREE.Color(0x666688);
const ambientDayEnd = new THREE.Color(0xffffff);
const ambientNightStart = new THREE.Color(0x444466);
const ambientNightEnd = new THREE.Color(0x666688);

scene.fog = new THREE.Fog(skyDay, 20, 50);

const underwaterFogColor = new THREE.Color(0x0c2a7a);
const UNDERWATER_FOG_NEAR = 0;
const UNDERWATER_FOG_FAR = 11;
const SURFACE_FOG_NEAR = 0;
const SURFACE_FOG_FAR = 50;
let underwaterBlend = 0;
const _fogColorScratch = new THREE.Color();

const _bgColorScratch = new THREE.Color();

const raycaster = new THREE.Raycaster();

let chests = {};
let chestCounts = {};
let activeChestKey = null;
let chestBox = { items: [], counts: [] };

function openChest(x, y, z) {
    const key = blockKey(x, y, z);
    if (!chests[key]) chests[key] = new Array(27).fill("");
    if (!chestCounts[key]) chestCounts[key] = new Array(27).fill(0);
    activeChestKey = key;
    chestBox.items = chests[key];
    chestBox.counts = chestCounts[key];
    for (let i = 0; i < chestBox.items.length; i++) {
      if (chestBox.items[i] && !chestBox.counts[i]) chestBox.counts[i] = 1;
    }
    document.getElementById("inventoryModal").style.display = "none";
    document.getElementById("chestModal").style.display = "block";
    document.getElementById("overlay").style.display = "block";
    renderChestInventory(key);
}

function closeAllModals() {
    playClickSound();
    document.getElementById("inventoryModal").style.display = "none";
    document.getElementById("chestModal").style.display = "none";
    document.getElementById("craftingModal").style.display = "none";
    document.getElementById("overlay").style.display = "none";
}

function renderChestInventory(key) {
    const grid = document.getElementById("chestGrid");
    if (!grid) return;
    if (key && activeChestKey !== key) {
      activeChestKey = key;
      chestBox.items = chests[key] || (chests[key] = new Array(27).fill(""));
      chestBox.counts = chestCounts[key] || (chestCounts[key] = new Array(27).fill(0));
    }
    grid.innerHTML = "";
    const items = chestBox.items || [];
    const counts = chestBox.counts || [];
    for (let index = 0; index < items.length; index++) {
        const slot = document.createElement("div");
        slot.className = "slot";
        paintSlot(slot, items[index], counts[index] || 0);
        slot.onclick = (e) => {
            e.stopPropagation();
            playClickSound();
            slotClick(chestBox, index);
        };
        slot.oncontextmenu = (e) => {
            e.preventDefault();
            e.stopPropagation();
            slotClick(chestBox, index, true);
        };
        grid.appendChild(slot);
    }
}
const CRAFT_RECIPES = Blocks.recipes;
const CRAFT_INGREDIENTS = [...new Set(CRAFT_RECIPES.flatMap(r => r.pattern.flat()).filter(Boolean)), ""];
const craftGrid = new Array(9).fill("");

function getCraftRequirements(grid = craftGrid) {
  const requirements = Object.create(null);
  for (const item of grid) {
    if (item) requirements[item] = (requirements[item] || 0) + 1;
  }
  return requirements;
}

function hasCraftIngredients(grid = craftGrid) {
  if (!isSurvival()) return true;
  const requirements = getCraftRequirements(grid);
  return Object.entries(requirements).every(([item, amount]) => countInInventory(item) >= amount);
}

function consumeCraftIngredients(grid = craftGrid) {
  if (!isSurvival()) return true;
  const requirements = getCraftRequirements(grid);
  for (const [item, amount] of Object.entries(requirements)) {
    if (countInInventory(item) < amount) return false;
  }
  for (const [item, amount] of Object.entries(requirements)) {
    let left = amount;
    for (const box of [storageBox, hotbarBox]) {
      for (let i = 0; i < box.items.length && left > 0; i++) {
        if (box.items[i] !== item) continue;
        const take = Math.min(box.counts[i] || 0, left);
        box.counts[i] -= take;
        left -= take;
        if (box.counts[i] <= 0) {
          box.items[i] = "";
          box.counts[i] = 0;
        }
      }
    }
    if (left > 0) return false;
  }
  selectedItem = hotbarItems[selectedSlot] || "";
  return true;
}

function findCraftResult(grid = craftGrid, size = 3) {
  let minR = size, maxR = -1, minC = size, maxC = -1;
  for (let i = 0; i < size * size; i++) {
    if (!grid[i]) continue;
    const r = Math.floor(i / size), c = i % size;
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    if (c < minC) minC = c;
    if (c > maxC) maxC = c;
  }
  if (maxR < 0) return "";

  const h = maxR - minR + 1, w = maxC - minC + 1;
  for (const recipe of CRAFT_RECIPES) {
    const p = recipe.pattern;
    if (p.length !== h || p[0].length !== w) continue;
    let ok = true;
    for (let r = 0; r < h && ok; r++) {
      for (let c = 0; c < w; c++) {
        if ((p[r][c] || "") !== grid[(minR + r) * size + minC + c]) {
          ok = false;
          break;
        }
      }
    }
    if (ok) return hasCraftIngredients(grid) ? recipe.result : "";
  }
  return "";
}

function getCraftCount(item) {
  return Blocks.get(item)?.craftCount || 1;
}

function getRecipeList() {
    const seen = new Set();
    const list = [];
    for (const recipe of CRAFT_RECIPES) {
        if (seen.has(recipe.result)) continue;
        seen.add(recipe.result);
        list.push(recipe);
    }
    return list;
}

function applyRecipeToGrid(recipe, grid = craftGrid, size = 3) {
    const p = recipe.pattern;
    const h = p.length, w = p[0].length;
    const r0 = Math.floor((size - h) / 2), c0 = Math.floor((size - w) / 2);
    grid.fill("");
    for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
            grid[(r0 + r) * size + c0 + c] = p[r][c] || "";
        }
    }
}

function renderRecipeList(listId = "recipeList", size = 3, grid = craftGrid, rerender = () => renderCrafting()) {
    const list = document.getElementById(listId);
    if (!list) return;
    list.innerHTML = "";
    for (const recipe of getRecipeList()) {
        if (recipe.pattern.length > size || recipe.pattern[0].length > size) continue;
        const row = document.createElement("div");
        row.className = "recipe";
        row.title = recipe.result;

        const w = recipe.pattern[0].length;
        const mini = document.createElement("div");
        mini.className = "mini-grid";
        mini.style.gridTemplateColumns = `repeat(${w}, calc(var(--slot) * 0.36))`;
        for (const line of recipe.pattern) {
            for (const item of line) {
                const cell = document.createElement("div");
                cell.className = "mini";
                if (item) cell.style.backgroundImage = `url(${textureMap[item]})`;
                mini.appendChild(cell);
            }
        }

        const arrow = document.createElement("div");
        arrow.className = "recipe-arrow";
        arrow.textContent = recipe.count > 1 ? `➜ ×${recipe.count}` : "➜";

        const result = document.createElement("div");
        result.className = "mini recipe-result";
        result.style.backgroundImage = `url(${textureMap[recipe.result]})`;

        row.append(mini, arrow, result);
        row.onclick = (e) => {
            e.stopPropagation();
            playClickSound();
            applyRecipeToGrid(recipe, grid, size);
            rerender();
        };
        list.appendChild(row);
    }
}

function openCrafting() {
    document.getElementById("inventoryModal").style.display = "none";
    document.getElementById("chestModal").style.display = "none";
    document.getElementById("craftingModal").style.display = "block";
    document.getElementById("overlay").style.display = "block";
    if (document.exitPointerLock) document.exitPointerLock();
    renderRecipeList();
    renderCrafting();
}

function renderCrafting() {
    const grid = document.getElementById("craftGrid");
    grid.innerHTML = "";
    for (let i = 0; i < 9; i++) {
        const slot = document.createElement("div");
        slot.className = "slot";
        if (craftGrid[i]) slot.style.backgroundImage = `url(${textureMap[craftGrid[i]]})`;
        slot.onclick = (e) => {
            e.stopPropagation();
            playClickSound();
            craftGrid[i] = selectedItem || "";
            renderCrafting();
        };
        grid.appendChild(slot);
    }

    const result = findCraftResult();
    const resultSlot = document.getElementById("craftResult");
    paintSlot(resultSlot, result, getCraftCount(result), true);
    resultSlot.classList.toggle("ready", !!result);
    resultSlot.onclick = (e) => {
        e.stopPropagation();
        takeCraftResult(craftGrid, 3);
    };

    renderStorage();
}

function takeCraftResult(grid, size) {
    const crafted = findCraftResult(grid, size);
    if (!crafted) return;
    playClickSound();

    const count = getCraftCount(crafted);
    const max = maxStackFor(crafted);
    let space = 0;
    for (const box of [hotbarBox, storageBox]) {
        box.items.forEach((item, i) => {
            if (!item) space += max;
            else if (item === crafted) space += Math.max(0, max - (box.counts[i] || 0));
        });
    }
    if (space < count) return;

    if (!consumeCraftIngredients(grid)) {
        renderAllInventoryViews();
        return;
    }

    const remaining = addToInventory(crafted, count);
    if (remaining > 0) return;
    grid.fill("");
    selectedItem = hotbarItems[selectedSlot] || "";
    renderAllInventoryViews();
}

const craftGrid2 = new Array(4).fill("");

function openInventoryCrafting() {
    renderRecipeList("recipeList2", 2, craftGrid2, renderCraftingSmall);
}

function renderCraftingSmall() {
    const grid = document.getElementById("craft2Grid");
    const resultSlot = document.getElementById("craft2Result");
    if (!grid || !resultSlot) return;
    grid.innerHTML = "";
    for (let i = 0; i < 4; i++) {
        const slot = document.createElement("div");
        slot.className = "slot";
        if (craftGrid2[i]) slot.style.backgroundImage = `url(${textureMap[craftGrid2[i]]})`;
        slot.onclick = (e) => {
            e.stopPropagation();
            playClickSound();
            craftGrid2[i] = selectedItem || "";
            renderCraftingSmall();
        };
        grid.appendChild(slot);
    }
    const result = findCraftResult(craftGrid2, 2);
    paintSlot(resultSlot, result, getCraftCount(result), true);
    resultSlot.classList.toggle("ready", !!result);
    resultSlot.onclick = (e) => {
        e.stopPropagation();
        takeCraftResult(craftGrid2, 2);
    };
}

document.getElementById("craftingModal").addEventListener("click", (e) => e.stopPropagation());

const textureMap = Blocks.textureMap;
Blocks.buildIcons(textureMap, () => renderHotbar());

const allItems = [...Blocks.inventory, ""];

const hotbarItems = [
  "", "", "", "", "", "", "", "", ""
];
const storageItems = new Array(18).fill("");
const hotbarCounts = new Array(hotbarItems.length).fill(0);
const storageCounts = new Array(storageItems.length).fill(0);

let selectedSlot = 0;
let selectedItem = hotbarItems[0];
const hotbar = document.getElementById("hotbar");
const invModal = document.getElementById("inventoryModal");
const invGrid = document.getElementById("invGrid");
const storageGrid = document.getElementById("storageGrid");
const storageGrids = [storageGrid, document.getElementById("craftStorageGrid")].filter(Boolean);
const winHotbarGrids = [document.getElementById("invHotbarGrid"), document.getElementById("craftHotbarGrid"), document.getElementById("chestHotbarGrid")].filter(Boolean);
const overlay = document.getElementById("overlay");
const hotbarBox = { items: hotbarItems, counts: hotbarCounts };
const storageBox = { items: storageItems, counts: storageCounts };
const held = { item: "", count: 0 };

function paintSlot(el, item, count, showCount = isSurvival()) {
  el.style.backgroundImage = item ? `url(${textureMap[item]})` : "";
  const old = el.querySelector(".cnt"); if (old) old.remove();
  if (item && showCount && count > 1) {
    const c = document.createElement("span"); c.className = "cnt"; c.textContent = count; el.appendChild(c);
  }
}
function countInInventory(item) {
  let n = 0;
  for (const b of [hotbarBox, storageBox]) for (let i=0;i<b.items.length;i++) if (b.items[i]===item) n += b.counts[i] || 0;
  return n;
}
function addToInventory(item, count=1) {
  if (!item || count<=0) return count;
  const max=maxStackFor(item), boxes=[hotbarBox,storageBox];
  for (const b of boxes) for(let i=0;i<b.items.length && count>0;i++) if(b.items[i]===item && (b.counts[i]||0)<max) { const n=Math.min(max-b.counts[i],count); b.counts[i]+=n; count-=n; }
  for (const b of boxes) for(let i=0;i<b.items.length && count>0;i++) if(!b.items[i]) { const n=Math.min(max,count); b.items[i]=item; b.counts[i]=n; count-=n; }
  selectedItem=hotbarItems[selectedSlot]||""; renderAllInventoryViews(); return count;
}
function removeFromInventory(item,n) {
  for(const b of [storageBox,hotbarBox]) for(let i=0;i<b.items.length&&n>0;i++) if(b.items[i]===item) { const take=Math.min(b.counts[i]||0,n); b.counts[i]-=take; n-=take; if(b.counts[i]<=0){b.items[i]="";b.counts[i]=0;} }
  selectedItem=hotbarItems[selectedSlot]||""; renderAllInventoryViews(); return n===0;
}
function consumeSelectedItem() {
  if(!isSurvival()) return;
  hotbarCounts[selectedSlot]=Math.max(0,(hotbarCounts[selectedSlot]||0)-1);
  if(!hotbarCounts[selectedSlot]) hotbarItems[selectedSlot]="";
  selectedItem=hotbarItems[selectedSlot]||""; renderAllInventoryViews();
}
function slotClick(box,i,single=false) {
  if(!isSurvival()) {
    if(box===hotbarBox) selectedSlot=i;
    else { const ti=box.items[i],tc=box.counts[i],si=hotbarItems[selectedSlot],sc=hotbarCounts[selectedSlot]; box.items[i]=si||"";box.counts[i]=si?(sc||maxStackFor(si)):0;hotbarItems[selectedSlot]=ti||"";hotbarCounts[selectedSlot]=ti?(tc||maxStackFor(ti)):0; }
    selectedItem=hotbarItems[selectedSlot]||""; renderAllInventoryViews(); return;
  }
  const it=box.items[i], n=box.counts[i]||0;
  if(!held.item) { if(it) { const take=single?Math.ceil(n/2):n; held.item=it;held.count=take;box.counts[i]=n-take;if(!box.counts[i])box.items[i]=""; } }
  else if(!it) { const put=single?1:held.count;box.items[i]=held.item;box.counts[i]=put;held.count-=put; }
  else if(it===held.item) { const move=Math.min(maxStackFor(it)-n,single?1:held.count);box.counts[i]=n+move;held.count-=move; }
  else if(!single) { box.items[i]=held.item;box.counts[i]=held.count;held.item=it;held.count=n; }
  if(held.count<=0){held.item="";held.count=0;} selectedItem=hotbarItems[selectedSlot]||"";renderAllInventoryViews();
}
function renderHotbar() {
  selectedItem=hotbarItems[selectedSlot]||""; hotbar.innerHTML="";
  for(let i=0;i<hotbarItems.length;i++){const slot=document.createElement("div");slot.className="slot";if(i===selectedSlot)slot.classList.add("selected");paintSlot(slot,hotbarItems[i],hotbarCounts[i]);slot.onclick=e=>{e.stopPropagation();playClickSound();selectedSlot=i;renderAllInventoryViews();};hotbar.appendChild(slot);}
  const btn=document.createElement("button");btn.id="invBtn";btn.innerText="•••";btn.onclick=e=>{e.stopPropagation();toggleInventory();};hotbar.appendChild(btn);renderWinHotbars();
}
function renderWinHotbars(){for(const grid of winHotbarGrids){grid.innerHTML="";for(let i=0;i<hotbarItems.length;i++){const slot=document.createElement("div");slot.className="slot";if(!isSurvival()&&i===selectedSlot)slot.classList.add("selected");paintSlot(slot,hotbarItems[i],hotbarCounts[i]);slot.onclick=e=>{e.stopPropagation();slotClick(hotbarBox,i);};slot.oncontextmenu=e=>{e.preventDefault();slotClick(hotbarBox,i,true);};grid.appendChild(slot);}}}
function renderStorage(){for(const grid of storageGrids){grid.innerHTML="";for(let i=0;i<storageItems.length;i++){const slot=document.createElement("div");slot.className="slot";paintSlot(slot,storageItems[i],storageCounts[i]);slot.onclick=e=>{e.stopPropagation();playClickSound();slotClick(storageBox,i);};slot.oncontextmenu=e=>{e.preventDefault();slotClick(storageBox,i,true);};grid.appendChild(slot);}}}
function renderInventory(){invGrid.innerHTML="";for(const item of allItems){const slot=document.createElement("div");slot.className="slot";if(item)slot.style.backgroundImage=`url(${textureMap[item]})`;slot.onclick=e=>{e.stopPropagation();playClickSound();if(!item){hotbarItems[selectedSlot]="";hotbarCounts[selectedSlot]=0;renderAllInventoryViews();return;}if(!isSurvival()){const i=storageItems.indexOf("");if(i!==-1){storageItems[i]=item;storageCounts[i]=maxStackFor(item);renderAllInventoryViews();}}};invGrid.appendChild(slot);} }
function renderAllInventoryViews(){renderHotbar();renderStorage();if(typeof renderCrafting==="function")renderCrafting();if(typeof renderCraftingSmall==="function")renderCraftingSmall();if(activeChestKey&&document.getElementById("chestModal")?.style.display==="block")renderChestInventory(activeChestKey);}
function refreshModeUI(){const surv=isSurvival();const left=document.querySelector("#invLeftCreative"),right=document.querySelector("#invLeftSurvival");if(left)left.style.display=surv?"none":"";if(right)right.style.display=surv?"flex":"none";if(surv&&typeof openInventoryCrafting==="function")openInventoryCrafting();renderAllInventoryViews();}
function onGameModeChange(newMode){if(isSurvival()){if(held.item){addToInventory(held.item,held.count);held.item="";held.count=0;}}}
function toggleInventory(){playClickSound();if(invModal.style.display==="block"){closeAllModals();}else{renderInventory();document.getElementById("craftingModal").style.display="none";invModal.style.display="block";overlay.style.display="block";if(document.exitPointerLock)document.exitPointerLock();refreshModeUI();}}
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&["chestModal","craftingModal","inventoryModal"].some(id=>document.getElementById(id).style.display==="block"))closeAllModals();});
renderHotbar();renderStorage();

const chunkSize = 16;
const maxHeight = 50;
const minHeight = -30;
const waterLevel = 5;

const loadingManager = new THREE.LoadingManager();
const loadingScreenEl   = document.getElementById("loadingScreen");
const loadingProgressEl = document.getElementById("loadingProgress");
const loadingTextEl     = document.getElementById("loadingText");
let loadingDone = false;

function hideLoadingScreen() {
  if (loadingDone) return;
  loadingDone = true;
  clearTimeout(loadingFallbackTimer);
  if (!loadingScreenEl) return;
  loadingScreenEl.classList.add("hidden");
  setTimeout(() => { loadingScreenEl.style.display = "none"; }, 650);
}

const loadingFallbackTimer = setTimeout(hideLoadingScreen, 15000);

loadingManager.onProgress = (url, loaded, total) => {
  const pct = total > 0 ? Math.round((loaded / total) * 100) : 0;
  if (loadingProgressEl) loadingProgressEl.style.width = pct + "%";
  if (loadingTextEl)     loadingTextEl.textContent = `Loading textures: ${loaded}/${total}`;
};

loadingManager.onError = (url) => {
  console.warn("[LoadingManager] Failed to load:", url);
};

loadingManager.onLoad = () => {
  if (loadingProgressEl) loadingProgressEl.style.width = "100%";
  if (loadingTextEl)     loadingTextEl.textContent = "Generating world...";

  let frames = 0;
 (function waitForGame() {
     frames++;
     if (frames >= 4) {
       hideLoadingScreen();
     } else {
       requestAnimationFrame(waitForGame);
     }
   })();
 };

 const loader = new THREE.TextureLoader(loadingManager);
const textures = {
  snow: loader.load("textures/snow.png"),
  snowflakes: loader.load("textures/snowflakes.png")
};
for (const [id, def] of Blocks.entries) {
  if (!def.model || (Blocks.hasVariants(def) && def.model !== "bed")) continue;
  textures[id] = loader.load(def.textures.all || def.textures.side);
  if (def.textures.top) textures[id + "Top"] = loader.load(def.textures.top);
}

for (const textureKey in textures) {
  const t = textures[textureKey];
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.colorSpace = THREE.SRGBColorSpace;
}

const winter = {
  mode: "auto",
  active: false,
  snowMode: "auto",
  snowing: false,
  weatherTimer: 0,
  level: 0,
  fall: 0,
  intensity: 1,
  growSeconds: 90,
  meltSeconds: 40,
  tint: 0
};
let winterCheckTimer = 0;
function isWinterMonth() {
  const m = new Date().getMonth();
  return m === 11 || m === 0 || m === 1;
}
const snowUniforms = {
  uSnowLevel: { value: 0 },
  uSnowMap: { value: textures.snow }
};

const LEAF_SNOW_MAX = 0.5;

function applySnowShader(material, opaque = false) {
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uSnowLevel = snowUniforms.uSnowLevel;
    shader.uniforms.uSnowMap = snowUniforms.uSnowMap;

    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>
attribute float aSnow;
varying float vSnow;
varying vec3 vSnowPos;
varying float vSnowUp;
varying vec2 vSnowUv;`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>
vSnow = aSnow;
vSnowPos = position;
vSnowUp = normal.y;
vSnowUv = uv;`);

    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>
uniform float uSnowLevel;
uniform sampler2D uSnowMap;
varying float vSnow;
varying vec3 vSnowPos;
varying float vSnowUp;
varying vec2 vSnowUv;
float snowHash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}`)
      .replace("#include <map_fragment>", `#include <map_fragment>
  float snowAmt = abs(vSnow);
  float snowLevel = vSnow < 0.0 ? 1.0 : uSnowLevel;
  if (snowAmt > 0.001 && snowLevel > 0.001) {
    float snowCover = 0.0;
    if (snowAmt > 1.5) {
      vec2 c2 = abs(vSnowUp) > 0.5 ? vSnowPos.xz : vec2(vSnowPos.x + vSnowPos.z, vSnowPos.y);
      float perBlock = snowHash(floor(c2));
      float perTexel = snowHash(floor(c2 * 16.0));
      snowCover = step(perTexel * 0.55 + perBlock * 0.45, snowLevel * ${LEAF_SNOW_MAX.toFixed(2)});
    } else if (vSnowUp > 0.5) {
      float perBlock = snowHash(floor(vSnowPos.xz));
      float perTexel = snowHash(floor(vSnowPos.xz * 16.0));
      float t = perTexel * 0.55 + perBlock * 0.45;
      snowCover = step(t, snowLevel * 1.02);
    } else if (vSnowUp > -0.5) {
      float col = snowHash(vec2(floor((vSnowPos.x + vSnowPos.z) * 16.0), 7.0));
      float thick = snowLevel * 0.30 * (0.5 + col);
      snowCover = step(1.0 - thick, snowAmt);
    }
    if (snowCover > 0.5) {
      diffuseColor.rgb = texture2D(uSnowMap, vSnowUv).rgb;${opaque ? " diffuseColor.a = 1.0;" : ""}
    }
  }`);
  };
  material.customProgramCacheKey = () => (opaque ? "snow-opaque" : "snow");
  material.needsUpdate = true;
}

const waterTimeUniform = { value: 0 };

const waterMaterial = new THREE.MeshPhongMaterial({
  color: 0x2b6cff,
  vertexColors: true,
  transparent: true,
  opacity: 0.5,
  shininess: 80,
  specular: 0x88aaff,
  depthWrite: true
});

waterMaterial.onBeforeCompile = (shader) => {
  shader.uniforms.uTime = waterTimeUniform;

  shader.vertexShader = shader.vertexShader.replace(
    '#include <begin_vertex>',
    `
    #include <begin_vertex>
    float waterIsTop = step(0.5, normal.y);
    float waterWave =
      sin(position.x * 1.1 + uTime * 1.6) * 0.067 +
      sin(position.z * 0.9 - uTime * 1.3) * 0.067 -0.1;
    transformed.y += waterWave * waterIsTop;
    `
  );

  shader.vertexShader = `uniform float uTime;\n${shader.vertexShader}`;
  waterMaterial.userData.shader = shader;
};

function createBlockMaterial(def, map) {
  const m = def.material || {};
  const params = { map };
  if (def.model === "cube" || def.model === "table") params.vertexColors = true;
  for (const prop of ["transparent", "opacity", "alphaTest", "depthWrite"]) {
    if (m[prop] !== undefined) params[prop] = m[prop];
  }
  if (m.doubleSide) params.side = THREE.DoubleSide;
  return m.unlit ? new THREE.MeshBasicMaterial(params) : new THREE.MeshLambertMaterial(params);
}

const materials = { water: waterMaterial };
for (const [id, def] of Blocks.entries) {
  if (!textures[id] || def.model === "water") continue;
  materials[id] = createBlockMaterial(def, textures[id]);
  if (def.textures.top) materials[id + "Top"] = createBlockMaterial(def, textures[id + "Top"]);
  if (def.snow) applySnowShader(materials[def.textures.top ? id + "Top" : id], def.snow === "opaque");
}

const materialToType = new Map();
for (const name in materials) {
  materialToType.set(materials[name], name.replace(/Top$/, ""));
}

let soundEnabled = true;

const soundData = {
    break: 'data:audio/wav;base64,UklGRjQEAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YRAEAACAdnRxqsnxorV/jLyBhcfKl7fWZ7S2d0CgWSITXlhybU6FQERwZIpwgC8yPzBDPlqhlpeDh9/c153PlJrh0bzAz8h0OEI8MIebT2FDflMwJUMvUI1hQKKGSTY7hbqgaITZxObojMDKvJGwcIKGwsh5d0qUpV1ubTZpX3tlJjIeeZylaT2Uvmd+VqG8fJOliserhZ+8h37HuJeRXFNZdlNEMF9DhZZBOGJBMYF3a42fYEVib3uhqcx+hYK6jXaLjn91uJy6pGKvtcG/tWZqTlY4SY9bgGpglq2KkFpYn5GLoGOGi7F7uHhskqeCaayClZ2KkYywdI9oZ4FkWoBMXZapWUxNjJ6lelmOlpKzo2Safpe4fWdfhXiSpHyTeYOpr290Z0uBh2iFfnBJQoCYg5SGXU9Zj5qlrHhrW46pjZVzprK9trh2l4Koqq+rf5dplKByj31qiGdOUVuHnnSAc5qIoG2bcp17ZXWRfoyLgox5k2qckpqemoJlg3ZvkJJ2bG9vZ1poj4yZi3J6WmJufYiAfW56mZ55aH2MfpicmXxwYml5lW92hW+FgG+BYYCManBkjIFjZId9jYyej52gkpOJl42dmot6dIeUi458a3Bwcn5tbIKLbHN8eGxyjYaJkpB9ZW2EkZqEjYeHdnB5aXKGgHN8cINud4JtgnJ6a3RvcoZ8iZB5amJ1j32Di4iMlXlpaWh+gnWFjXiDjHaLl3tudISVhYt1hId0h4+JdY2Of3x5fHiIjXWLh42KgIeSfomEgX6He4uPeYt9f4R/cod6dod+jIt9cIh2g4CHiIaBiHZzgHl/fn99hXyEe3dyc3F8hnp3fYaPh352dXZ1cXx5ioWHeYeCioWBfndyhYCHf3V/dXR9eol6hISIfYB/f4iNgYOEh4x/eoJ6eHVze4B8eYKEgIOJiIWEiYGBg4iIe3h6goJ9eIGEiYOBend8fHt4hYeEiYuHf3mCgIKHfoCCgHp8fIGFf4J+hYaCgH19hYCAhoSCgHx9goOEfoCFgYN9hYN+fH+AfISGgnyCgYKBfoKGf4B/hIGEhX+CgISBg39+gISCfoB/gIGAf32BgX6CfYGCg4CBg4SBfX+Ag4OBgICBgIF+f4OAgYGDg4OAf4GCg359gIKEg4F+gIKAgYJ/gX9/fn+AgX9+gYF/gX9/f39+gIKBf39/gIGAf4F/f4B/gICCgIGBgICBgX+AgIGAgYCAgICBgYGBgYGBgICAgH9/gH9/gIGAgYGAgICBgYB/gICBgYGBgYGAgICAgICAgICBgIB/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgA==',
    place: 'data:audio/wav;base64,UklGRnwCAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YVgCAACA3PbqrVQuQpfo/Pzlkj4lNWmanmsjBAQEEkh8hWc/L0B7xu/69N29rrvX6u3dsnVJOkJSXFI4HhAOGC9MYmpnZW6Gp8XX3drUzcvNz83Es5yEcWJYT0U7My4sLDA1PEVRXm18jJqos73EyczNzMrFv7asoJOGeGteVEtEPjs5OTs+Q0pSXGZyfoqWoKqxuLy/wcHAvbizrKOakIV7cWdeV1FMSEZFRUdKTlNaYWlye4SNlZyjqa6xtLW1tLKvq6agmpOLg3x0bWdhXFhVU1FRUlNVWVxhZmxyeH+Fi5GWm5+jpaepqamopqOgnZmUj4qFgHp2cW1pZWJgX11dXV5fYWNmaWxwdHh8gYWJjJCTlpianJ2dnZ2cm5qYlZOQjYqHhIB9end0cnBtbGppaWhoaGlqa2xucHJ0dnl7foCChYeJi42Oj5GRkpOTk5KSkZGQjo2MioiHhYOCgH59e3p4d3Z1dHNzcnJycnJzc3R0dXZ3eHl6e3x9f4CBgoOEhYaGh4iIiYmJioqKioqJiYmIiIeHhoWFhIODgoGBgH9/fn59fXx8e3t7enp6enp6enp6ent7e3t8fHx8fX19fn5/f3+AgICBgYGBgoKCgoKCg4ODg4ODg4ODg4ODg4ODgoKCgoKCgoKBgYGBgYGBgYCAgICAgICAgIB/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIA=',
    step: 'data:audio/wav;base64,UklGRmQBAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YUABAACAd3dznKXHapNbdahkd7y1hLHOZcG7iWjEgFdQpY+glnulZm+Md4xweT5HTj9LQ1JzYmNZXpWHhWaNbHmmlY+YpKKBc4KCf6amiZaKoYyAfIl8iJWAdZKBbmlqfYR3aXKGeoaDanx9enJ8cHh6h4d5fniIiX6EhX2HhYmFfIF9iouKgn6Iin+CfYWFfoCBfoN/fX+BfH2CgH5+e3x9fnx8e399gYF9foB+foGAgIGCf3+AgIGBgYKAgICCgICAgICAgYCBgH+BgYGBgICAf4B/gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgA==',
    click: 'data:audio/wav;base64,UklGRjwBAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YRgBAACAlY1JT8baQAma+ZoMPOjeLxSt8YARVebKKyO55mwYbOK1KjTA2V0igNyhLEbDy1Qtj9SPMVjDu086msuAN2jBrE1HocB1P3W8nk5UpLVtSIC2kVBgpalpUYivh1VrpJ9nW42ogFp0oZZmY5Cge197no5oa5GZd2WAmohqcpGTdmuDlYNtd5CNdXCFkYBwe46JdnSGjX5zfoyFd3iGiX12gImDeHuGh3x5gYeBen2FhH17goWAe3+Eg319goR/fH+DgX5+goJ/foCCgX5/gYF/foCBgH9/gYF/f4CBgH+AgYCAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA'
};

const sounds = {
    break: new Audio(soundData.break),
    place: new Audio(soundData.place),
    step: new Audio(soundData.step),
    click: new Audio(soundData.click)
};

const masterVolume = 0.9;
for (const soundName in sounds) {
    sounds[soundName].volume = masterVolume;
}

let isAudioUnlocked = false;

window.addEventListener('pointerdown', () => {
    if (!isAudioUnlocked) {
        for (const soundName in sounds) {
            const audio = sounds[soundName];
            audio.play().then(() => {
                audio.pause();
                audio.currentTime = 0;
            }).catch(() => {});
        }
        isAudioUnlocked = true;
    }
}, { once: true });

function playAudio(soundName) {
    if (!soundEnabled) return;
    const audio = sounds[soundName];
    if (audio) {
        audio.currentTime = 0;
        audio.play().catch(() => {});
    }
}

function playFootstepSound() {
    playAudio('step');
}

function playBlockSound(action) {
    playAudio(action === 'break' ? 'break' : 'place');
}

function playClickSound() {
    playAudio('click');
}

const foxMaterials = {
  fur: new THREE.MeshLambertMaterial({ color: 0xff8c00 }),
  furDark: new THREE.MeshLambertMaterial({ color: 0xc05a20 }),
  white: new THREE.MeshLambertMaterial({ color: 0xf5f0e6 }),
  black: new THREE.MeshLambertMaterial({ color: 0x1a1310 })
};

const foxGeo = {
  bodyBox: new THREE.BoxGeometry(1, 1, 1),
  headBox: new THREE.BoxGeometry(1, 1, 1),
  small: new THREE.BoxGeometry(1, 1, 1)
};

function buildFoxMesh() {
  const group = new THREE.Group();
  const parts = {};

  const mesh = (geo, mat, sx, sy, sz, x, y, z) => {
    const m = new THREE.Mesh(geo, mat);
    m.scale.set(sx, sy, sz);
    m.position.set(x, y, z);
    return m;
  };

  const bodyPivot = new THREE.Group();
  group.add(bodyPivot);
  parts.bodyPivot = bodyPivot;

  const torso = mesh(foxGeo.bodyBox, foxMaterials.fur, 0.34, 0.28, 0.62, 0, 0.34, 0);
  bodyPivot.add(torso);
  parts.torso = torso;

  const belly = mesh(foxGeo.bodyBox, foxMaterials.white, 0.24, 0.16, 0.5, 0, 0.26, 0.02);
  bodyPivot.add(belly);

  const headPivot = new THREE.Group();
  headPivot.position.set(0, 0.44, 0.34);
  bodyPivot.add(headPivot);
  parts.headPivot = headPivot;

  const head = mesh(foxGeo.headBox, foxMaterials.fur, 0.26, 0.24, 0.28, 0, 0, 0.1);
  headPivot.add(head);

  const muzzle = mesh(foxGeo.small, foxMaterials.white, 0.16, 0.14, 0.2, 0, -0.03, 0.26);
  headPivot.add(muzzle);

  const nose = mesh(foxGeo.small, foxMaterials.black, 0.06, 0.06, 0.06, 0, -0.02, 0.36);
  headPivot.add(nose);

  const eyeL = mesh(foxGeo.small, foxMaterials.black, 0.045, 0.045, 0.03, -0.1, 0.04, 0.24);
  headPivot.add(eyeL);
  const eyeR = mesh(foxGeo.small, foxMaterials.black, 0.045, 0.045, 0.03, 0.1, 0.04, 0.24);
  headPivot.add(eyeR);

  const earL = mesh(foxGeo.small, foxMaterials.furDark, 0.09, 0.16, 0.06, -0.1, 0.17, 0.08);
  earL.rotation.z = 0.1;
  headPivot.add(earL);
  const earR = mesh(foxGeo.small, foxMaterials.furDark, 0.09, 0.16, 0.06, 0.1, 0.17, 0.08);
  earR.rotation.z = -0.1;
  headPivot.add(earR);

  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, 0.4, -0.3);
  bodyPivot.add(tailPivot);
  parts.tailPivot = tailPivot;

  const tailBase = mesh(foxGeo.small, foxMaterials.fur, 0.16, 0.16, 0.42, 0, 0.06, -0.18);
  tailPivot.add(tailBase);
  const tailTip = mesh(foxGeo.small, foxMaterials.white, 0.14, 0.14, 0.16, 0, 0.1, -0.4);
  tailPivot.add(tailTip);

  const legDefs = [
    ["legFL", -0.13, 0.22],
    ["legFR", 0.13, 0.22],
    ["legBL", -0.13, -0.2],
    ["legBR", 0.13, -0.2]
  ];
  parts.legs = {};
  for (const [name, lx, lz] of legDefs) {
    const legPivot = new THREE.Group();
    legPivot.position.set(lx, 0.22, lz);
    bodyPivot.add(legPivot);

    const upper = mesh(foxGeo.small, foxMaterials.fur, 0.08, 0.2, 0.08, 0, -0.1, 0);
    legPivot.add(upper);
    const paw = mesh(foxGeo.small, foxMaterials.black, 0.09, 0.06, 0.09, 0, -0.21, 0);
    legPivot.add(paw);

    parts.legs[name] = legPivot;
  }

  return { group, parts };
}

const catColorSets = [
  { fur: 0x1a1a1a, furDark: 0x0d0d0d, accent: 0x2b2b2b },
  { fur: 0xd9782d, furDark: 0xb8611f, accent: 0xf5e6c8 },
  { fur: 0xf2f2ec, furDark: 0xd8d8ce, accent: 0xffffff }
];

const catMaterials = {
  black: new THREE.MeshLambertMaterial({ color: 0x1a1310 }),
  pink: new THREE.MeshLambertMaterial({ color: 0xe8a0a0 })
};

const catGeo = {
  bodyBox: new THREE.BoxGeometry(1, 1, 1),
  headBox: new THREE.BoxGeometry(1, 1, 1),
  small: new THREE.BoxGeometry(1, 1, 1)
};

function buildCatMesh(colorSet) {
  const group = new THREE.Group();
  const parts = {};

  const furMat = new THREE.MeshLambertMaterial({ color: colorSet.fur });
  const furDarkMat = new THREE.MeshLambertMaterial({ color: colorSet.furDark });
  const accentMat = new THREE.MeshLambertMaterial({ color: colorSet.accent });

  const mesh = (geo, mat, sx, sy, sz, x, y, z) => {
    const m = new THREE.Mesh(geo, mat);
    m.scale.set(sx, sy, sz);
    m.position.set(x, y, z);
    return m;
  };

  const bodyPivot = new THREE.Group();
  group.add(bodyPivot);
  parts.bodyPivot = bodyPivot;

  const torso = mesh(catGeo.bodyBox, furMat, 0.3, 0.26, 0.5, 0, 0.32, 0);
  bodyPivot.add(torso);
  parts.torso = torso;

  const belly = mesh(catGeo.bodyBox, accentMat, 0.2, 0.14, 0.4, 0, 0.25, 0.02);
  bodyPivot.add(belly);

  const headPivot = new THREE.Group();
  headPivot.position.set(0, 0.42, 0.28);
  bodyPivot.add(headPivot);
  parts.headPivot = headPivot;

  const head = mesh(catGeo.headBox, furMat, 0.24, 0.22, 0.22, 0, 0, 0.08);
  headPivot.add(head);

  const muzzle = mesh(catGeo.small, accentMat, 0.14, 0.1, 0.12, 0, -0.04, 0.2);
  headPivot.add(muzzle);

  const nose = mesh(catGeo.small, catMaterials.pink, 0.05, 0.04, 0.05, 0, 0, 0.26);
  headPivot.add(nose);

  const eyeL = mesh(catGeo.small, catMaterials.black, 0.04, 0.04, 0.03, -0.09, 0.03, 0.19);
  headPivot.add(eyeL);
  const eyeR = mesh(catGeo.small, catMaterials.black, 0.04, 0.04, 0.03, 0.09, 0.03, 0.19);
  headPivot.add(eyeR);

  const earL = mesh(catGeo.small, furDarkMat, 0.09, 0.16, 0.04, -0.09, 0.16, 0.04);
  earL.rotation.z = 0;
  headPivot.add(earL);
  const earR = mesh(catGeo.small, furDarkMat, 0.09, 0.16, 0.04, 0.09, 0.16, 0.04);
  earR.rotation.z = 0;
  headPivot.add(earR);

  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, 0.43, -0.26);
  bodyPivot.add(tailPivot);
  parts.tailPivot = tailPivot;

  const tailSegDefs = [
    { len: 0.16, diam: 0.11, angle: 0.05 },
    { len: 0.15, diam: 0.095, angle: 0.28 },
    { len: 0.14, diam: 0.08, angle: 0.42 },
    { len: 0.12, diam: 0.065, angle: 0.5 }
  ];
  let tailParent = tailPivot;
  parts.tailSegments = [];
  for (let i = 0; i < tailSegDefs.length; i++) {
    const { len, diam, angle } = tailSegDefs[i];
    const segPivot = new THREE.Group();
    segPivot.rotation.x = -angle;
    tailParent.add(segPivot);

    const segMesh = mesh(
      catGeo.small,
      i === tailSegDefs.length - 1 ? furDarkMat : furMat,
      diam, diam, len,
      0, 0, -len / 2
    );
    segPivot.add(segMesh);

    const nextAnchor = new THREE.Group();
    nextAnchor.position.set(0, 0, -len);
    segPivot.add(nextAnchor);

    parts.tailSegments.push(segPivot);
    tailParent = nextAnchor;
  }

  const legDefs = [
    ["legFL", -0.10, 0.18, 0.2],
    ["legFR", 0.10, 0.18, 0.2],
    ["legBL", -0.10, -0.18, 0.2],
    ["legBR", 0.10, -0.18, 0.2]
  ];
  parts.legs = {};
  for (const [name, lx, lz, ly] of legDefs) {
    const legPivot = new THREE.Group();
    legPivot.position.set(lx, ly, lz);
    bodyPivot.add(legPivot);

    const upper = mesh(catGeo.small, furMat, 0.075, 0.2, 0.075, 0, -0.1, 0);
    legPivot.add(upper);
    const paw = mesh(catGeo.small, furDarkMat, 0.085, 0.05, 0.085, 0, -0.21, 0);
    legPivot.add(paw);

    parts.legs[name] = legPivot;
  }

  return { group, parts };
}

const fishColorSets = [
  { body: 0xff7043, belly: 0xffccbc, fin: 0xe64a19 },
  { body: 0x4fc3f7, belly: 0xe1f5fe, fin: 0x0288d1 },
  { body: 0xffcc58, belly: 0xfff9c4, fin: 0xf9a825 },
  { body: 0x8575cd, belly: 0xd1c4e9, fin: 0x5e35b1 }
];

const fishGeo = {
  bodyBox: new THREE.BoxGeometry(1, 1, 1),
  small: new THREE.BoxGeometry(1, 1, 1)
};

function buildFishMesh(colorSet) {
  const group = new THREE.Group();
  const parts = {};

  const bodyMat = new THREE.MeshLambertMaterial({ color: colorSet.body });
  const bellyMat = new THREE.MeshLambertMaterial({ color: colorSet.belly });
  const finMat = new THREE.MeshLambertMaterial({ color: colorSet.fin });
  const eyeMat = new THREE.MeshLambertMaterial({ color: 0x1a1310 });

  const mesh = (geo, mat, sx, sy, sz, x, y, z) => {
    const m = new THREE.Mesh(geo, mat);
    m.scale.set(sx, sy, sz);
    m.position.set(x, y, z);
    return m;
  };

  const bodyPivot = new THREE.Group();
  group.add(bodyPivot);
  parts.bodyPivot = bodyPivot;

  const torso = mesh(fishGeo.bodyBox, bodyMat, 0.2, 0.16, 0.68, 0, 0, 0);
  bodyPivot.add(torso);
  parts.torso = torso;

  const belly = mesh(fishGeo.small, bellyMat, 0.15, 0.08, 0.56, 0, -0.06, 0.02);
  bodyPivot.add(belly);

  const eyeL = mesh(fishGeo.small, eyeMat, 0.03, 0.03, 0.03, -0.09, 0.03, 0.32);
  bodyPivot.add(eyeL);
  const eyeR = mesh(fishGeo.small, eyeMat, 0.03, 0.03, 0.03, 0.09, 0.03, 0.32);
  bodyPivot.add(eyeR);

  const dorsalFin = mesh(fishGeo.small, finMat, 0.03, 0.1, 0.24, 0, 0.12, -0.04);
  bodyPivot.add(dorsalFin);

  const finL = mesh(fishGeo.small, finMat, 0.1, 0.03, 0.1, -0.13, -0.02, 0.1);
  finL.rotation.z = 0.3;
  bodyPivot.add(finL);
  const finR = mesh(fishGeo.small, finMat, 0.1, 0.03, 0.1, 0.13, -0.02, 0.1);
  finR.rotation.z = -0.3;
  bodyPivot.add(finR);

  const tailPivot = new THREE.Group();
  tailPivot.position.set(0, 0, -0.26);
  bodyPivot.add(tailPivot);
  parts.tailPivot = tailPivot;

  const tail = mesh(fishGeo.small, finMat, 0.03, 0.18, 0.12, 0, 0, -0.12);
  tailPivot.add(tail);

  return { group, parts };
}

const MOB_HIT_RADIUS = 0.6;
const MOB_HIT_RADIUS_SQ = MOB_HIT_RADIUS * MOB_HIT_RADIUS;
const MOB_DAMAGE_PER_HIT = 1;
const MOB_KNOCKBACK_SPEED = 4.5;
const MOB_HEALTHBAR_VISIBLE_TIME = 1.6;
const MOB_FLASH_TIME = 0.2;

function createHealthBarSprite() {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 10;
  const ctx = canvas.getContext("2d");
  const texture = new THREE.CanvasTexture(canvas);
  texture.magFilter = THREE.NearestFilter;
  texture.minFilter = THREE.NearestFilter;

  const material = new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(0.7, 0.11, 1);
  sprite.renderOrder = 999;
  sprite.visible = false;
  sprite._canvas = canvas;
  sprite._ctx = ctx;
  sprite._texture = texture;
  return sprite;
}

function redrawHealthBar(sprite, ratio) {
  const ctx = sprite._ctx;
  const w = sprite._canvas.width, h = sprite._canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "rgba(20,20,20,0.85)";
  ctx.fillRect(0, 0, w, h);
  const innerW = Math.max(0, Math.round((w - 4) * ratio));
  ctx.fillStyle = ratio > 0.5 ? "#4caf50" : ratio > 0.25 ? "#ffb300" : "#e53935";
  ctx.fillRect(2, 2, innerW, h - 4);
  sprite._texture.needsUpdate = true;
}

function initMobHealth(mob, maxHp, heightOffset) {
  mob.hp = maxHp;
  mob.maxHp = maxHp;
  mob.knockbackX = 0;
  mob.knockbackZ = 0;
  mob.hitFlashTimer = 0;
  mob.healthBarTimer = 0;
  mob.healthBarOffset = heightOffset;
  mob.healthBar = createHealthBarSprite();
  mob.mesh.add(mob.healthBar);
  mob.healthBar.position.set(0, heightOffset, 0);
}

function giveFishToPlayer() {
  return addToInventory("fish", 1) === 0;
}

function damageMob(mob, fromX, fromZ) {
  if (!mob || mob.hp === undefined) return false;

  if (window.catcraftMobHit) window.catcraftMobHit(mob.netId);
  mob.hp = Math.max(0, mob.hp - MOB_DAMAGE_PER_HIT);
  mob.timeSinceHit = 0;
  mob.healthBarTimer = MOB_HEALTHBAR_VISIBLE_TIME;
  mob.hitFlashTimer = MOB_FLASH_TIME;
  redrawHealthBar(mob.healthBar, mob.hp / mob.maxHp);
  mob.healthBar.visible = true;

  let awayX = mob.x - fromX;
  let awayZ = mob.z - fromZ;
  const len = Math.hypot(awayX, awayZ) || 1;
  awayX /= len; awayZ /= len;
  mob.knockbackX = awayX * MOB_KNOCKBACK_SPEED;
  mob.knockbackZ = awayZ * MOB_KNOCKBACK_SPEED;

  return true;
}

const MOB_HP_REGEN_DELAY = 4;
const MOB_HP_REGEN_PER_SEC = 0.03;

function updateMobHitEffects(mob, dtSeconds) {
  if (mob.hitFlashTimer > 0) {
    mob.hitFlashTimer = Math.max(0, mob.hitFlashTimer - dtSeconds);
  }
  if (mob.healthBarTimer > 0) {
    mob.healthBarTimer = Math.max(0, mob.healthBarTimer - dtSeconds);
    if (mob.healthBarTimer === 0) mob.healthBar.visible = false;
  }
  if (mob.healthBar.visible) {
    mob.healthBar.quaternion.copy(camera.quaternion);
  }

  if (mob.hp !== undefined && mob.hp < mob.maxHp) {
    mob.timeSinceHit = (mob.timeSinceHit || 0) + dtSeconds;
    if (mob.timeSinceHit > MOB_HP_REGEN_DELAY) {
      mob.hp = Math.min(mob.maxHp, mob.hp + MOB_HP_REGEN_PER_SEC * dtSeconds);
      if (mob.healthBar.visible) redrawHealthBar(mob.healthBar, mob.hp / mob.maxHp);
    }
  }

  mob.knockbackX = THREE.MathUtils.lerp(mob.knockbackX, 0, Math.min(1, dtSeconds * 6));
  mob.knockbackZ = THREE.MathUtils.lerp(mob.knockbackZ, 0, Math.min(1, dtSeconds * 6));
  if (Math.abs(mob.knockbackX) < 0.02) mob.knockbackX = 0;
  if (Math.abs(mob.knockbackZ) < 0.02) mob.knockbackZ = 0;
}

function findFishNear(x, y, z) {
  const cx = x + 0.5, cz = z + 0.5;
  let best = null, bestDistSq = MOB_HIT_RADIUS_SQ;

  for (let i = 0, len = fishes.length; i < len; i++) {
    const fish = fishes[i];
    if (fish.hp !== undefined && fish.hp <= 0) continue;
    const dx = fish.x - cx;
    const dy = fish.y - y - 0.2;
    const dz = fish.z - cz;
    const distSq = dx * dx + dy * dy * 0.4 + dz * dz;
    if (distSq < bestDistSq) {
      bestDistSq = distSq;
      best = fish;
    }
  }

  return best;
}

const terrainHeightCache = new Map();
const TERRAIN_HEIGHT_CACHE_LIMIT = 16384;

function getHeight(x, z) {
  const cacheKey = x + "," + z;
  const cached = terrainHeightCache.get(cacheKey);
  if (cached !== undefined) return cached;

  const sx = x + seed;
  const sz = z + seed;
  const heightMultiplier = 1 + Math.sin(sx / 80) * 0.5 + Math.cos(sz / 80) * 0.5;
  const base = (
    Math.sin(sx / 30) * 7 +
    Math.cos(sz / 30) * 7 +
    Math.sin(sx / 10) * 2 +
    Math.cos(sz / 10) * 2 +
    Math.sin(sx / 4) * 0.5 +
    Math.cos(sz / 4) * 0.5
  ) * heightMultiplier;
  const result = Math.floor(Math.max(minHeight - 10, Math.min(maxHeight, base + 12)));

  if (terrainHeightCache.size >= TERRAIN_HEIGHT_CACHE_LIMIT) terrainHeightCache.clear();
  terrainHeightCache.set(cacheKey, result);
  return result;
}

const TUNDRA_THRESHOLD = -0.8;
function isColdAt(x, z) {
  return Math.sin((x + seed) / 80) + Math.cos((z + seed) / 80) < TUNDRA_THRESHOLD;
}

function getBiome(x, z, knownHeight) {
  const h = knownHeight === undefined ? getHeight(x, z) : knownHeight;
  if (h < waterLevel) return "ocean";
  if (h > 30) return "mountains";
  let n = Math.sin((x + seed) / 80) + Math.cos((z + seed) / 80);
  if (h < waterLevel + 3 && n > -0.4 && n < 0.4) return "beach";
  if (isColdAt(x, z)) return "tundra";
  if (n < -0.2) return "plains";
  return "forest";
}

function caveNoise(x, y, z) {
  const a = Math.sin((x + seed) * 0.21) + Math.cos((y - seed) * 0.28) + Math.sin((z + seed) * 0.19);
  const b = Math.sin((x - y + seed) * 0.13) + Math.cos((y + z - seed) * 0.17);
  const c = rand(x * 0.31 + y, z * 0.37 - y) * 2 - 1;
  return (a + b) / 4 + c * 0.15;
}

function isCaveAt(x, y, z, knownSurface) {
  if (y <= minHeight + 1) return false;
  const surface = knownSurface !== undefined ? knownSurface : getHeight(x, z);
  if (y > surface - 3) return false;
  return caveNoise(x, y, z) > 0.55;
}

let chunks = {};
const placedBlocks = new Map();
const placedBlocksByChunk = new Map();
let maxPlacedY = minHeight;
const mobGroundCache = new Map();
const blockSolidityCache = new Map();
const lightOpaqueCache = new Map();
const solidBlocks = new Set();

function invalidateMobGroundCacheAt(x, z) {
  const columnKey = x + "," + z;
  mobGroundCache.delete(columnKey + ",fox");
  mobGroundCache.delete(columnKey + ",cat");
}

const catcraftDirtyBlocks = new Set();
function setPlacedBlock(key, type) {
  placedBlocks.set(key, type);
  catcraftDirtyBlocks.add(key);
  blockSolidityCache.delete(key);
  lightOpaqueCache.delete(key);

  const comma1 = key.indexOf(",");
  const comma2 = key.indexOf(",", comma1 + 1);
  const x = Number(key.slice(0, comma1));
  const y = Number(key.slice(comma1 + 1, comma2));
  const z = Number(key.slice(comma2 + 1));
  const chunkKey = Math.floor(x / chunkSize) + "," + Math.floor(z / chunkSize);
  if (y > maxPlacedY) maxPlacedY = y;

  let keys = placedBlocksByChunk.get(chunkKey);
  if (!keys) {
    keys = new Set();
    placedBlocksByChunk.set(chunkKey, keys);
  }
  keys.add(key);
  invalidateMobGroundCacheAt(x, z);
}

const treeBlocks = new Set();
const waterBlocksGlobal = new Set();

const LIGHT_MARGIN = 8;
const LIGHT_DECAY = 2;
const LIGHT_MAX = 15;
const LIGHT_MIN_BRIGHTNESS = 0.015;
const LIGHT_W = chunkSize + LIGHT_MARGIN * 2;
const LIGHT_H = maxHeight - minHeight + 1;
const LIGHT_BRIGHTNESS = (() => {
  const t = new Float32Array(LIGHT_MAX + 1);
  for (let l = 0; l <= LIGHT_MAX; l++) {
    t[l] = Math.max(LIGHT_MIN_BRIGHTNESS, Math.pow(0.8, LIGHT_MAX - l));
  }
  return t;
})();

const lightCache = new Map();
const LIGHT_CACHE_LIMIT = 60;
let currentLight = null;

function spreadLight(buf, queue, x0, z0, skyOnly, tops) {
  const W = LIGHT_W, WW = W * W;
  for (let head = 0; head < queue.length; head++) {
    const i = queue[head];
    const next = buf[i] - LIGHT_DECAY;
    if (next <= 0) continue;

    const ly = Math.floor(i / WW);
    const rem = i - ly * WW;
    const lz = Math.floor(rem / W);
    const lx = rem - lz * W;
    const y = ly + minHeight;

    for (let d = 0; d < 6; d++) {
      let nlx = lx, nlz = lz, ny = y;
      if (d === 0) nlx++; else if (d === 1) nlx--;
      else if (d === 2) nlz++; else if (d === 3) nlz--;
      else if (d === 4) ny++; else ny--;

      if (nlx < 0 || nlz < 0 || nlx >= W || nlz >= W || ny < minHeight || ny > maxHeight) continue;
      const ni = ((ny - minHeight) * W + nlz) * W + nlx;
      if (buf[ni] >= next) continue;
      if (skyOnly && ny >= tops[nlz * W + nlx]) continue;
      if (isLightOpaque(x0 + nlx, ny, z0 + nlz)) continue;
      buf[ni] = next;
      queue.push(ni);
    }
  }
}

function computeLightField(cx, cz) {
  const W = LIGHT_W;
  const x0 = cx * chunkSize - LIGHT_MARGIN;
  const z0 = cz * chunkSize - LIGHT_MARGIN;
  const sky = new Uint8Array(W * W * LIGHT_H);
  const block = new Uint8Array(W * W * LIGHT_H);
  const tops = new Int16Array(W * W);

  for (let lz = 0; lz < W; lz++) {
    for (let lx = 0; lx < W; lx++) {
      const x = x0 + lx, z = z0 + lz;
      let y = Math.min(maxHeight, Math.max(maxPlacedY, getHeight(x, z) + 14));
      while (y >= minHeight && !isLightOpaque(x, y, z)) y--;
      tops[lz * W + lx] = y;
    }
  }

  const queue = [];
  const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  for (let lz = 0; lz < W; lz++) {
    for (let lx = 0; lx < W; lx++) {
      const top = tops[lz * W + lx];
      if (top <= minHeight) continue;
      for (const [dx, dz] of dirs) {
        const nlx = lx + dx, nlz = lz + dz;
        if (nlx < 0 || nlz < 0 || nlx >= W || nlz >= W) continue;
        const ntop = tops[nlz * W + nlx];
        for (let y = Math.max(ntop + 1, minHeight); y < top; y++) {
          if (isLightOpaque(x0 + lx, y, z0 + lz)) continue;
          const i = ((y - minHeight) * W + lz) * W + lx;
          if (sky[i] < LIGHT_MAX - LIGHT_DECAY) {
            sky[i] = LIGHT_MAX - LIGHT_DECAY;
            queue.push(i);
          }
        }
      }
    }
  }
  spreadLight(sky, queue, x0, z0, true, tops);

  const torchQueue = [];
  for (let dcz = -1; dcz <= 1; dcz++) {
    for (let dcx = -1; dcx <= 1; dcx++) {
      const keys = placedBlocksByChunk.get((cx + dcx) + "," + (cz + dcz));
      if (!keys) continue;
      for (const key of keys) {
        if (!Blocks.get(placedBlocks.get(key))?.emitsLight) continue;
        const parts = key.split(",");
        const lx = Number(parts[0]) - x0;
        const y = Number(parts[1]);
        const lz = Number(parts[2]) - z0;
        if (lx < 0 || lz < 0 || lx >= W || lz >= W || y < minHeight || y > maxHeight) continue;
        const i = ((y - minHeight) * W + lz) * W + lx;
        block[i] = LIGHT_MAX;
        torchQueue.push(i);
      }
    }
  }
  if (torchQueue.length) spreadLight(block, torchQueue, x0, z0, false, tops);

  return { x0, z0, sky, block, tops };
}

function getLightField(cx, cz) {
  const key = cx + "," + cz;
  let field = lightCache.get(key);
  if (!field) {
    field = computeLightField(cx, cz);
    if (lightCache.size >= LIGHT_CACHE_LIMIT) {
      lightCache.delete(lightCache.keys().next().value);
    }
    lightCache.set(key, field);
  }
  return field;
}

function lightBrightnessAt(x, y, z) {
  const f = currentLight;
  if (!f) return 1;
  const lx = x - f.x0, lz = z - f.z0;
  if (lx < 0 || lz < 0 || lx >= LIGHT_W || lz >= LIGHT_W || y > maxHeight) return 1;
  if (y < minHeight) return LIGHT_BRIGHTNESS[0];
  if (y > f.tops[lz * LIGHT_W + lx]) return 1;
  const i = ((y - minHeight) * LIGHT_W + lz) * LIGHT_W + lx;
  return LIGHT_BRIGHTNESS[Math.max(f.sky[i], f.block[i])];
}

let caveFogLight = 1;
let caveFogTarget = 1;
let caveFogTimer = 0;
function applyCaveFog(dtSeconds) {
  caveFogTimer -= dtSeconds;
  if (caveFogTimer <= 0) {
    caveFogTimer = 0.2;
    const x = Math.floor(camera.position.x);
    const y = Math.floor(camera.position.y);
    const z = Math.floor(camera.position.z);
    const field = lightCache.get(Math.floor(x / chunkSize) + "," + Math.floor(z / chunkSize));
    if (field) {
      const prev = currentLight;
      currentLight = field;
      caveFogTarget = lightBrightnessAt(x, y, z);
      currentLight = prev;
    }
  }
  caveFogLight += (caveFogTarget - caveFogLight) * Math.min(1, dtSeconds * 3);
  scene.fog.color.multiplyScalar(caveFogLight);
}

function faceBrightness(x, y, z, dx, dy, dz) {
  return Math.max(lightBrightnessAt(x + dx, y + dy, z + dz), lightBrightnessAt(x, y, z));
}

function invalidateLightAround(x, z) {
  const cx = Math.floor(x / chunkSize), cz = Math.floor(z / chunkSize);
  lightCache.delete(cx + "," + cz);
  for (let dcz = -1; dcz <= 1; dcz++) {
    for (let dcx = -1; dcx <= 1; dcx++) {
      if (dcx === 0 && dcz === 0) continue;
      const ncx = cx + dcx, ncz = cz + dcz;
      const dX = Math.max(0, ncx * chunkSize - x, x - (ncx * chunkSize + chunkSize - 1));
      const dZ = Math.max(0, ncz * chunkSize - z, z - (ncz * chunkSize + chunkSize - 1));
      if (Math.max(dX, dZ) > LIGHT_MARGIN) continue;
      const nKey = ncx + "," + ncz;
      lightCache.delete(nKey);
      if (chunks[nKey]) dirtyWaterChunks.add(nKey);
    }
  }
}

const waterLevels = new Map();
const WATER_MAX_SPREAD = 4;
const WATER_TICK_INTERVAL = 0.5;
const WATER_MAX_UPDATES_PER_TICK = 16;
let waterTickTimer = WATER_TICK_INTERVAL;
const dirtyWaterChunks = new Set();
const waterRecheckQueue = new Set();
const waterFlowQueue = [];
let waterFlowQueueHead = 0;
const waterFlowQueued = new Set();
let dirtyWaterFrameCounter = 0;

function enqueueWaterFlow(key) {
  if (!waterFlowQueued.has(key) && waterLevels.has(key)) {
    waterFlowQueued.add(key);
    waterFlowQueue.push(key);
  }
}

function markChunkDirtyAt(x, z) {
  const cx = Math.floor(x / chunkSize);
  const cz = Math.floor(z / chunkSize);
  dirtyWaterChunks.add(cx + "," + cz);
}

function scheduleWaterRecheck(x, y, z) {
  let nKey = blockKey(x + 1, y, z);
  if (waterLevels.has(nKey)) { waterRecheckQueue.add(nKey); enqueueWaterFlow(nKey); }
  nKey = blockKey(x - 1, y, z);
  if (waterLevels.has(nKey)) { waterRecheckQueue.add(nKey); enqueueWaterFlow(nKey); }
  nKey = blockKey(x, y, z + 1);
  if (waterLevels.has(nKey)) { waterRecheckQueue.add(nKey); enqueueWaterFlow(nKey); }
  nKey = blockKey(x, y, z - 1);
  if (waterLevels.has(nKey)) { waterRecheckQueue.add(nKey); enqueueWaterFlow(nKey); }
  nKey = blockKey(x, y + 1, z);
  if (waterLevels.has(nKey)) { waterRecheckQueue.add(nKey); enqueueWaterFlow(nKey); }
}

function isFreeForWaterFlow(x, y, z) {
  if (y < minHeight || y >= maxHeight) return false;
  const key = blockKey(x, y, z);
  if (waterBlocksGlobal.has(key)) return false;
  const placed = placedBlocks.get(key);
  if (placed && placed !== "air") return false;
  if (!placed) {
    if (treeBlocks.has(key)) return false;
    const surface = getHeight(x, z);
    if (y < surface && !isCaveAt(x, y, z, surface)) return false;
    if (solidBlocks.has(key)) return false;
  }
  return true;
}

function hasWaterSupport(x, y, z, level) {
  if (level === 0) return true;

  const aboveKey = blockKey(x, y + 1, z);
  if (waterLevels.has(aboveKey)) return true;

  let nLevel = waterLevels.get(blockKey(x + 1, y, z));
  if (nLevel !== undefined && nLevel < level) return true;
  nLevel = waterLevels.get(blockKey(x - 1, y, z));
  if (nLevel !== undefined && nLevel < level) return true;
  nLevel = waterLevels.get(blockKey(x, y, z + 1));
  if (nLevel !== undefined && nLevel < level) return true;
  nLevel = waterLevels.get(blockKey(x, y, z - 1));
  if (nLevel !== undefined && nLevel < level) return true;
  return false;
}

function processWaterRecheckQueue(updatesBudget) {
  if (waterRecheckQueue.size === 0) return updatesBudget;

  let checksLeft = 24;
  for (const key of waterRecheckQueue) {
    if (checksLeft <= 0 || updatesBudget <= 0) break;
    waterRecheckQueue.delete(key);
    checksLeft--;

    const level = waterLevels.get(key);
    if (level === undefined) continue;

    const comma1 = key.indexOf(",");
    const comma2 = key.indexOf(",", comma1 + 1);
    const x = Number(key.slice(0, comma1));
    const y = Number(key.slice(comma1 + 1, comma2));
    const z = Number(key.slice(comma2 + 1));
    if (!hasWaterSupport(x, y, z, level)) {
      waterBlocksGlobal.delete(key);
      waterLevels.delete(key);
      waterFlowQueued.delete(key);
      setPlacedBlock(key, "air");
      markChunkDirtyAt(x, z);
      updatesBudget--;
      scheduleWaterRecheck(x, y, z);
    }
  }
  return updatesBudget;
}

function tickWaterSimulation() {
  let updatesLeft = WATER_MAX_UPDATES_PER_TICK;
  updatesLeft = processWaterRecheckQueue(updatesLeft);

  let sourcesLeft = 24;
  while (sourcesLeft > 0 && updatesLeft > 0 && waterFlowQueueHead < waterFlowQueue.length) {
    const key = waterFlowQueue[waterFlowQueueHead++];
    waterFlowQueued.delete(key);
    sourcesLeft--;

    const level = waterLevels.get(key);
    if (level === undefined) continue;

    const comma1 = key.indexOf(",");
    const comma2 = key.indexOf(",", comma1 + 1);
    const x = Number(key.slice(0, comma1));
    const y = Number(key.slice(comma1 + 1, comma2));
    const z = Number(key.slice(comma2 + 1));

    if (isFreeForWaterFlow(x, y - 1, z)) {
      setWaterFlow(x, y - 1, z, Math.min(level, WATER_MAX_SPREAD - 1));
      updatesLeft--;
      continue;
    }

    if (level < WATER_MAX_SPREAD) {
      if (updatesLeft > 0 && isFreeForWaterFlow(x + 1, y, z)) {
        setWaterFlow(x + 1, y, z, level + 1); updatesLeft--;
      }
      if (updatesLeft > 0 && isFreeForWaterFlow(x - 1, y, z)) {
        setWaterFlow(x - 1, y, z, level + 1); updatesLeft--;
      }
      if (updatesLeft > 0 && isFreeForWaterFlow(x, y, z + 1)) {
        setWaterFlow(x, y, z + 1, level + 1); updatesLeft--;
      }
      if (updatesLeft > 0 && isFreeForWaterFlow(x, y, z - 1)) {
        setWaterFlow(x, y, z - 1, level + 1); updatesLeft--;
      }
    }
  }

  if (waterFlowQueueHead > 256 && waterFlowQueueHead * 2 > waterFlowQueue.length) {
    waterFlowQueue.splice(0, waterFlowQueueHead);
    waterFlowQueueHead = 0;
  }
}

function processDirtyWaterChunks() {
  if (dirtyWaterChunks.size === 0) return;
  if (++dirtyWaterFrameCounter < 6) return;
  dirtyWaterFrameCounter = 0;

  const iter = dirtyWaterChunks.values();
  const next = iter.next();
  if (next.done) return;
  const chunkKey = next.value;
  dirtyWaterChunks.delete(chunkKey);

  if (!chunks[chunkKey]) return;
  const comma = chunkKey.indexOf(",");
  const ccx = Number(chunkKey.slice(0, comma));
  const ccz = Number(chunkKey.slice(comma + 1));
  removeChunkMesh(chunkKey);
  generateChunk(ccx, ccz);
}

function setWaterFlow(x, y, z, level) {
  const key = blockKey(x, y, z);
  waterBlocksGlobal.add(key);
  waterLevels.set(key, level);
  enqueueWaterFlow(key);
  setPlacedBlock(key, "water");
  markChunkDirtyAt(x, z);
}

function updateWaterSimulation(dtSeconds) {
  waterTickTimer -= dtSeconds;
  if (waterTickTimer > 0) return;
  waterTickTimer = WATER_TICK_INTERVAL;
  tickWaterSimulation();
}

const blockTypeSets = {};
function getBlockTypeSet(type) {
  let s = blockTypeSets[type];
  if (!s) { s = new Set(); blockTypeSets[type] = s; }
  return s;
}

function getChunk(x, z) {
  const cx = Math.floor(x / chunkSize);
  const cz = Math.floor(z / chunkSize);
  return chunks[cx + "," + cz];
}

function pushBlock(blocks, type, x, y, z) {

  if (placedBlocks.has(blockKey(x, y, z))) return;
  blocks[type].push([x, y, z]);
  const key = blockKey(x, y, z);
  if (type === "water") {
    waterBlocksGlobal.add(key);
    if (!waterLevels.has(key)) waterLevels.set(key, 0);
    enqueueWaterFlow(key);
  }
  else getBlockTypeSet(type).add(key);
}

function geneteTree(blocks, x, y, z) {

  const treeType = rand(x + 10, z + 10);

  if (treeType < 0.4) {

    generateSpruce(blocks, x, y, z, 7 + Math.floor(rand(x, z) * 3));
  } else if (treeType < 0.7) {

    generateSpruce(blocks, x, y, z, 5 + Math.floor(rand(x, z) * 2));
  } else {

    generatePine(blocks, x, y, z, 8 + Math.floor(rand(x, z) * 4));
  }
}

function generateSpruce(blocks, x, y, z, height) {

  const spruceHeight = 7;
  for (let i = 0; i < spruceHeight; i++) {
    const ty = y + i;
    pushBlock(blocks, "log", x, ty, z);
    solidBlocks.add(blockKey(x, ty, z));
    treeBlocks.add(blockKey(x, ty, z));
  }

  const addNarrowLayer = (ly) => {
    const points = [[x + 1, ly, z], [x - 1, ly, z], [x, ly, z + 1], [x, ly, z - 1]];
    for (const [lx, ly, lz] of points) {
      pushBlock(blocks, "leaves", lx, ly, lz);
      solidBlocks.add(blockKey(lx, ly, lz));
      treeBlocks.add(blockKey(lx, ly, lz));
    }
  };

  const addWideLayer = (ly, radius) => {
    for (let dx = -radius; dx <= radius; dx++) {
      for (let dz = -radius; dz <= radius; dz++) {
        if (Math.abs(dx) + Math.abs(dz) <= radius + 1) {
          if (dx === 0 && dz === 0) continue;
          pushBlock(blocks, "leaves", x + dx, ly, z + dz);
          solidBlocks.add(blockKey(x + dx, ly, z + dz));
          treeBlocks.add(blockKey(x + dx, ly, z + dz));
        }
      }
    }
  };

  addNarrowLayer(y + 1);

  addWideLayer(y + 2, 2);

  addNarrowLayer(y + 3);

  addWideLayer(y + 4, 2);

  addNarrowLayer(y + 5);

  addWideLayer(y + 6, 1);

  const topY = y + 7;
  pushBlock(blocks, "leaves", x, topY, z);
  solidBlocks.add(blockKey(x, topY, z));
  treeBlocks.add(blockKey(x, topY, z));
}

function generatePine(blocks, x, y, z, height) {

  for (let i = 0; i < height; i++) {
    const ty = y + i;
    pushBlock(blocks, "log", x, ty, z);
    solidBlocks.add(blockKey(x, ty, z));
    treeBlocks.add(blockKey(x, ty, z));
  }

  const crownStart = height - 3;
  for (let dy = crownStart; dy <= height; dy++) {
    const ly = y + dy;

    const radius = (dy === crownStart + 1) ? 2 : 1;

    for (let dx = -radius; dx <= radius; dx++) {
      for (let dz = -radius; dz <= radius; dz++) {
        if (Math.abs(dx) + Math.abs(dz) <= radius + 1) {
          if (dx === 0 && dz === 0 && dy < height) continue;

          const lx = x + dx;
          const lz = z + dz;
          pushBlock(blocks, "leaves", lx, ly, lz);
          solidBlocks.add(blockKey(lx, ly, lz));
          treeBlocks.add(blockKey(lx, ly, lz));
        }
      }
    }
  }
}

const CUBE_FACES = [
  { dir: [1, 0, 0],  verts: [[0.5,-0.5,-0.5],[0.5,-0.5,0.5],[0.5,0.5,0.5],[0.5,0.5,-0.5]] },
  { dir: [-1, 0, 0], verts: [[-0.5,-0.5,0.5],[-0.5,-0.5,-0.5],[-0.5,0.5,-0.5],[-0.5,0.5,0.5]] },
  { dir: [0, 1, 0],  verts: [[-0.5,0.5,-0.5],[0.5,0.5,-0.5],[0.5,0.5,0.5],[-0.5,0.5,0.5]] },
  { dir: [0, -1, 0], verts: [[-0.5,-0.5,0.5],[0.5,-0.5,0.5],[0.5,-0.5,-0.5],[-0.5,-0.5,-0.5]] },
  { dir: [0, 0, 1],  verts: [[0.5,-0.5,0.5],[-0.5,-0.5,0.5],[-0.5,0.5,0.5],[0.5,0.5,0.5]] },
  { dir: [0, 0, -1], verts: [[-0.5,-0.5,-0.5],[0.5,-0.5,-0.5],[0.5,0.5,-0.5],[-0.5,0.5,-0.5]] }
];

function buildWaterMesh(waterCoords, waterSet) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const colors = [];
  const indices = [];

  const faces = CUBE_FACES;

  let vertCount = 0;

  for (const [x, y, z] of waterCoords) {
    for (const face of faces) {
      const [dx, dy, dz] = face.dir;
      const neighborKey = blockKey(x + dx, y + dy, z + dz);
      const neighborIsWater = waterSet.has(neighborKey);

      if (neighborIsWater) continue;

      const bright = faceBrightness(x, y, z, dx, dy, dz);
      for (const v of face.verts) {
        positions.push(x + 0.5 + v[0], y + 0.5 + v[1], z + 0.5 + v[2]);
        normals.push(dx, dy, dz);
        colors.push(bright, bright, bright);
      }
      uvs.push(0, 0, 1, 0, 1, 1, 0, 1);

      indices.push(
        vertCount, vertCount + 2, vertCount + 1,
        vertCount, vertCount + 3, vertCount + 2
      );
      vertCount += 4;
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);

  return new THREE.Mesh(geometry, materials.water);
}

function buildShapeMesh(coords, boxes, blockType, material) {
  const positions = [], normals = [], uvs = [], colors = [], indices = [];

  for (const [X, Y, Z] of coords) {
    const bright = faceBrightness(X, Y, Z, 0, 0, 0);
    for (const [x0, y0, z0, x1, y1, z1, skipBottom, skipTop] of boxes) {
      for (const face of CUBE_FACES) {
        const [dx, dy, dz] = face.dir;
        if (dy === -1 && skipBottom) continue;
        if (dy === 1 && skipTop) continue;

        const base = positions.length / 3;
        for (const v of face.verts) {
          const lx = v[0] > 0 ? x1 : x0;
          const ly = v[1] > 0 ? y1 : y0;
          const lz = v[2] > 0 ? z1 : z0;
          positions.push(X + lx, Y + ly, Z + lz);
          normals.push(dx, dy, dz);
          colors.push(bright, bright, bright);
          if (dx !== 0) uvs.push(lz, ly);
          else if (dy !== 0) uvs.push(lx, lz);
          else uvs.push(lx, ly);
        }
        indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
      }
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);

  const mesh = new THREE.Mesh(geometry, material);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  mesh.userData.blockType = blockType;
  return mesh;
}

function isStairsType(type) {
  return Blocks.isStairs(type);
}

function buildStairsMesh(type, coords) {
  const { base } = Blocks.get(type);
  const geo = Blocks.geometry(type);
  const boxes = [
    [...geo.base, false, false],
    [...geo.backHalf[Blocks.stairsDir(type)], true, false]
  ];
  return buildShapeMesh(coords, boxes, base, materials[base]);
}

function stairTopHeight(type, fx, fz) {
  switch (type.slice(-2)) {
    case "px": return fx >= 0.5 ? 1 : 0.5;
    case "nx": return fx < 0.5 ? 1 : 0.5;
    case "pz": return fz >= 0.5 ? 1 : 0.5;
    default: return fz < 0.5 ? 1 : 0.5;
  }
}

const stairsLookDir = new THREE.Vector3();
function buildThinMeshes(type, coords) {
  const meshes = Blocks.parts(type).map(({ block, boxes }) => {
    const mesh = buildShapeMesh(coords, boxes, type, materials[block]);
    mesh.castShadow = Blocks.get(block).castShadow !== false;
    mesh.userData.thin = true;
    return mesh;
  });
  if (Blocks.get(type).model === "bed") meshes.push(buildBedTopMesh(type, coords));
  return meshes;
}

function buildBedTopMesh(type, coords) {
  const { item, dir, half } = Blocks.variant(type);
  const turn = { pz: (x, z) => [x, z], nz: (x, z) => [1 - x, 1 - z], px: (x, z) => [z, 1 - x], nx: (x, z) => [1 - z, x] }[dir];
  const positions = [], uvs = [], indices = [];
  for (const [bx, by, bz] of coords) {
    const i = positions.length / 3;
    for (const [x, z] of [[0, 0], [0, 1], [1, 1], [1, 0]]) {
      const [rx, rz] = turn(x, z);
      positions.push(bx + rx, by + 0.542, bz + rz);
      uvs.push(1 - x, (z + (half === "head" ? 1 : 0)) / 2);
    }
    indices.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, materials[item + "Top"]);
  mesh.userData.blockType = type;
  mesh.userData.thin = true;
  return mesh;
}

function partnerPos(type, x, y, z) {
  const { dir, half } = Blocks.variant(type);
  if (Blocks.get(type).model === "door") return [x, doorPartnerY(type, y), z];
  const [dx, dz] = { px: [1, 0], nx: [-1, 0], pz: [0, 1], nz: [0, -1] }[dir];
  const s = half === "foot" ? 1 : -1;
  return [x + dx * s, y, z + dz * s];
}

let bedSpawn = null;

function bedRespawnPosition() {
  if (!bedSpawn) return null;
  const [bx, by, bz] = bedSpawn;
  if (Blocks.get(placedBlocks.get(blockKey(bx, by, bz)))?.model !== "bed") return null;
  for (const [dx, dz] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]]) {
    const x = bx + dx + 0.5, z = bz + dz + 0.5;
    const ground = getGroundBelow(bx + dx, by + 1, bz + dz);
    const y = ground + PLAYER_EYE_HEIGHT;
    if (Math.abs(ground - by) <= 1 && canMove3D(x, y, z)) return [x, y, z];
  }
  return null;
}

function sleepInBed(x, y, z) {
  bedSpawn = [x, y, z];
  if (window.chatPrint) window.chatPrint("Respawn point set");
  const night = Math.sin(time) < 0;
  if (night) time = Math.ceil((time - 0.3) / (Math.PI * 2)) * Math.PI * 2 + 0.3;
}

function thinHitsPlayer(type, bx, by, bz, x, feetY, z) {
  const half = player.width / 2;
  return Blocks.parts(type).some(({ boxes }) => boxes.some(([x0, y0, z0, x1, y1, z1]) =>
    x + half > bx + x0 && x - half < bx + x1 &&
    z + half > bz + z0 && z - half < bz + z1 &&
    feetY + 1.8 > by + y0 && feetY + 0.001 < by + y1));
}

function thinTopHeight(type, fx, fz) {
  let top = -1;
  for (const { boxes } of Blocks.parts(type)) {
    for (const [x0, , z0, x1, y1, z1] of boxes) {
      if (fx >= x0 && fx <= x1 && fz >= z0 && fz <= z1) top = Math.max(top, y1);
    }
  }
  return top;
}

function doorPartnerY(type, y) {
  return Blocks.variant(type).half === "bottom" ? y + 1 : y - 1;
}

function toggleDoor(x, y, z) {
  const type = placedBlocks.get(blockKey(x, y, z));
  const v = Blocks.variant(type);
  const feetY = camera.position.y - 1.65;
  const halves = [y, doorPartnerY(type, y)].map((hy) => {
    const key = blockKey(x, hy, z), old = placedBlocks.get(key);
    if (Blocks.variant(old)?.item !== v.item) return null;
    const next = v.open ? old.replace("_open_", "_closed_") : old.replace("_closed_", "_open_");
    return { key, hy, old, next };
  }).filter(Boolean);

  if (halves.some((h) => thinHitsPlayer(h.next, x, h.hy, z, camera.position.x, feetY, camera.position.z))) return;

  for (const { key, old, next } of halves) {
    setPlacedBlock(key, next);
    getBlockTypeSet(old).delete(key);
    getBlockTypeSet(next).add(key);
    if (isSolid(next)) solidBlocks.add(key); else solidBlocks.delete(key);
  }
  playBlockSound('place');
  invalidateLightAround(x, z);
  rebuildChunkAtBlock(x, z);
}

function targetCell(hit) {
  const p = hit.point, n = hit.face.normal, d = raycaster.ray.direction;
  const [s, v] = hit.object.userData.thin ? [0.001, d] : [-0.5, n];
  return { x: Math.floor(p.x + v.x * s), y: Math.floor(p.y + v.y * s), z: Math.floor(p.z + v.z * s) };
}

function stairsDirFromCamera() {
  camera.getWorldDirection(stairsLookDir);
  if (Math.abs(stairsLookDir.x) > Math.abs(stairsLookDir.z)) {
    return stairsLookDir.x > 0 ? "px" : "nx";
  }
  return stairsLookDir.z > 0 ? "pz" : "nz";
}

function snowOpenAbove(x, y, z) {
  const f = currentLight;
  if (!f) return false;
  const lx = x - f.x0, lz = z - f.z0;
  if (lx < 0 || lz < 0 || lx >= LIGHT_W || lz >= LIGHT_W) return false;
  if (y < f.tops[lz * LIGHT_W + lx]) return false;
  const covers = Blocks.entries.filter(([, d]) => d.blocksSnowfall).map(([id]) => getBlockTypeSet(id));
  for (let yy = y + 1; yy <= y + 8; yy++) {
    const k = blockKey(x, yy, z);
    if (covers.some((set) => set.has(k)) || waterBlocksGlobal.has(k) || Blocks.get(placedBlocks.get(k))?.model === "slab") return false;
  }
  return true;
}

function buildBlockMesh(type, coords, sameTypeSet) {
  const def = Blocks.get(type);
  const isLog = !!def?.textures.top;
  const groups = isLog ? { side: { pos: [], norm: [], uv: [], col: [], idx: [] }, top: { pos: [], norm: [], uv: [], col: [], idx: [] } } : null;
  let positions = [], normals = [], uvs = [], colors = [], indices = [];
  const snows = [];
  const useSnow = !!def?.snow;
  if (isLog) { groups.top.snow = []; }

  const faces = CUBE_FACES;

  function addFaceToGroup(group, face, x, y, z) {
    const verts = face.verts;
    const baseIdx = group.pos.length / 3;
    const bright = faceBrightness(x, y, z, face.dir[0], face.dir[1], face.dir[2]);
    const logSnow = group.snow && face.dir[1] === 1 && snowOpenAbove(x, y, z) ? (isColdAt(x, z) ? -1 : 1) : 0;
    for (const v of verts) {
      group.pos.push(x + 0.5 + v[0], y + 0.5 + v[1], z + 0.5 + v[2]);
      group.norm.push(face.dir[0], face.dir[1], face.dir[2]);
      group.col.push(bright, bright, bright);
      group.uv.push(0, 0, 1, 0, 1, 1, 0, 1);
      if (group.snow) group.snow.push(logSnow);
    }
    group.idx.push(
      baseIdx, baseIdx + 2, baseIdx + 1,
      baseIdx, baseIdx + 3, baseIdx + 2
    );
  }

  for (const [x, y, z] of coords) {
    const snowOpen = useSnow && snowOpenAbove(x, y, z);
    const snowSign = useSnow && isColdAt(x, z) ? -1 : 1;
    for (let fi = 0; fi < faces.length; fi++) {
      const face = faces[fi];
      const [dx, dy, dz] = face.dir;
      const neighborKey = blockKey(x + dx, y + dy, z + dz);
      if (sameTypeSet.has(neighborKey)) continue;

      if (isLog) {
        if (dy === 1 || dy === -1) {
          addFaceToGroup(groups.top, face, x, y, z);
        } else {
          addFaceToGroup(groups.side, face, x, y, z);
        }
      } else {
        const baseIdx = positions.length / 3;
        const bright = faceBrightness(x, y, z, dx, dy, dz);
        for (const v of face.verts) {
          positions.push(x + 0.5 + v[0], y + 0.5 + v[1], z + 0.5 + v[2]);
          normals.push(dx, dy, dz);
          colors.push(bright, bright, bright);
          uvs.push(0, 0, 1, 0, 1, 1, 0, 1);
          if (useSnow) {
            if (def.snow === "leaves") snows.push(2 * snowSign);
            else if (!snowOpen || dy === -1) snows.push(0);
            else snows.push(dy === 1 || v[1] > 0 ? snowSign : 0);
          }
        }
        indices.push(
          baseIdx, baseIdx + 2, baseIdx + 1,
          baseIdx, baseIdx + 3, baseIdx + 2
        );
      }
    }
  }

  if (isLog) {
    const group = new THREE.Group();
    if (groups.side.pos.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(groups.side.pos, 3));
      geo.setAttribute("normal", new THREE.Float32BufferAttribute(groups.side.norm, 3));
      geo.setAttribute("uv", new THREE.Float32BufferAttribute(groups.side.uv, 2));
      geo.setAttribute("color", new THREE.Float32BufferAttribute(groups.side.col, 3));
      geo.setIndex(groups.side.idx);
      const mesh = new THREE.Mesh(geo, materials[type]);
      group.add(mesh);
    }
    if (groups.top.pos.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(groups.top.pos, 3));
      geo.setAttribute("normal", new THREE.Float32BufferAttribute(groups.top.norm, 3));
      geo.setAttribute("uv", new THREE.Float32BufferAttribute(groups.top.uv, 2));
      geo.setAttribute("color", new THREE.Float32BufferAttribute(groups.top.col, 3));
      geo.setAttribute("aSnow", new THREE.Float32BufferAttribute(groups.top.snow, 1));
      geo.setIndex(groups.top.idx);
      const mesh = new THREE.Mesh(geo, materials[type + "Top"]);
      group.add(mesh);
    }
    return group;
  } else {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    if (useSnow) geometry.setAttribute("aSnow", new THREE.Float32BufferAttribute(snows, 1));
    geometry.setIndex(indices);
    return new THREE.Mesh(geometry, materials[type]);
  }
}

const foxes = [];
const foxSpawnedChunks = new Set();

const FOX_STATE = { WANDER: "wander", IDLE: "idle", SLEEP: "sleep", FLEE: "flee" };

const FOX_SPAWN_CHANCE = 0.5;
const FOX_FLEE_DISTANCE = 6;
const FOX_FLEE_DISTANCE_SQ = FOX_FLEE_DISTANCE * FOX_FLEE_DISTANCE;
const FOX_CALM_DISTANCE = 10;
const FOX_CALM_DISTANCE_SQ = FOX_CALM_DISTANCE * FOX_CALM_DISTANCE;
const FOX_BLOCK_SCARE_RADIUS = 7;
const FOX_BLOCK_SCARE_RADIUS_SQ = FOX_BLOCK_SCARE_RADIUS * FOX_BLOCK_SCARE_RADIUS;

function tryFindFoxSpawnSpot(cx, cz) {

  for (let attempt = 0; attempt < 6; attempt++) {
    const rx = cx * chunkSize + Math.floor(rand(cx * 92.7 + attempt, cz * 13.1) * chunkSize);
    const rz = cz * chunkSize + Math.floor(rand(cx * 5.3, cz * 77.9 + attempt) * chunkSize);

    const groundY = getHeight(rx, rz);
    if (getBiome(rx, rz, groundY) !== "forest") continue;
    const spotKey = blockKey(rx, groundY, rz);

    if (solidBlocks.has(spotKey) || placedBlocks.has(spotKey)) continue;

    return { x: rx + 0.5, y: groundY, z: rz + 0.5 };
  }
  return null;
}

function spawnFox(x, y, z) {
  const built = buildFoxMesh();
  built.group.position.set(x, y, z);
  scene.add(built.group);

  const fox = {
    mesh: built.group,
    parts: built.parts,
    x, y, z,
    yaw: rand(x, z) * Math.PI * 2,
    state: FOX_STATE.IDLE,
    stateTimer: 1 + rand(x + 1, z) * 2,
    wanderDirX: 0,
    wanderDirZ: 0,
    velocityY: 0,
    onGround: true,
    walkPhase: rand(x, z + 5) * 10,
    sleepiness: rand(x + 3, z + 3),
    curlAmount: 0,
    chunkKey: Math.floor(x / chunkSize) + "," + Math.floor(z / chunkSize)
  };
  foxes.push(fox);
  initMobHealth(fox, 6, 0.65);
  return fox;
}

function maybeSpawnFoxInChunk(cx, cz) {
  const key = cx + "," + cz;
  if (foxSpawnedChunks.has(key)) return;
  foxSpawnedChunks.add(key);

  if (rand(cx * 41.1, cz * 71.7) > FOX_SPAWN_CHANCE) return;

  const spot = tryFindFoxSpawnSpot(cx, cz);
  if (!spot) return;

  spawnFox(spot.x, spot.y + 1, spot.z);
}

function despawnFoxesOutsideRange(cx, cz, renderDistance) {
  for (let i = foxes.length - 1; i >= 0; i--) {
    const fox = foxes[i];
    const chunkComma = fox.chunkKey.indexOf(",");
    const fcx = Number(fox.chunkKey.slice(0, chunkComma));
    const fcz = Number(fox.chunkKey.slice(chunkComma + 1));
    if (Math.abs(fcx - cx) > renderDistance || Math.abs(fcz - cz) > renderDistance) {
      scene.remove(fox.mesh);
      foxes.splice(i, 1);
      foxSpawnedChunks.delete(fox.chunkKey);
    }
  }
}

function foxIsBlockSolid(bx, by, bz) {
  if (by < 0) return false;
  const key = blockKey(bx, by, bz);
  const placed = placedBlocks.get(key);

  if (placed === "air") return false;
  if (placed && isSolid(placed)) return true;

  if (!placed) {
    if (treeBlocks.has(key)) return false;
    if (by < getHeight(bx, bz)) return true;
    if (solidBlocks.has(key)) return true;
  }
  return false;
}

function getMobGroundY(x, z, isFox) {
  const bx = Math.floor(x), bz = Math.floor(z);
  const cacheKey = bx + "," + bz + (isFox ? ",fox" : ",cat");
  const cached = mobGroundCache.get(cacheKey);
  if (cached !== undefined) return cached;

  const surfaceY = getHeight(bx, bz);
  let groundY = 0;
  for (let by = maxHeight; by >= 0; by--) {
    const key = blockKey(bx, by, bz);
    const placed = placedBlocks.get(key);

    if (placed === "air") continue;
    if (placed && isSolid(placed)) {
      groundY = by + 1;
      break;
    }

    if (!placed) {
      if (isFox && treeBlocks.has(key)) continue;
      if (by < surfaceY || (!isFox && treeBlocks.has(key)) || solidBlocks.has(key)) {
        groundY = by + 1;
        break;
      }
    }
  }

  if (mobGroundCache.size > 4096) mobGroundCache.clear();
  mobGroundCache.set(cacheKey, groundY);
  return groundY;
}

function foxGroundY(x, z) {
  return getMobGroundY(x, z, true);
}

function foxCanStandAt(x, z) {

  const gy = foxGroundY(x, z);
  return !isBlockSolid(Math.floor(x), gy, Math.floor(z)) && gy > 0;
}

function scareFoxesAt(x, y, z) {
  for (const fox of foxes) {
    const dx = fox.x - x, dz = fox.z - z;
    if (dx * dx + dz * dz <= FOX_BLOCK_SCARE_RADIUS_SQ) {
      fox.state = FOX_STATE.FLEE;
      fox.stateTimer = 2.5 + rand(fox.x, fox.z + y) * 2;
      fox.curlAmount = 0;
      fox.fleeFromX = x;
      fox.fleeFromZ = z;
    }
  }
}

function updateFox(fox, dt, dtSeconds, playerX, playerZ) {
  updateMobHitEffects(fox, dtSeconds);

  const dxPlayer = fox.x - playerX;
  const dzPlayer = fox.z - playerZ;
  const distSqToPlayer = dxPlayer * dxPlayer + dzPlayer * dzPlayer;

  if (fox.state !== FOX_STATE.FLEE && distSqToPlayer < FOX_FLEE_DISTANCE_SQ) {
    fox.state = FOX_STATE.FLEE;
    fox.stateTimer = 2 + rand(fox.x + fox.z, fox.walkPhase) * 1.5;
    fox.curlAmount = 0;
  } else if (fox.state === FOX_STATE.FLEE && distSqToPlayer > FOX_CALM_DISTANCE_SQ) {
    fox.state = FOX_STATE.IDLE;
    fox.stateTimer = 1 + rand(fox.x, fox.z) * 2;
  }

  fox.stateTimer -= dtSeconds;

  if (fox.stateTimer <= 0 && fox.state !== FOX_STATE.FLEE) {

    const roll = rand(fox.x + fox.stateTimer, fox.z);
    const playerNear = distSqToPlayer < FOX_CALM_DISTANCE_SQ;

    if (fox.state === FOX_STATE.SLEEP) {

      fox.state = FOX_STATE.IDLE;
      fox.stateTimer = 1 + roll * 2;
    } else {
      const distNorm = Math.min(1, Math.sqrt(distSqToPlayer) / FOX_CALM_DISTANCE);
      const dayPhase = Math.sin(time) * 0.5 + 0.5;
      const brainInput = [
        distNorm,
        fox.sleepiness,
        playerNear ? 1 : 0,
        fox._recentBlockedRatio || 0,
        dayPhase,
        rand(fox.x + fox.walkPhase, fox.z) 
      ];
      const action = foxBrain.act(brainInput, () => rand(fox.x + fox.stateTimer * 7, fox.z - fox.stateTimer * 3));
      fox._lastBrainInput = brainInput;
      fox._lastBrainAction = action;

      if (!playerNear && action === 2) {
        fox.state = FOX_STATE.SLEEP;
        fox.stateTimer = 6 + roll * 10;
      } else if (action === 0) {
        fox.state = FOX_STATE.WANDER;
        const ang = rand(fox.z, fox.x) * Math.PI * 2;
        fox.wanderDirX = Math.sin(ang);
        fox.wanderDirZ = Math.cos(ang);
        fox.yaw = ang;
        fox.stateTimer = 1.5 + roll * 2.5;
      } else {
        fox.state = FOX_STATE.IDLE;
        fox.stateTimer = 1 + roll * 2;
      }
    }
  }

  const FOX_WANDER_SPEED = 0.02;
  const FOX_FLEE_SPEED = 0.1;
  let moveX = 0, moveZ = 0;

  if (fox.state === FOX_STATE.WANDER) {
    moveX = fox.wanderDirX * FOX_WANDER_SPEED * dt;
    moveZ = fox.wanderDirZ * FOX_WANDER_SPEED * dt;
  } else if (fox.state === FOX_STATE.FLEE) {

    const fromX = fox.fleeFromX !== undefined ? fox.fleeFromX : playerX;
    const fromZ = fox.fleeFromZ !== undefined ? fox.fleeFromZ : playerZ;
    let awayX = fox.x - fromX;
    let awayZ = fox.z - fromZ;
    const len = Math.hypot(awayX, awayZ) || 1;
    awayX /= len; awayZ /= len;
    fox.yaw = Math.atan2(awayX, awayZ);
    moveX = awayX * FOX_FLEE_SPEED * dt;
    moveZ = awayZ * FOX_FLEE_SPEED * dt;

    fox.fleeFromX = playerX;
    fox.fleeFromZ = playerZ;
  }

  if (moveX !== 0 || moveZ !== 0) {
    moveX += fox.knockbackX * dtSeconds;
    moveZ += fox.knockbackZ * dtSeconds;
  } else if (fox.knockbackX !== 0 || fox.knockbackZ !== 0) {
    moveX = fox.knockbackX * dtSeconds;
    moveZ = fox.knockbackZ * dtSeconds;
  }

  let blockedThisFrame = false;
  if (moveX !== 0 || moveZ !== 0) {
    const nx = fox.x + moveX;
    const nz = fox.z + moveZ;
    if (foxCanStandAt(nx, nz)) {
      fox.x = nx;
      fox.z = nz;
    } else {
      blockedThisFrame = true;
      fox.stateTimer = 0;
    }
  }

  fox._recentBlockedRatio = THREE.MathUtils.lerp(
    fox._recentBlockedRatio || 0,
    blockedThisFrame ? 1 : 0,
    Math.min(1, dtSeconds * 2)
  );

  if (fox._lastBrainInput) {
    const distNorm = fox._lastBrainInput[0];
    const playerNearFlag = fox._lastBrainInput[2];
    let reward = 0;
    reward -= blockedThisFrame ? 0.6 : 0;
    reward -= (fox._recentBlockedRatio || 0) * 0.4;
    if (fox._lastBrainAction === 0) {
      reward += playerNearFlag ? -0.15 : 0.25 * distNorm;
    } else if (fox._lastBrainAction === 2) {
      reward += playerNearFlag ? -0.3 : 0.15 * fox.sleepiness;
    } else {
      reward += playerNearFlag ? 0.1 : 0;
    }
    foxBrain.recordExperience(fox._lastBrainInput, fox._lastBrainAction, reward);
    fox._lastBrainInput = null;
  }

  const groundY = foxGroundY(fox.x, fox.z);
  fox.velocityY -= 0.015 * dt;
  let nextY = fox.y + fox.velocityY * dt;
  if (nextY <= groundY) {
    nextY = groundY;
    fox.velocityY = 0;
    fox.onGround = true;
  } else {
    fox.onGround = false;
  }
  fox.y = nextY;

    const targetCurl = fox.state === FOX_STATE.SLEEP ? 1 : 0;
  fox.curlAmount = THREE.MathUtils.lerp(fox.curlAmount, targetCurl, Math.min(1, dtSeconds * 4));

  fox.mesh.position.set(
    fox.x,
    fox.y + THREE.MathUtils.lerp(0, 0.17, fox.curlAmount),
    fox.z
  );

  fox.mesh.rotation.order = "YXZ";
  fox.mesh.rotation.y = fox.yaw;
  fox.mesh.rotation.z = THREE.MathUtils.lerp(0, 1.57, fox.curlAmount);

  fox.parts.bodyPivot.scale.y = 1;
  fox.parts.headPivot.rotation.x = THREE.MathUtils.lerp(0, 1.2, fox.curlAmount);
  fox.parts.headPivot.position.y = THREE.MathUtils.lerp(0.44, 0.2, fox.curlAmount);
  fox.parts.headPivot.position.z = THREE.MathUtils.lerp(0.34, 0.15, fox.curlAmount);

  fox.parts.tailPivot.rotation.x = THREE.MathUtils.lerp(-0.2, -1.75, fox.curlAmount);
  fox.parts.tailPivot.position.y = THREE.MathUtils.lerp(0.4, 0.24, fox.curlAmount);
  fox.parts.tailPivot.position.z = THREE.MathUtils.lerp(-0.3, -0.1, fox.curlAmount);

  const isMoving = fox.state === FOX_STATE.WANDER || fox.state === FOX_STATE.FLEE;

  if (isMoving) {
    fox.walkPhase += dtSeconds * (fox.state === FOX_STATE.FLEE ? 22 : 7);
  }

  const walkSwing = isMoving ? Math.sin(fox.walkPhase) * 0.5 : 0;
  const walkSwingOpp = isMoving ? Math.sin(fox.walkPhase + Math.PI) * 0.5 : 0;

  fox.parts.legs.legFL.rotation.x = walkSwing * (1 - fox.curlAmount) + THREE.MathUtils.lerp(0, -1.2, fox.curlAmount);
  fox.parts.legs.legBR.rotation.x = walkSwing * (1 - fox.curlAmount) + THREE.MathUtils.lerp(0, 1.2, fox.curlAmount);
  fox.parts.legs.legFR.rotation.x = walkSwingOpp * (1 - fox.curlAmount) + THREE.MathUtils.lerp(0, -1.2, fox.curlAmount);
  fox.parts.legs.legBL.rotation.x = walkSwingOpp * (1 - fox.curlAmount) + THREE.MathUtils.lerp(0, 1.2, fox.curlAmount);

  if (fox.curlAmount < 0.5) {
    fox.parts.tailPivot.rotation.y = Math.sin(fox.walkPhase * 0.5) * 0.15;
  } else {
    fox.parts.tailPivot.rotation.y = 0;
  }
}

function updateFoxes(dt, dtSeconds) {
  if (window.catcraftIsClient) return catcraftSmoothMobs(foxes, dtSeconds);
  const playerX = camera.position.x;
  const playerZ = camera.position.z;
  for (let i = 0, len = foxes.length; i < len; i++) {
    updateFox(foxes[i], dt, dtSeconds, playerX, playerZ);
  }
  foxBrain.maybeTrain(dtSeconds);
}

const cats = [];
const catSpawnedChunks = new Set();

const CAT_STATE = { WANDER: "wander", IDLE: "idle", SLEEP: "sleep", FLEE: "flee", CLIMB: "climb" };

const CAT_SPAWN_CHANCE = 0.1;
const CAT_FLEE_DISTANCE = 6;
const CAT_FLEE_DISTANCE_SQ = CAT_FLEE_DISTANCE * CAT_FLEE_DISTANCE;
const CAT_CALM_DISTANCE = 10;
const CAT_CALM_DISTANCE_SQ = CAT_CALM_DISTANCE * CAT_CALM_DISTANCE;
const CAT_BLOCK_SCARE_RADIUS = 7;
const CAT_BLOCK_SCARE_RADIUS_SQ = CAT_BLOCK_SCARE_RADIUS * CAT_BLOCK_SCARE_RADIUS;
const CAT_CLIMB_TRIGGER_DIST_SQ = 1;

const CAT_SPAWN_BIOMES = new Set(["forest", "plains", "tundra"]);
const CAT_TAIL_WAKE_ANGLES = [-1.1, 0.2, 0.25, 0.25];
const CAT_TAIL_SLEEP_ANGLES = [0.5, 1.1, 1.5, 1.65];

function tryFindCatSpawnSpot(cx, cz) {
  for (let attempt = 0; attempt < 6; attempt++) {
    const rx = cx * chunkSize + Math.floor(rand(cx * 33.3 + attempt, cz * 21.9) * chunkSize);
    const rz = cz * chunkSize + Math.floor(rand(cx * 8.8, cz * 61.2 + attempt) * chunkSize);

    const groundY = getHeight(rx, rz);
    if (!CAT_SPAWN_BIOMES.has(getBiome(rx, rz, groundY))) continue;
    const spotKey = blockKey(rx, groundY, rz);
    if (solidBlocks.has(spotKey) || placedBlocks.has(spotKey)) continue;

    return { x: rx + 0.5, y: groundY, z: rz + 0.5 };
  }
  return null;
}

function spawnCat(x, y, z) {
  const colorSet = catColorSets[Math.floor(rand(x + 7, z + 7) * catColorSets.length) % catColorSets.length];
  const built = buildCatMesh(colorSet);
  built.group.position.set(x, y, z);
  scene.add(built.group);

  const cat = {
    mesh: built.group,
    parts: built.parts,
    x, y, z,
    baseX: x, baseZ: z,
    yaw: rand(x, z) * Math.PI * 2,
    state: CAT_STATE.IDLE,
    stateTimer: 1 + rand(x + 1, z) * 2,
    wanderDirX: 0,
    wanderDirZ: 0,
    velocityY: 0,
    onGround: true,
    walkPhase: rand(x, z + 5) * 10,
    sleepiness: rand(x + 3, z + 3),
    curlAmount: 0,
    climbAmount: 0,
    climbHeight: 0,
    chunkKey: Math.floor(x / chunkSize) + "," + Math.floor(z / chunkSize)
  };
  cats.push(cat);
  initMobHealth(cat, 5, 0.6);
  return cat;
}

function maybeSpawnCatInChunk(cx, cz) {
  const key = cx + "," + cz;
  if (catSpawnedChunks.has(key)) return;
  catSpawnedChunks.add(key);

  if (rand(cx * 19.7, cz * 53.1) > CAT_SPAWN_CHANCE) return;

  const spot = tryFindCatSpawnSpot(cx, cz);
  if (!spot) return;

  spawnCat(spot.x, spot.y + 1, spot.z);
}

function despawnCatsOutsideRange(cx, cz, renderDistance) {
  for (let i = cats.length - 1; i >= 0; i--) {
    const cat = cats[i];
    const chunkComma = cat.chunkKey.indexOf(",");
    const ccx = Number(cat.chunkKey.slice(0, chunkComma));
    const ccz = Number(cat.chunkKey.slice(chunkComma + 1));
    if (Math.abs(ccx - cx) > renderDistance || Math.abs(ccz - cz) > renderDistance) {
      scene.remove(cat.mesh);
      cats.splice(i, 1);
      catSpawnedChunks.delete(cat.chunkKey);
    }
  }
}

function catGroundY(x, z) {
  return getMobGroundY(x, z, false);
}

function catCanStandAt(x, z) {
  const gy = catGroundY(x, z);
  return !isBlockSolid(Math.floor(x), gy, Math.floor(z)) && gy > 0;
}

function findNearbyTreeTrunk(x, z) {
  const bx = Math.floor(x), bz = Math.floor(z);
  let best = null;
  let bestDistSq = Infinity;
  for (let dx = -2; dx <= 2; dx++) {
    for (let dz = -2; dz <= 2; dz++) {
      const tx = bx + dx, tz = bz + dz;
      const groundY = getHeight(tx, tz);
      const trunkKey = blockKey(tx, groundY, tz);

      if (!treeBlocks.has(trunkKey)) continue;
      const trunkPlaced = placedBlocks.get(trunkKey);
      if (trunkPlaced === "air") continue;

      let topY = groundY;
      for (let by = groundY; by < maxHeight; by++) {
        const segKey = blockKey(tx, by, tz);
        if (!treeBlocks.has(segKey)) break;
        if (placedBlocks.get(segKey) === "air") break;
        topY = by;
      }

      const distSq = dx * dx + dz * dz;
      if (distSq < bestDistSq) {
        bestDistSq = distSq;
        best = { x: tx + 0.5, z: tz + 0.5, groundY, topY };
      }
    }
  }
  return best;
}

function scareCatsAt(x, y, z) {
  for (const cat of cats) {
    const dx = cat.x - x, dz = cat.z - z;
    if (dx * dx + dz * dz <= CAT_BLOCK_SCARE_RADIUS_SQ) {
      cat.state = CAT_STATE.FLEE;
      cat.stateTimer = 2.5 + rand(cat.x, cat.z + y) * 2;
      cat.curlAmount = 0;
      cat.fleeFromX = x;
      cat.fleeFromZ = z;
    }
  }
}

function updateCat(cat, dt, dtSeconds, playerX, playerZ) {
  updateMobHitEffects(cat, dtSeconds);

  const dxPlayer = cat.x - playerX;
  const dzPlayer = cat.z - playerZ;
  const distSqToPlayer = dxPlayer * dxPlayer + dzPlayer * dzPlayer;

  if (cat.state !== CAT_STATE.FLEE && cat.state !== CAT_STATE.CLIMB && distSqToPlayer < CAT_FLEE_DISTANCE_SQ) {
    cat.state = CAT_STATE.FLEE;
    cat.stateTimer = 2 + rand(cat.x + cat.z, cat.walkPhase) * 1.5;
    cat.curlAmount = 0;
  } else if (cat.state === CAT_STATE.FLEE && distSqToPlayer > CAT_CALM_DISTANCE_SQ) {
    cat.state = CAT_STATE.IDLE;
    cat.stateTimer = 1 + rand(cat.x, cat.z) * 2;
  } else if (cat.state === CAT_STATE.CLIMB && distSqToPlayer > CAT_CALM_DISTANCE_SQ && cat.stateTimer <= 0) {

    cat.state = CAT_STATE.IDLE;
    cat.stateTimer = 1 + rand(cat.x, cat.z) * 2;
  }

  cat.stateTimer -= dtSeconds;

  if (cat.stateTimer <= 0 && cat.state !== CAT_STATE.FLEE && cat.state !== CAT_STATE.CLIMB) {
    const roll = rand(cat.x + cat.stateTimer, cat.z);
    const playerNear = distSqToPlayer < CAT_CALM_DISTANCE_SQ;

if (cat.state === CAT_STATE.SLEEP) {
  cat.state = CAT_STATE.IDLE;
  cat.stateTimer = 1 + roll * 2;
}
 else {
      const distNorm = Math.min(1, Math.sqrt(distSqToPlayer) / CAT_CALM_DISTANCE);
      const dayPhase = Math.sin(time) * 0.5 + 0.5;
      const brainInput = [
        distNorm,
        cat.sleepiness,
        playerNear ? 1 : 0,
        cat._recentBlockedRatio || 0,
        dayPhase,
        rand(cat.x + cat.walkPhase, cat.z)
      ];
      const action = catBrain.act(brainInput, () => rand(cat.x + cat.stateTimer * 7, cat.z - cat.stateTimer * 3));
      cat._lastBrainInput = brainInput;
      cat._lastBrainAction = action;

      if (!playerNear && action === 2) {
        cat.state = CAT_STATE.SLEEP;
        cat.stateTimer = 6 + roll * 10;
      } else if (action === 0) {
        cat.state = CAT_STATE.WANDER;
        const ang = rand(cat.z, cat.x) * Math.PI * 2;
        cat.wanderDirX = Math.sin(ang);
        cat.wanderDirZ = Math.cos(ang);
        cat.yaw = ang;
        cat.stateTimer = 1.5 + roll * 2.5;
      } else {
        cat.state = CAT_STATE.IDLE;
        cat.stateTimer = 1 + roll * 2;
      }
    }
  }

  if (cat.state === CAT_STATE.FLEE) {
    const tree = findNearbyTreeTrunk(cat.x, cat.z);
    if (tree) {
      const dtx = tree.x - cat.x, dtz = tree.z - cat.z;
      if (dtx * dtx + dtz * dtz < CAT_CLIMB_TRIGGER_DIST_SQ) {
        cat.state = CAT_STATE.CLIMB;
        cat.baseX = tree.x;
        cat.baseZ = tree.z;
        cat.climbTargetHeight = (tree.topY - tree.groundY) + 0.6;
        cat.stateTimer = 4 + rand(cat.x, cat.z) * 4;

        const sideLen = Math.hypot(dtx, dtz) || 1;
        cat.climbSideX = dtx !== 0 || dtz !== 0 ? -dtx / sideLen : Math.sin(cat.yaw);
        cat.climbSideZ = dtx !== 0 || dtz !== 0 ? -dtz / sideLen : Math.cos(cat.yaw);
      }
    }
  }

  if (cat.state === CAT_STATE.CLIMB) {
    const trunkKey = blockKey(Math.floor(cat.baseX), Math.floor(getHeight(Math.floor(cat.baseX), Math.floor(cat.baseZ))), Math.floor(cat.baseZ));
    const trunkStillThere = treeBlocks.has(trunkKey) && placedBlocks.get(trunkKey) !== "air";
    if (!trunkStillThere) {
      cat.state = CAT_STATE.IDLE;
      cat.stateTimer = 0.5 + rand(cat.x, cat.z) * 1.5;
    }
  }

  const CAT_WANDER_SPEED = 0.022;
  const CAT_FLEE_SPEED = 0.1;
  const CAT_CLIMB_SPEED = 0.09;
  let moveX = 0, moveZ = 0;

  if (cat.state === CAT_STATE.WANDER) {
    moveX = cat.wanderDirX * CAT_WANDER_SPEED * dt;
    moveZ = cat.wanderDirZ * CAT_WANDER_SPEED * dt;
  } else if (cat.state === CAT_STATE.FLEE) {
    const fromX = cat.fleeFromX !== undefined ? cat.fleeFromX : playerX;
    const fromZ = cat.fleeFromZ !== undefined ? cat.fleeFromZ : playerZ;
    let awayX = cat.x - fromX;
    let awayZ = cat.z - fromZ;
    const len = Math.hypot(awayX, awayZ) || 1;
    awayX /= len; awayZ /= len;
    cat.yaw = Math.atan2(awayX, awayZ);
    moveX = awayX * CAT_FLEE_SPEED * dt;
    moveZ = awayZ * CAT_FLEE_SPEED * dt;
    cat.fleeFromX = playerX;
    cat.fleeFromZ = playerZ;
  } else if (cat.state === CAT_STATE.CLIMB) {

    const sideX = cat.climbSideX || 0;
    const sideZ = cat.climbSideZ || 1;
    const targetX = cat.baseX + sideX * 0.62;
    const targetZ = cat.baseZ + sideZ * 0.62;

    const dxTrunk = targetX - cat.x;
    const dzTrunk = targetZ - cat.z;
    const trunkDist = Math.hypot(dxTrunk, dzTrunk);
    if (trunkDist > 0.1) {
      moveX = (dxTrunk / trunkDist) * CAT_CLIMB_SPEED * dt;
      moveZ = (dzTrunk / trunkDist) * CAT_CLIMB_SPEED * dt;

      cat.yaw = Math.atan2(-sideX, -sideZ);
    } else {

      const target = cat.climbTargetHeight || 2;
      cat.climbHeight = Math.min(target, cat.climbHeight + CAT_CLIMB_SPEED * dtSeconds * 6);
    }
  }

  if (cat.state !== CAT_STATE.CLIMB) {
    if (moveX !== 0 || moveZ !== 0) {
      moveX += cat.knockbackX * dtSeconds;
      moveZ += cat.knockbackZ * dtSeconds;
    } else if (cat.knockbackX !== 0 || cat.knockbackZ !== 0) {
      moveX = cat.knockbackX * dtSeconds;
      moveZ = cat.knockbackZ * dtSeconds;
    }
  }

  let catBlockedThisFrame = false;
  if ((moveX !== 0 || moveZ !== 0) && cat.state !== CAT_STATE.CLIMB) {
    const nx = cat.x + moveX;
    const nz = cat.z + moveZ;
    if (catCanStandAt(nx, nz)) {
      cat.x = nx;
      cat.z = nz;
    } else {
      catBlockedThisFrame = true;
      cat.stateTimer = 0;
    }
  } else if (cat.state === CAT_STATE.CLIMB) {
    cat.x += moveX;
    cat.z += moveZ;
  }

  cat._recentBlockedRatio = THREE.MathUtils.lerp(
    cat._recentBlockedRatio || 0,
    catBlockedThisFrame ? 1 : 0,
    Math.min(1, dtSeconds * 2)
  );

  if (cat._lastBrainInput) {
    const distNorm = cat._lastBrainInput[0];
    const playerNearFlag = cat._lastBrainInput[2];
    let reward = 0;
    reward -= catBlockedThisFrame ? 0.6 : 0;
    reward -= (cat._recentBlockedRatio || 0) * 0.4;
    if (cat._lastBrainAction === 0) {
      reward += playerNearFlag ? -0.15 : 0.25 * distNorm;
    } else if (cat._lastBrainAction === 2) {
      reward += playerNearFlag ? -0.3 : 0.15 * cat.sleepiness;
    } else {
      reward += playerNearFlag ? 0.1 : 0;
    }
    catBrain.recordExperience(cat._lastBrainInput, cat._lastBrainAction, reward);
    cat._lastBrainInput = null;
  }

  if (cat.state === CAT_STATE.CLIMB && cat.stateTimer <= 0 && cat.climbHeight <= 0.05) {
    cat.state = CAT_STATE.IDLE;
    cat.stateTimer = 1 + rand(cat.x, cat.z) * 2;
  }
  if (cat.state !== CAT_STATE.CLIMB && cat.climbHeight > 0) {
    cat.climbHeight = Math.max(0, cat.climbHeight - CAT_CLIMB_SPEED * dtSeconds * 6);
  }

  const groundY = catGroundY(cat.x, cat.z);
  if (cat.state !== CAT_STATE.CLIMB && cat.climbHeight <= 0.05) {
    cat.velocityY -= 0.015 * dt;
    let nextY = cat.y + cat.velocityY * dt;
    if (nextY <= groundY) {
      nextY = groundY;
      cat.velocityY = 0;
      cat.onGround = true;
    } else {
      cat.onGround = false;
    }
    cat.y = nextY;
  } else {

    const trunkGroundY = getHeight(Math.floor(cat.baseX), Math.floor(cat.baseZ));
    cat.y = trunkGroundY + cat.climbHeight;
    cat.velocityY = 0;
    cat.onGround = true;
  }

  const targetCurl = cat.state === CAT_STATE.SLEEP ? 1 : 0;
  cat.curlAmount = THREE.MathUtils.lerp(cat.curlAmount, targetCurl, Math.min(1, dtSeconds * 4));

  cat.mesh.position.set(
    cat.x,
    cat.y + THREE.MathUtils.lerp(0, 0.15, cat.curlAmount),
    cat.z
  );

  cat.mesh.rotation.order = "YXZ";
  cat.mesh.rotation.y = cat.yaw;

  const climbTilt = cat.state === CAT_STATE.CLIMB && cat.climbHeight > 0.1 ? -1.3 : 0;
  cat.mesh.rotation.x = climbTilt;
  cat.mesh.rotation.z = THREE.MathUtils.lerp(0, 1.4, cat.curlAmount);

  cat.parts.headPivot.rotation.x = THREE.MathUtils.lerp(0, 1.1, cat.curlAmount);
  cat.parts.headPivot.position.y = THREE.MathUtils.lerp(0.42, 0.2, cat.curlAmount);
  cat.parts.headPivot.position.z = THREE.MathUtils.lerp(0.28, 0.12, cat.curlAmount);

  const tailSegments = cat.parts.tailSegments;
  for (let i = 0, len = tailSegments.length; i < len; i++) {
    const wakeA = CAT_TAIL_WAKE_ANGLES[i];
    const sleepA = CAT_TAIL_SLEEP_ANGLES[i];
    cat.parts.tailSegments[i].rotation.x = THREE.MathUtils.lerp(wakeA, sleepA, cat.curlAmount);
  }

  cat.parts.tailPivot.position.y = THREE.MathUtils.lerp(0.43, 0.24, cat.curlAmount);
  cat.parts.tailPivot.position.z = THREE.MathUtils.lerp(-0.26, -0.08, cat.curlAmount);

  const isMoving = cat.state === CAT_STATE.WANDER || cat.state === CAT_STATE.FLEE ||
    (cat.state === CAT_STATE.CLIMB && cat.climbHeight < (cat.climbTargetHeight || 2) - 0.05);

  if (isMoving) {
    cat.walkPhase += dtSeconds * (cat.state === CAT_STATE.FLEE ? 22 : (cat.state === CAT_STATE.CLIMB ? 14 : 7));
  }

  const walkSwing = isMoving ? Math.sin(cat.walkPhase) * 0.5 : 0;
  const walkSwingOpp = isMoving ? Math.sin(cat.walkPhase + Math.PI) * 0.5 : 0;

  cat.parts.legs.legFL.rotation.x = walkSwing * (1 - cat.curlAmount) + THREE.MathUtils.lerp(0, -1.2, cat.curlAmount);
  cat.parts.legs.legBR.rotation.x = walkSwing * (1 - cat.curlAmount) + THREE.MathUtils.lerp(0, 1.2, cat.curlAmount);
  cat.parts.legs.legFR.rotation.x = walkSwingOpp * (1 - cat.curlAmount) + THREE.MathUtils.lerp(0, -1.2, cat.curlAmount);
  cat.parts.legs.legBL.rotation.x = walkSwingOpp * (1 - cat.curlAmount) + THREE.MathUtils.lerp(0, 1.2, cat.curlAmount);

  if (cat.curlAmount < 0.5) {
    cat.parts.tailPivot.rotation.y = Math.sin(cat.walkPhase * 0.5) * 0.22;
  } else {
    cat.parts.tailPivot.rotation.y = 0;
  }
}

function updateCats(dt, dtSeconds) {
  if (window.catcraftIsClient) return catcraftSmoothMobs(cats, dtSeconds);
  const playerX = camera.position.x;
  const playerZ = camera.position.z;
  for (let i = 0, len = cats.length; i < len; i++) {
    updateCat(cats[i], dt, dtSeconds, playerX, playerZ);
  }
  catBrain.maybeTrain(dtSeconds);
}

const fishes = [];
const fishSpawnedChunks = new Set();

const FISH_STATE = { SWIM: "swim", FLEE: "flee" };

const FISH_SPAWN_CHANCE = 0.35;
const FISH_FLEE_DISTANCE = 4;
const FISH_FLEE_DISTANCE_SQ = FISH_FLEE_DISTANCE * FISH_FLEE_DISTANCE;
const FISH_CALM_DISTANCE = 7;
const FISH_CALM_DISTANCE_SQ = FISH_CALM_DISTANCE * FISH_CALM_DISTANCE;

function isWaterAt(x, y, z) {
  return waterBlocksGlobal.has(blockKey(Math.floor(x), Math.floor(y), Math.floor(z)));
}

function updateUnderwaterFog(dtSeconds) {
  const submerged = isWaterAt(camera.position.x, camera.position.y, camera.position.z);
  const target = submerged ? 1 : 0;
  underwaterBlend = THREE.MathUtils.lerp(underwaterBlend, target, Math.min(1, dtSeconds * 3));
  if (underwaterBlend < 0.001) underwaterBlend = 0;
  if (underwaterBlend > 0.999) underwaterBlend = 1;

  scene.fog.near = THREE.MathUtils.lerp(SURFACE_FOG_NEAR, UNDERWATER_FOG_NEAR, underwaterBlend);
  scene.fog.far = THREE.MathUtils.lerp(SURFACE_FOG_FAR - 14 * winter.tint, UNDERWATER_FOG_FAR, underwaterBlend);

  if (underwaterBlend > 0) {
    _fogColorScratch.copy(scene.fog.color).lerp(underwaterFogColor, underwaterBlend);
    scene.fog.color.copy(_fogColorScratch);
    _bgColorScratch.copy(scene.background).lerp(underwaterFogColor, underwaterBlend * 0.85);
    scene.background.copy(_bgColorScratch);
  }
}

function tryFindFishSpawnSpot(cx, cz) {
  for (let attempt = 0; attempt < 6; attempt++) {
    const rx = cx * chunkSize + Math.floor(rand(cx * 61.3 + attempt, cz * 27.4) * chunkSize);
    const rz = cz * chunkSize + Math.floor(rand(cx * 14.6, cz * 88.2 + attempt) * chunkSize);

    const floorY = getHeight(rx, rz);
    if (getBiome(rx, rz, floorY) !== "ocean") continue;
    const surfaceY = waterLevel - 1;
    if (surfaceY <= floorY) continue;

    const depthRange = surfaceY - floorY;
    const ry = floorY + Math.floor(rand(rx + attempt, rz) * depthRange);

    if (!isWaterAt(rx + 0.5, ry + 0.5, rz + 0.5)) continue;

    return { x: rx + 0.5, y: ry + 0.5, z: rz + 0.5 };
  }
  return null;
}

function spawnFish(x, y, z) {
  const colorSet = fishColorSets[Math.floor(rand(x + 9, z + 9) * fishColorSets.length) % fishColorSets.length];
  const built = buildFishMesh(colorSet);
  built.group.position.set(x, y, z);
  scene.add(built.group);

  const fish = {
    mesh: built.group,
    parts: built.parts,
    x, y, z,
    yaw: rand(x, z) * Math.PI * 2,
    pitch: 0,
    state: FISH_STATE.SWIM,
    stateTimer: 1 + rand(x + 1, z) * 3,
    swimPhase: rand(x, z + 5) * 10,
    chunkKey: Math.floor(x / chunkSize) + "," + Math.floor(z / chunkSize)
  };
  fishes.push(fish);
  initMobHealth(fish, 3, 0.35);
  return fish;
}

function maybeSpawnFishInChunk(cx, cz) {
  const key = cx + "," + cz;
  if (fishSpawnedChunks.has(key)) return;
  fishSpawnedChunks.add(key);

  if (rand(cx * 37.9, cz * 63.5) > FISH_SPAWN_CHANCE) return;

  const spot = tryFindFishSpawnSpot(cx, cz);
  if (!spot) return;

  spawnFish(spot.x, spot.y, spot.z);
}

function despawnFishesOutsideRange(cx, cz, renderDistance) {
  for (let i = fishes.length - 1; i >= 0; i--) {
    const fish = fishes[i];
    const chunkComma = fish.chunkKey.indexOf(",");
    const fcx = Number(fish.chunkKey.slice(0, chunkComma));
    const fcz = Number(fish.chunkKey.slice(chunkComma + 1));
    if (Math.abs(fcx - cx) > renderDistance || Math.abs(fcz - cz) > renderDistance) {
      scene.remove(fish.mesh);
      fishes.splice(i, 1);
      fishSpawnedChunks.delete(fish.chunkKey);
    }
  }
}

function pickNewFishHeading(fish, playerX, playerZ) {
  const dxp = fish.x - (playerX ?? fish.x);
  const dzp = fish.z - (playerZ ?? fish.z);
  const distNorm = Math.min(1, Math.hypot(dxp, dzp) / FISH_CALM_DISTANCE);
  const dayPhase = Math.sin(time) * 0.5 + 0.5;
  const brainInput = [
    distNorm,
    fish._recentBlockedRatio || 0,
    (fish.pitch + 0.6) / 1.2,
    dayPhase,
    rand(fish.x + fish.swimPhase, fish.z)
  ];
  const action = fishBrain.act(brainInput, () => rand(fish.x + fish.stateTimer * 5, fish.z - fish.stateTimer * 3));
  fish._lastBrainInput = brainInput;
  fish._lastBrainAction = action;

  if (action === 1) {
    fish.yaw = rand(fish.z + fish.stateTimer, fish.x) * Math.PI * 2;
    fish.pitch = (rand(fish.x, fish.z + fish.stateTimer) - 0.5) * 0.6;
  } else if (action === 2) {
    fish.pitch = THREE.MathUtils.clamp(fish.pitch - 0.15 - rand(fish.x, fish.z) * 0.15, -0.6, 0.6);
  } else if (action === 3) {
    fish.pitch = THREE.MathUtils.clamp(fish.pitch + 0.15 + rand(fish.x, fish.z) * 0.15, -0.6, 0.6);
  } else {
    fish.yaw += (rand(fish.x + fish.swimPhase, fish.z) - 0.5) * 0.6;
  }
}

function updateFish(fish, dt, dtSeconds, playerX, playerZ) {
  updateMobHitEffects(fish, dtSeconds);

  const dxPlayer = fish.x - playerX;
  const dzPlayer = fish.z - playerZ;
  const distSqToPlayer = dxPlayer * dxPlayer + dzPlayer * dzPlayer;

  if (fish.state !== FISH_STATE.FLEE && distSqToPlayer < FISH_FLEE_DISTANCE_SQ) {
    fish.state = FISH_STATE.FLEE;
    fish.stateTimer = 1.5 + rand(fish.x + fish.z, fish.swimPhase) * 1.5;
  } else if (fish.state === FISH_STATE.FLEE && distSqToPlayer > FISH_CALM_DISTANCE_SQ) {
    fish.state = FISH_STATE.SWIM;
    fish.stateTimer = 1 + rand(fish.x, fish.z) * 2;
    pickNewFishHeading(fish, playerX, playerZ);
  }

  fish.stateTimer -= dtSeconds;

  if (fish.stateTimer <= 0 && fish.state === FISH_STATE.SWIM) {
    pickNewFishHeading(fish, playerX, playerZ);
    fish.stateTimer = 2 + rand(fish.x, fish.z + fish.stateTimer) * 3;
  }

  const FISH_SWIM_SPEED = 0.022;
  const FISH_FLEE_SPEED = 0.06;
  let moveX = 0, moveY = 0, moveZ = 0;

  if (fish.state === FISH_STATE.FLEE) {
    let awayX = fish.x - playerX;
    let awayZ = fish.z - playerZ;
    const len = Math.hypot(awayX, awayZ) || 1;
    awayX /= len; awayZ /= len;
    fish.yaw = Math.atan2(awayX, awayZ);
    fish.pitch = -0.35;
    moveX = awayX * FISH_FLEE_SPEED * dt;
    moveZ = awayZ * FISH_FLEE_SPEED * dt;
    moveY = Math.sin(fish.pitch) * FISH_FLEE_SPEED * dt;
  } else {
    const speed = FISH_SWIM_SPEED;
    moveX = Math.sin(fish.yaw) * Math.cos(fish.pitch) * speed * dt;
    moveZ = Math.cos(fish.yaw) * Math.cos(fish.pitch) * speed * dt;
    moveY = Math.sin(fish.pitch) * speed * dt;
  }

  moveX += fish.knockbackX * dtSeconds;
  moveZ += fish.knockbackZ * dtSeconds;

  const nx = fish.x + moveX;
  const ny = fish.y + moveY;
  const nz = fish.z + moveZ;

  let fishBlockedThisFrame = false;
  if (isWaterAt(nx, ny, nz)) {
    fish.x = nx;
    fish.y = ny;
    fish.z = nz;
  } else if (isWaterAt(nx, fish.y, nz)) {
    fish.x = nx;
    fish.z = nz;
    fish.pitch = 0;
    fish.stateTimer = 0;
    fishBlockedThisFrame = true;
  } else {
    fish.yaw += Math.PI + (rand(fish.x, fish.z + fish.stateTimer) - 0.5) * 1.5;
    fish.pitch = 0;
    fish.stateTimer = fish.state === FISH_STATE.FLEE ? fish.stateTimer : 0;
    fishBlockedThisFrame = true;
  }

  fish._recentBlockedRatio = THREE.MathUtils.lerp(
    fish._recentBlockedRatio || 0,
    fishBlockedThisFrame ? 1 : 0,
    Math.min(1, dtSeconds * 2)
  );

  if (fish._lastBrainInput) {
    const distNorm = fish._lastBrainInput[0];
    let reward = 0;
    reward -= fishBlockedThisFrame ? 0.6 : 0;
    reward -= (fish._recentBlockedRatio || 0) * 0.4;
    if (fish._lastBrainAction === 1) {
      reward += distNorm > 0.5 ? 0.2 : -0.1;
    } else if (fish._lastBrainAction === 0) {
      reward += distNorm <= 0.5 ? 0.15 : 0.05;
    } else {
      reward += 0.05;
    }
    fishBrain.recordExperience(fish._lastBrainInput, fish._lastBrainAction, reward);
    fish._lastBrainInput = null;
  }

  fish.mesh.position.set(fish.x, fish.y, fish.z);
  fish.mesh.rotation.order = "YXZ";
  fish.mesh.rotation.y = fish.yaw;
  fish.mesh.rotation.x = -fish.pitch;

  fish.swimPhase += dtSeconds * (fish.state === FISH_STATE.FLEE ? 16 : 6);
  fish.parts.tailPivot.rotation.y = Math.sin(fish.swimPhase) * 0.6;
  fish.parts.bodyPivot.rotation.y = Math.sin(fish.swimPhase * 0.5) * 0.12;
}

function updateFishes(dt, dtSeconds) {
  if (window.catcraftIsClient) return catcraftSmoothMobs(fishes, dtSeconds);
  const playerX = camera.position.x;
  const playerZ = camera.position.z;
  for (let i = 0, len = fishes.length; i < len; i++) {
    updateFish(fishes[i], dt, dtSeconds, playerX, playerZ);
  }
  fishBrain.maybeTrain(dtSeconds);
}

function generateChunk(cx, cz) {
  const key = cx + "," + cz;
  if (chunks[key]) return;

  const chunkMeshGroup = new THREE.Group();
  let blocks = Object.fromEntries([...Blocks.worldTypes, "air"].map((t) => [t, []]));

  function terrainTypeAt(x, y, z, biome, height) {
    if (y < minHeight || y >= height) return null;
    if (biome === "mountains") return "stone";
    if (biome === "beach") return y === height - 1 ? "sand" : "dirt";
    if (y < height - 3) return "stone";
    if (biome === "tundra") return "snow_block";
    if (y === height - 1) return "grass";
    return "dirt";
  }

  const colCache = new Map();
  function columnInfo(x, z) {
    const k = x + "," + z;
    let info = colCache.get(k);
    if (!info) {
      const height = getHeight(x, z);
      info = { biome: getBiome(x, z, height), height };
      colCache.set(k, info);
    }
    return info;
  }

  for (let x = cx * chunkSize - 1; x <= cx * chunkSize + chunkSize; x++) {
    for (let z = cz * chunkSize - 1; z <= cz * chunkSize + chunkSize; z++) {
      columnInfo(x, z);
    }
  }

  for (let x = cx * chunkSize; x < cx * chunkSize + chunkSize; x++) {
    for (let z = cz * chunkSize; z < cz * chunkSize + chunkSize; z++) {
      const { biome, height } = columnInfo(x, z);
      const { height: heightXp } = columnInfo(x + 1, z);
      const { height: heightXm } = columnInfo(x - 1, z);
      const { biome: biomeZp, height: heightZp } = columnInfo(x, z + 1);
      const { biome: biomeZm, height: heightZm } = columnInfo(x, z - 1);

      if (biome === "ocean" && height < waterLevel) {
        pushBlock(blocks, "sand", x, height - 1, z);
        pushBlock(blocks, "water", x, waterLevel - 1, z);
        for (let y = height; y < waterLevel - 1; y++) pushBlock(blocks, "water", x, y, z);
      }

      const neighborBlocks = (nx, ny, nz, nbiome, nheight) => {
        const npKey = blockKey(nx, ny, nz);
        const nplaced = placedBlocks.get(npKey);
        if (nplaced === "air" || Blocks.get(nplaced)?.exposesNeighbors) return false;
        if (nplaced) return isSolid(nplaced);
        if (isCaveAt(nx, ny, nz, nheight)) return false;
        return !!terrainTypeAt(nx, ny, nz, nbiome, nheight);
      };

      for (let y = minHeight; y < height; y++) {
        if (isCaveAt(x, y, z, height)) continue;

        let type = terrainTypeAt(x, y, z, biome, height);
        if (!type) continue;
        if (type === "stone" && y < height - 4 && rand(x * 17.31 + y * 7.13, z * 11.71 - y * 3.17) < 0.015) {
          type = "metal_ore";
        }

        const hiddenXp = neighborBlocks(x + 1, y, z, biome, heightXp);
        const hiddenXm = neighborBlocks(x - 1, y, z, biome, heightXm);
        const hiddenZp = neighborBlocks(x, y, z + 1, biomeZp, heightZp);
        const hiddenZm = neighborBlocks(x, y, z - 1, biomeZm, heightZm);
        const hiddenYp = neighborBlocks(x, y + 1, z, biome, height);
        const hiddenYm = neighborBlocks(x, y - 1, z, biome, height);

        if (hiddenXp && hiddenXm && hiddenZp && hiddenZm && hiddenYp && hiddenYm) {

          solidBlocks.add(blockKey(x, y, z));
          continue;
        }

        pushBlock(blocks, type, x, y, z);
      }

      if (biome === "forest" && rand(x, z) < 0.035) {
        geneteTree(blocks, x, height, z);
      } else if (biome === "forest" && height >= waterLevel && rand(x + 313, z - 157) < 0.025) {
        pushBlock(blocks, BUSH_FULL, x, height, z);
      } else if (biome === "plains" && height >= waterLevel && rand(x - 571, z + 263) < 0.06 && !isCaveAt(x, height - 1, z, height)) {
        const flower = rand(x + 97, z + 41) < 0.5 ? "red_flower" : "blue_flower";
        pushBlock(blocks, flower, x, height, z);
      }
    }
  }

  maybeSpawnFoxInChunk(cx, cz);
  maybeSpawnCatInChunk(cx, cz);
  maybeSpawnFishInChunk(cx, cz);

  const chunkPlacedKeys = placedBlocksByChunk.get(key);
  if (chunkPlacedKeys) {
    for (const bkey of chunkPlacedKeys) {
      const type = placedBlocks.get(bkey);
      if (!blocks[type]) continue;

      const comma1 = bkey.indexOf(",");
      const comma2 = bkey.indexOf(",", comma1 + 1);
      const bx = Number(bkey.slice(0, comma1));
      const by = Number(bkey.slice(comma1 + 1, comma2));
      const bz = Number(bkey.slice(comma2 + 1));
      blocks[type].push([bx, by, bz]);

      if (type === "water") {
        waterBlocksGlobal.add(bkey);
        if (!waterLevels.has(bkey)) waterLevels.set(bkey, WATER_MAX_SPREAD);
      } else if (type !== "air") {
        getBlockTypeSet(type).add(bkey);
      }
    }
  }

  const chunkTorchKeys = new Set();
  currentLight = getLightField(cx, cz);
  for (const type in blocks) {
    const arr = blocks[type];
    if (type === "air" || arr.length === 0) continue;

    const geo = Blocks.geometry(type);

    if (geo?.type === "torch") {
      for (const [tx, ty, tz] of arr) {
        const torchKey = blockKey(tx, ty, tz);
        if (Blocks.get(type).emitsLight) {
          torchPositions.set(torchKey, { x: tx, y: ty, z: tz });
          chunkTorchKeys.add(torchKey);
        }
        chunkMeshGroup.add(buildTorchMesh(type, tx, ty, tz));
      }
      continue;
    }

    if (geo?.type === "boxes") {
      chunkMeshGroup.add(buildShapeMesh(arr, geo.boxes, type, materials[type]));
      continue;
    }

    if (geo?.type === "cross") {
      chunkMeshGroup.add(buildFlowerMesh(type, arr));
      continue;
    }

    if (geo?.type === "panel") {
      for (const mesh of buildThinMeshes(type, arr)) chunkMeshGroup.add(mesh);
      continue;
    }

    if (geo?.type === "stairs") {
      chunkMeshGroup.add(buildStairsMesh(type, arr));
      continue;
    }

    let mesh;
    if (geo?.type === "water") {

      mesh = buildWaterMesh(arr, waterBlocksGlobal);
    } else {

      mesh = buildBlockMesh(type, arr, getBlockTypeSet(type));
    }

    const opaque = Blocks.get(type)?.castShadow !== false;
    mesh.traverse((object) => {
      if (!object.isMesh) return;
      object.castShadow = opaque;
      object.receiveShadow = true;
    });
    chunkMeshGroup.add(mesh);
  }

  if (chunkTorchKeys.size) torchKeysByChunk.set(key, chunkTorchKeys);
  scene.add(chunkMeshGroup);
  chunks[key] = chunkMeshGroup;
  currentLight = null;
  mobGroundCache.clear();
  blockSolidityCache.clear(); lightOpaqueCache.clear();
}

const CHUNK_RENDER_DISTANCE = 2;
let lastChunkX = NaN;
let lastChunkZ = NaN;
let chunkGenerationQueue = [];
let chunkGenerationCursor = 0;

function removeChunkMesh(key) {
  const group = chunks[key];
  if (!group) return;
  scene.remove(group);
  const oldTorchKeys = torchKeysByChunk.get(key);
  if (oldTorchKeys) {
    for (const torchKey of oldTorchKeys) torchPositions.delete(torchKey);
    torchKeysByChunk.delete(key);
  }
  group.traverse((object) => {
    if (object.geometry) object.geometry.dispose();
  });
  delete chunks[key];
}

function updateChunks() {
  const renderDistance = CHUNK_RENDER_DISTANCE;
  const cx = Math.floor(camera.position.x / chunkSize);
  const cz = Math.floor(camera.position.z / chunkSize);

  if (cx !== lastChunkX || cz !== lastChunkZ) {
    lastChunkX = cx;
    lastChunkZ = cz;

    const pending = [];
    for (let dx = -renderDistance; dx <= renderDistance; dx++) {
      for (let dz = -renderDistance; dz <= renderDistance; dz++) {
        const nx = cx + dx;
        const nz = cz + dz;
        const key = nx + "," + nz;
        if (!chunks[key]) pending.push({ x: nx, z: nz, key, distance: dx * dx + dz * dz });
      }
    }
    pending.sort((a, b) => a.distance - b.distance);
    chunkGenerationQueue = pending;
    chunkGenerationCursor = 0;

    for (const key in chunks) {
      const comma = key.indexOf(",");
      const chunkX = Number(key.slice(0, comma));
      const chunkZ = Number(key.slice(comma + 1));
      if (Math.abs(chunkX - cx) > renderDistance || Math.abs(chunkZ - cz) > renderDistance) {
        removeChunkMesh(key);
      }
    }

    despawnFoxesOutsideRange(cx, cz, renderDistance);
    despawnCatsOutsideRange(cx, cz, renderDistance);
    despawnFishesOutsideRange(cx, cz, renderDistance);
  }

  if (chunkGenerationCursor < chunkGenerationQueue.length) {
    const next = chunkGenerationQueue[chunkGenerationCursor++];
    if (!chunks[next.key]) generateChunk(next.x, next.z);
  }
}

const controls = { forward: false, back: false, left: false, right: false, jump: false, sneak: false };

let joyX = 0; 
let joyY = 0;

function bindBtn(id, key) {
  const b = document.getElementById(id);
  b.ontouchstart = () => controls[key] = true;
  b.ontouchend = () => controls[key] = false;
  b.onmousedown = () => controls[key] = true;
  b.onmouseup = () => controls[key] = false;
}

bindBtn("jumpBtn", "jump");
bindBtn("sneakBtn", "sneak");
let yaw = 0;
let pitch = 0;

document.body.onclick = (e) => {
  if (document.body.requestPointerLock) {
    document.body.requestPointerLock();
  } else if (document.body.webkitRequestPointerLock) {
    document.body.webkitRequestPointerLock();
  }
};

document.getElementById('container').addEventListener("mousemove", e => {
  if (document.pointerLockElement === document.body) {
    yaw -= e.movementX * 0.1;
    pitch -= e.movementY * 0.1;
    pitch = Math.max(-89, Math.min(89, pitch));
  }
});

let lastTouchX, lastTouchY;

const touchData = new Map();

document.getElementById('container').addEventListener("touchstart", (e) => {
  for (const touch of e.changedTouches) {
    touchData.set(touch.identifier, {
      lastX: touch.clientX,
      lastY: touch.clientY
    });
  }
}, { passive: true });

document.getElementById('container').addEventListener("touchmove", (e) => {
  for (const touch of e.changedTouches) {
    const data = touchData.get(touch.identifier);
    if (!data) continue;
    const dx = touch.clientX - data.lastX;
    const dy = touch.clientY - data.lastY;
    yaw -= dx * 0.2;
    pitch -= dy * 0.2;
    pitch = Math.max(-89, Math.min(89, pitch));
    data.lastX = touch.clientX;
    data.lastY = touch.clientY;
  }
}, { passive: true });

document.getElementById('container').addEventListener("touchend", (e) => {
  for (const touch of e.changedTouches) {
    touchData.delete(touch.identifier);
  }
}, { passive: true });

document.getElementById('container').addEventListener("touchcancel", (e) => {
  touchData.clear();
}, { passive: true });

let velocityY = 0;
let onGround = true;
const player = { width: 0.6, height: 1.8 };

let footstepTimer = 0;
const footstepInterval = 0.35;

function isBlockSolid(bx, by, bz) {
  if (by < minHeight) return false;

  const key = blockKey(bx, by, bz);
  const cached = blockSolidityCache.get(key);
  if (cached !== undefined) return cached;

  const placed = placedBlocks.get(key);
  let result = false;

  if (placed === "air") {
    result = false;
  } else if (placed && isSolid(placed)) {
    result = true;
  } else if (!placed) {
    if (treeBlocks.has(key)) {
      result = true;
    } else {
      const surface = getHeight(bx, bz);
      if (by < surface) result = !isCaveAt(bx, by, bz, surface);
      else if (solidBlocks.has(key)) result = true;
    }
  }

  if (blockSolidityCache.size >= 32768) blockSolidityCache.clear();
  blockSolidityCache.set(key, result);
  return result;
}

function canMove3D(x, cameraY, z) {
  const half = player.width / 2;
  const feetY = Math.round((cameraY - 1.65) * 1000) / 1000;
  const x0 = Math.floor(x - half);
  const x1 = Math.floor(x + half);
  const z0 = Math.floor(z - half);
  const z1 = Math.floor(z + half);
  const y0 = Math.floor(feetY);
  const y1 = Math.floor(feetY + 0.9);
  const y2 = Math.floor(feetY + 1.7);
  const px0 = x - half, px1 = x + half, pz0 = z - half, pz1 = z + half;

  for (let bx = x0; bx <= x1; bx++) {
    for (let bz = z0; bz <= z1; bz++) {
      for (let by = y0; by <= y2; by++) {
        const type = placedBlocks.get(blockKey(bx, by, bz));
        if (Blocks.isThin(type) && thinHitsPlayer(type, bx, by, bz, x, feetY, z)) return false;
      }
    }
  }

  if (playerHitsBlock(x0, y0, z0, px0, pz0, feetY) || playerHitsBlock(x1, y0, z0, px1, pz0, feetY) ||
      playerHitsBlock(x0, y0, z1, px0, pz1, feetY) || playerHitsBlock(x1, y0, z1, px1, pz1, feetY)) return false;
  if (playerHitsBlock(x0, y1, z0, px0, pz0, feetY) || playerHitsBlock(x1, y1, z0, px1, pz0, feetY) ||
      playerHitsBlock(x0, y1, z1, px0, pz1, feetY) || playerHitsBlock(x1, y1, z1, px1, pz1, feetY)) return false;
  if (playerHitsBlock(x0, y2, z0, px0, pz0, feetY) || playerHitsBlock(x1, y2, z0, px1, pz0, feetY) ||
      playerHitsBlock(x0, y2, z1, px0, pz1, feetY) || playerHitsBlock(x1, y2, z1, px1, pz1, feetY)) return false;
  return true;
}

function playerHitsBlock(bx, by, bz, px, pz, feetY) {
  const placed = placedBlocks.get(blockKey(bx, by, bz));
  if (placed !== undefined && isStairsType(placed)) {
    const top = by + stairTopHeight(placed, px - bx, pz - bz);
    return top > feetY + 0.001 && by < feetY + 1.8;
  }
  if (Blocks.isThin(placed)) return false;
  return isBlockSolid(bx, by, bz);
}

function isSolid(type) {
  return !Blocks.variant(type)?.open && Blocks.get(type)?.solid !== false;
}

function buildFlowerMesh(type, coords) {
  const positions = [], uvs = [], indices = [];
  const geo = Blocks.geometry(type);
  for (const [x, y, z] of coords) {
    const base = positions.length / 3;
    const inset = geo.inset;
    const left = x + inset, right = x + 1 - inset;
    const near = z + inset, far = z + 1 - inset;
    const bottom = y + geo.bottom, top = y + geo.top;
    positions.push(
      left, bottom, z + 0.5, right, bottom, z + 0.5,
      right, top, z + 0.5, left, top, z + 0.5,
      x + 0.5, bottom, near, x + 0.5, bottom, far,
      x + 0.5, top, far, x + 0.5, top, near
    );
    uvs.push(0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1);
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3,
                 base + 4, base + 5, base + 6, base + 4, base + 6, base + 7);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, materials[type]);
  mesh.userData.blockType = type;
  mesh.castShadow = false;
  mesh.receiveShadow = true;
  return mesh;
}

function buildTorchMesh(type, x, y, z) {
  const { inset: a, bottom: lo, top: hi } = Blocks.geometry(type);
  const b = 1 - a;
  const positions = [
    x + a, y + lo, z + 0.5,  x + b, y + lo, z + 0.5,
    x + b, y + hi, z + 0.5,  x + a, y + hi, z + 0.5,
    x + 0.5, y + lo, z + a,  x + 0.5, y + lo, z + b,
    x + 0.5, y + hi, z + b,  x + 0.5, y + hi, z + a
  ];
  const normals = [
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
    1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0
  ];
  const uvs = [
    0, 0, 1, 0, 1, 1, 0, 1,
    0, 0, 1, 0, 1, 1, 0, 1
  ];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]);
  const mesh = new THREE.Mesh(geometry, materials[type]);
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  return mesh;
}

function isLightOpaque(bx, by, bz) {
  if (by < minHeight) return false;

  const key = blockKey(bx, by, bz);
  const cached = lightOpaqueCache.get(key);
  if (cached !== undefined) return cached;

  const placed = placedBlocks.get(key);
  let result = false;

  if (placed) {
    result = placed !== "air" && !Blocks.get(placed)?.lightPassing;
  } else if (treeBlocks.has(key)) {
    result = !getBlockTypeSet("leaves").has(key);
  } else {
    const surface = getHeight(bx, bz);
    if (by < surface) result = !isCaveAt(bx, by, bz, surface);
  }

  if (lightOpaqueCache.size >= 65536) lightOpaqueCache.clear();
  lightOpaqueCache.set(key, result);
  return result;
}

function torchLineOfSight(x0, y0, z0, x1, y1, z1) {
  let cx = Math.floor(x0), cy = Math.floor(y0), cz = Math.floor(z0);
  const ex = Math.floor(x1), ey = Math.floor(y1), ez = Math.floor(z1);
  if (cx === ex && cy === ey && cz === ez) return true;

  const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
  const stepX = dx > 0 ? 1 : -1, stepY = dy > 0 ? 1 : -1, stepZ = dz > 0 ? 1 : -1;
  const tDeltaX = dx !== 0 ? Math.abs(1 / dx) : Infinity;
  const tDeltaY = dy !== 0 ? Math.abs(1 / dy) : Infinity;
  const tDeltaZ = dz !== 0 ? Math.abs(1 / dz) : Infinity;
  let tMaxX = dx !== 0 ? ((dx > 0 ? cx + 1 - x0 : x0 - cx) * tDeltaX) : Infinity;
  let tMaxY = dy !== 0 ? ((dy > 0 ? cy + 1 - y0 : y0 - cy) * tDeltaY) : Infinity;
  let tMaxZ = dz !== 0 ? ((dz > 0 ? cz + 1 - z0 : z0 - cz) * tDeltaZ) : Infinity;

  const maxSteps = Math.abs(ex - cx) + Math.abs(ey - cy) + Math.abs(ez - cz);
  for (let i = 0; i < maxSteps; i++) {
    if (tMaxX < tMaxY && tMaxX < tMaxZ) { cx += stepX; tMaxX += tDeltaX; }
    else if (tMaxY < tMaxZ)             { cy += stepY; tMaxY += tDeltaY; }
    else                                { cz += stepZ; tMaxZ += tDeltaZ; }

    if (cx === ex && cy === ey && cz === ez) return true;
    if (isLightOpaque(cx, cy, cz)) return false;
  }
  return true;
}

const TORCH_LOS_SAMPLES = [
  [0, 0, 0], [0, -1.1, 0],
  [2, 0, 0], [-2, 0, 0], [0, 0, 2], [0, 0, -2]
];
const TORCH_MAX_DIST = 100;
const TORCH_BASE_INTENSITY = 1.8;

function updateTorchLights(dtSeconds) {
  torchLightUpdateTimer += dtSeconds;
  if (torchLightUpdateTimer < 0.15) return;
  const elapsed = torchLightUpdateTimer;
  torchLightUpdateTimer = 0;

  const renderedTorches = Array.from(torchPositions.values());

  ensureTorchLightPoolSize(renderedTorches.length);

  const camX = camera.position.x;
  const camY = camera.position.y;
  const camZ = camera.position.z;
  const maxDistSq = TORCH_MAX_DIST * TORCH_MAX_DIST;
  const fadeLerp = 1 - Math.exp(-elapsed * 12);

  for (let i = 0; i < torchLightPool.length; i++) {
    const point = torchLightPool[i];
    const torch = renderedTorches[i];
    if (!torch) {
      point.visible = false;
      continue;
    }

    const lx = torch.x + 0.5, ly = torch.y + 0.62, lz = torch.z + 0.5;
    point.position.set(lx, ly, lz);

    const ddx = lx - camX, ddy = ly - camY, ddz = lz - camZ;
    let target = 0;
    if (ddx * ddx + ddy * ddy + ddz * ddz <= maxDistSq) {
      let seen = 0;
      for (let s = 0; s < TORCH_LOS_SAMPLES.length; s++) {
        const o = TORCH_LOS_SAMPLES[s];
        if (torchLineOfSight(lx, ly, lz, camX + o[0], camY + o[1], camZ + o[2])) {
          if (++seen >= 2) break;
        }
      }
      target = Math.min(1, seen / 2);
    }

    if (torch.fade === undefined) torch.fade = target;
    else torch.fade += (target - torch.fade) * fadeLerp;

    point.intensity = TORCH_BASE_INTENSITY * torch.fade;
    point.visible = true;
  }
}

const centerRayNdc = new THREE.Vector2(0, 0);

const targetBlockOutline = new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(1.006, 1.006, 1.006)),
  new THREE.LineBasicMaterial({
    color: 0x013367,
    transparent: true,
    opacity: 0.95,
    depthTest: true
  })
);
targetBlockOutline.visible = false;
targetBlockOutline.renderOrder = 10;
targetBlockOutline.raycast = () => {};
scene.add(targetBlockOutline);

let currentTarget = null;

function updateTargetBlockOutline() {
  raycaster.setFromCamera(centerRayNdc, camera);
  const intersects = raycaster.intersectObjects(scene.children, true);
  const hit = intersects.find((item) => item.object !== targetBlockOutline && item.face);

  if (!hit) {
    targetBlockOutline.visible = false;
    currentTarget = null;
    return;
  }

  const { x, y, z } = targetCell(hit);

  targetBlockOutline.position.set(x + 0.5, y + 0.5, z + 0.5);
  targetBlockOutline.visible = true;
  currentTarget = {
    x, y, z,
    key: blockKey(x, y, z),
    type: hit.object.userData.blockType || materialToType.get(hit.object.material) || "stone"
  };
}

const DEFAULT_BREAK_TIME = 2;
const PICKAXE_DEFAULT_SPEED = 2;
const BREAK_COOLDOWN = 0.2;
const BREAK_HIT_SOUND_INTERVAL = 0.25;

let breakHeld = false;
const breakState = { key: null, progress: 0, cooldown: 0, soundTimer: 0 };

function setGameMode(mode) {
  if (!GAME_MODES.includes(mode)) return false;
  if (mode !== gameMode && typeof onGameModeChange === "function") onGameModeChange(mode);
  gameMode = mode;
  try { parent.postMessage({ type: "catcraft-mode", mode }, "*"); } catch (err) {}
  if (typeof refreshModeUI === "function") refreshModeUI();
  return true;
}

function getBreakDuration(type) {
  if (gameMode === "creative") return CREATIVE_BREAK_TIME;
  let t = Blocks.get(type)?.breakTime ?? DEFAULT_BREAK_TIME;
  if (selectedItem === "pickaxe") {
    t /= Blocks.get(type)?.pickaxeSpeed ?? PICKAXE_DEFAULT_SPEED;
  }
  return t;
}

const CRACK_STAGES = 10;
const crackMaterials = (() => {
  const rng = mulberry32(2024);
  const order = [];
  const seen = new Set();
  const walkers = [];
  const resetWalker = (w) => { w.x = 7.5; w.y = 7.5; w.a = rng() * Math.PI * 2; };
  for (let i = 0; i < 6; i++) { const w = {}; resetWalker(w); w.a = (i / 6) * Math.PI * 2 + rng(); walkers.push(w); }
  for (let step = 0; step < 400 && order.length < 120; step++) {
    for (const w of walkers) {
      w.a += (rng() - 0.5) * 1.2;
      w.x += Math.cos(w.a);
      w.y += Math.sin(w.a);
      const px = Math.round(w.x), py = Math.round(w.y);
      if (px < 0 || py < 0 || px > 15 || py > 15) { resetWalker(w); continue; }
      const k = py * 16 + px;
      if (!seen.has(k)) { seen.add(k); order.push(k); }
    }
  }

  const list = [];
  for (let stage = 0; stage < CRACK_STAGES; stage++) {
    const canvas = document.createElement("canvas");
    canvas.width = 16; canvas.height = 16;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "rgba(0,0,0,0.7)";
    const count = Math.round(((stage + 1) / CRACK_STAGES) * order.length);
    for (let i = 0; i < count; i++) {
      ctx.fillRect(order[i] % 16, Math.floor(order[i] / 16), 1, 1);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.magFilter = THREE.NearestFilter;
    tex.minFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    list.push(new THREE.MeshBasicMaterial({
      map: tex,
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1
    }));
  }
  return list;
})();

const breakOverlay = new THREE.Mesh(new THREE.BoxGeometry(1.004, 1.004, 1.004), crackMaterials[0]);
breakOverlay.visible = false;
breakOverlay.renderOrder = 9;
breakOverlay.raycast = () => {};
scene.add(breakOverlay);

function resetBreaking() {
  breakState.key = null;
  breakState.progress = 0;
  breakState.soundTimer = 0;
  breakOverlay.visible = false;
}

function updateBreaking(dtSeconds) {
  if (breakState.cooldown > 0) breakState.cooldown -= dtSeconds;

  const target = currentTarget;
  if (!breakHeld || !target) {
    if (breakState.key !== null) resetBreaking();
    return;
  }
  if (breakState.cooldown > 0) return;

  if (target.key !== breakState.key) {
    resetBreaking();
    breakState.key = target.key;
  }

  breakState.progress += dtSeconds / getBreakDuration(target.type);

  breakState.soundTimer -= dtSeconds;
  if (breakState.soundTimer <= 0) {
    breakState.soundTimer = BREAK_HIT_SOUND_INTERVAL;
    playAudio("step");
  }

  if (breakState.progress >= 1) {
    const eatsBerry = isSurvival() && selectedItem === "blueberry";
    breakBlockAt(target.x, target.y, target.z);
    if (eatsBerry) eatBerry();
    resetBreaking();
    breakState.cooldown = BREAK_COOLDOWN;
    return;
  }

  const stage = Math.min(CRACK_STAGES - 1, Math.floor(breakState.progress * CRACK_STAGES));
  breakOverlay.material = crackMaterials[stage];
  breakOverlay.position.set(target.x + 0.5, target.y + 0.5, target.z + 0.5);
  breakOverlay.visible = true;
}

function stopBreaking() {
  breakHeld = false;
  resetBreaking();
}

function placeBlock() {
    raycaster.setFromCamera(centerRayNdc, camera);
    const intersects = raycaster.intersectObjects(scene.children, true);
    if (intersects.length === 0) return;

    const hit = intersects[0];
    const point = hit.point;
    const normal = hit.face.normal;

    const { x, y, z } = targetCell(hit);
    const key = blockKey(x, y, z);

    const hitType = hit.object.userData.blockType;
    const targetType = placedBlocks.get(key) || (hitType && getBlockTypeSet(hitType).has(key) ? hitType : null);
    const action = Blocks.actions[Blocks.get(targetType)?.onUse];
    if (action) {
        action(x, y, z);
        return;
    }

    let newX = hit.object.userData.thin ? x + Math.round(normal.x) : Math.floor(point.x + normal.x * 0.5);
    let newY = hit.object.userData.thin ? y + Math.round(normal.y) : Math.floor(point.y + normal.y * 0.5);
    let newZ = hit.object.userData.thin ? z + Math.round(normal.z) : Math.floor(point.z + normal.z * 0.5);

    const fish = findFishNear(newX, newY, newZ);
    if (fish) {
        damageMob(fish, camera.position.x, camera.position.z);
        playBlockSound('break');
        if (fish.hp <= 0) {
            if (giveFishToPlayer()) {
                scene.remove(fish.mesh);
                const fishIndex = fishes.indexOf(fish);
                if (fishIndex !== -1) fishes.splice(fishIndex, 1);
            } else {
                fish.hp = 1;
                redrawHealthBar(fish.healthBar, fish.hp / fish.maxHp);
            }
        } else {
            fish.state = FISH_STATE.FLEE;
            fish.stateTimer = 1.5 + rand(fish.x, fish.z + newY) * 1.5;
        }
        return;
    }

    const itemDef = Blocks.get(selectedItem);
    if (!itemDef || itemDef.placeable === false) return;
    if (isSurvival() && (hotbarCounts[selectedSlot] || 0) <= 0) return;

    if (itemDef.needsGround) {
        if (isBlockSolid(newX, newY, newZ) || !isBlockSolid(newX, newY - 1, newZ)) return;
    }

    const isSlab = itemDef.model === "slab";
    const sameSlab = (k) => isSlab && Blocks.variant(placedBlocks.get(k))?.item === selectedItem;
    let slabMerge = false;
    if (sameSlab(key) && normal.y * (Blocks.variant(placedBlocks.get(key)).half === "bottom" ? 1 : -1) > 0.5) {
        [newX, newY, newZ] = [x, y, z];
        slabMerge = true;
    } else if (sameSlab(blockKey(newX, newY, newZ))) {
        slabMerge = true;
    }
    const slabHalf = normal.y < -0.5 || (normal.y < 0.5 && point.y - Math.floor(point.y) > 0.5) ? "top" : "bottom";

    const newKey = blockKey(newX, newY, newZ);
    if (!slabMerge && Blocks.isThin(placedBlocks.get(newKey))) return;
    const isDoor = itemDef.model === "door";
    const upperKey = blockKey(newX, newY + 1, newZ);
    if (isDoor) {
        const upper = placedBlocks.get(upperKey);
        if ((upper && upper !== "air") || isBlockSolid(newX, newY + 1, newZ) || !isBlockSolid(newX, newY - 1, newZ)) return;
    }

    const isBed = itemDef.model === "bed";
    const bedDir = isBed ? stairsDirFromCamera() : null;
    let headX = newX, headZ = newZ;
    if (isBed) {
        [headX, , headZ] = partnerPos(`${selectedItem}_${bedDir}_foot`, newX, newY, newZ);
        const head = placedBlocks.get(blockKey(headX, newY, headZ));
        if ((head && head !== "air") || isBlockSolid(headX, newY, headZ) ||
            !isBlockSolid(newX, newY - 1, newZ) || !isBlockSolid(headX, newY - 1, headZ)) return;
    }

    playBlockSound('place');

    const placedType = isSlab
      ? (slabMerge ? itemDef.base : `${selectedItem}_${slabHalf}`)
      : itemDef.model === "stairs"
      ? Blocks.stairsName(itemDef.base, stairsDirFromCamera())
      : isDoor ? `${selectedItem}_${stairsDirFromCamera()}_closed_bottom`
      : isBed ? `${selectedItem}_${bedDir}_foot`
      : itemDef.model === "window" ? `${selectedItem}_${stairsDirFromCamera()}`
      : itemDef.places || selectedItem;

    if (isBed) {
        const headKey = blockKey(headX, newY, headZ);
        const headType = `${selectedItem}_${bedDir}_head`;
        setPlacedBlock(headKey, headType);
        solidBlocks.add(headKey);
        for (const t in blockTypeSets) blockTypeSets[t].delete(headKey);
        waterBlocksGlobal.delete(headKey);
        waterLevels.delete(headKey);
        getBlockTypeSet(headType).add(headKey);
        invalidateLightAround(headX, headZ);
        rebuildChunkAtBlock(headX, headZ);
    }

    if (isDoor) {
        const topType = placedType.replace("_bottom", "_top");
        setPlacedBlock(upperKey, topType);
        solidBlocks.add(upperKey);
        for (const t in blockTypeSets) blockTypeSets[t].delete(upperKey);
        waterBlocksGlobal.delete(upperKey);
        waterLevels.delete(upperKey);
        getBlockTypeSet(topType).add(upperKey);
        invalidateLightAround(newX, newZ);
    }
    setPlacedBlock(newKey, placedType);
    if (isSolid(placedType)) solidBlocks.add(newKey);

    for (const t in blockTypeSets) blockTypeSets[t].delete(newKey);
    if (itemDef.fluid) {
        waterBlocksGlobal.add(newKey);
        waterLevels.set(newKey, 0);
        enqueueWaterFlow(newKey);
        markChunkDirtyAt(newX, newZ);
    } else {
        waterBlocksGlobal.delete(newKey);
        waterLevels.delete(newKey);
        if (placedType !== "air" && placedType !== "fish") getBlockTypeSet(placedType).add(newKey);
    }

    if (itemDef.container) {
        chests[newKey] = new Array(27).fill("");
    }

    leafDecayQueue.delete(newKey);
    if (placedType === "leaves") persistentLeaves.add(newKey);
    else persistentLeaves.delete(newKey);
    saplingGrowAt.delete(newKey);
    if (placedType === "sapling") saplingGrowAt.set(newKey, saplingClock + SAPLING_GROW_SECONDS);
    bushRipeAt.delete(newKey);
    if (placedType === BUSH_EMPTY) bushRipeAt.set(newKey, berryClock + BERRY_GROW_SECONDS);

    const cx = Math.floor(newX / chunkSize);
    const cz = Math.floor(newZ / chunkSize);
    const chunkKey = cx + "," + cz;
    invalidateLightAround(newX, newZ);
    if (chunks[chunkKey]) removeChunkMesh(chunkKey);
    generateChunk(cx, cz);
    if (isBed) rebuildChunkAtBlock(headX, headZ);
    scareFoxesAt(newX + 0.5, newY, newZ + 0.5);
    scareCatsAt(newX + 0.5, newY, newZ + 0.5);
    consumeSelectedItem();
}

const HP_MAX = 20;
const HUNGER_MAX = 20;
const AIR_MAX = 20;
const FALL_SAFE_DISTANCE = 3;
const HUNGER_BLOCKS_PER_POINT = 100;
const REGEN_MIN_HUNGER = 18;
const REGEN_INTERVAL = 4;
const STARVE_INTERVAL = 4;
const STARVE_CAN_KILL = false;
const DROWN_INTERVAL = 1;
const DROWN_DAMAGE = 2;
const BERRY_FOOD = 2;
const PLAYER_EYE_HEIGHT = 1.65;
const SPAWN_X = 20, SPAWN_Z = 20;

const vitals = { hp: HP_MAX, hunger: HUNGER_MAX, hungerEnabled: true, air: AIR_MAX };
let regenTimer = 0, starveTimer = 0, drownTimer = 0;
let vitalsLastX = NaN, vitalsLastZ = NaN;
let fallPeakY = null, fallImmune = false;
let vitalsSig = "";

const vitalsUI = (() => {
  const root = document.getElementById("vitals");
  if (!root) return null;
  const mask = (rows) => {
    let d = "";
    rows.forEach((row, y) => { for (let x = 0; x < row.length; x++) if (row[x] === "X") d += `M${x} ${y}h1v1h-1z`; });
    const svg = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 ${rows[0].length} ${rows.length}' shape-rendering='crispEdges'><path d='${d}'/></svg>`;
    return `url("data:image/svg+xml,${encodeURIComponent(svg)}")`;
  };
  root.style.setProperty("--mask-heart", mask([
    ".XX...XX.", "XXXX.XXXX", "XXXXXXXXX", "XXXXXXXXX", ".XXXXXXX.", "..XXXXX..", "...XXX...", "....X...."
  ]));
  root.style.setProperty("--mask-food", mask([
    "....XXX..", "...XXXXX.", "...XXXXX.", "...XXXXX.", "....XXX..", "...XX....", "..XX.....", ".XX......", "XXX......"
  ]));
  root.style.setProperty("--mask-air", mask([
    "..XXXX..", ".XXXXXX.", "XXXXXXXX", "XXXXXXXX", "XXXXXXXX", "XXXXXXXX", ".XXXXXX.", "..XXXX.."
  ]));
  const makeRow = (id, cls) => {
    const row = document.getElementById(id);
    row.innerHTML = "";
    const icons = [];
    for (let i = 0; i < 10; i++) {
      const icon = document.createElement("span");
      icon.className = "vit " + cls;
      row.appendChild(icon);
      icons.push(icon);
    }
    return { row, icons };
  };
  return { root, hp: makeRow("hpRow", "vit-heart"), hunger: makeRow("hungerRow", "vit-food"), air: makeRow("airRow", "vit-air") };
})();

function renderVitals() {
  if (!vitalsUI) return;
  const surv = isSurvival();
  const hp = Math.ceil(vitals.hp), food = Math.ceil(vitals.hunger), bubbles = Math.ceil(vitals.air / 2);
  const showAir = vitals.air < AIR_MAX;
  const sig = [surv, hp, food, vitals.hungerEnabled, bubbles, showAir].join("|");
  if (sig === vitalsSig) return;
  vitalsSig = sig;
  vitalsUI.root.style.display = surv ? "flex" : "none";
  const fill = (part, units) => part.icons.forEach((icon, i) => {
    icon.style.setProperty("--f", Math.max(0, Math.min(1, (units - i * 2) / 2)));
  });
  fill(vitalsUI.hp, hp);
  fill(vitalsUI.hunger, food);
  vitalsUI.air.icons.forEach((icon, i) => icon.style.setProperty("--f", i < bubbles ? 1 : 0));
  vitalsUI.hunger.row.style.display = vitals.hungerEnabled ? "" : "none";
  vitalsUI.air.row.style.display = showAir ? "" : "none";
}

function hurtFlash() {
  const el = document.getElementById("hurtFlash");
  if (!el) return;
  el.classList.remove("on");
  void el.offsetWidth;
  el.classList.add("on");
}

function damagePlayer(amount, cause) {
  if (!isSurvival() || amount <= 0) return;
  vitals.hp = Math.max(0, vitals.hp - amount);
  hurtFlash();
  if (vitals.hp <= 0) killPlayer(cause);
}

function killPlayer(cause) {
  const text = { fall: "You fell from a great height", starve: "You starved to death", drown: "You drowned" }[cause] || "You died";
  if (window.chatPrint) window.chatPrint(text + ". Respawned.", "error");
  respawnPlayer();
}

function respawnPlayer() {
  let sx = SPAWN_X, sz = SPAWN_Z;
  search:
  for (let r = 0; r <= 24; r++) {
    for (let dx = -r; dx <= r; dx++) {
      for (let dz = -r; dz <= r; dz++) {
        if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
        if (getHeight(SPAWN_X + dx, SPAWN_Z + dz) >= waterLevel) { sx = SPAWN_X + dx; sz = SPAWN_Z + dz; break search; }
      }
    }
  }
  const atBed = bedRespawnPosition();
  if (atBed) {
    camera.position.set(...atBed);
  } else {
    const y = getGroundBelow(sx, getHeight(sx, sz) + 40, sz) + PLAYER_EYE_HEIGHT;
    camera.position.set(sx + 0.5, y, sz + 0.5);
  }
  velocityY = 0;
  onGround = true;
  vitals.hp = HP_MAX;
  vitals.hunger = HUNGER_MAX;
  vitals.air = AIR_MAX;
  regenTimer = starveTimer = drownTimer = 0;
  vitalsLastX = NaN;
  resetFall();
}

function resetFall() { fallPeakY = null; fallImmune = true; }

function trackFall(y, swimming) {
  if (swimming || fallImmune) { fallPeakY = null; return; }
  fallPeakY = fallPeakY === null ? y : Math.max(fallPeakY, y);
}

function landPlayer(ground) {
  const peak = fallPeakY, immune = fallImmune;
  fallPeakY = null;
  fallImmune = false;
  if (peak === null || immune || !isSurvival()) return;
  const feetY = Math.floor(ground - PLAYER_EYE_HEIGHT + 0.05);
  if (waterBlocksGlobal.has(blockKey(Math.floor(camera.position.x), feetY, Math.floor(camera.position.z)))) return;
  const damage = Math.ceil(peak - ground - FALL_SAFE_DISTANCE);
  if (damage > 0) damagePlayer(damage, "fall");
}

function setHungerEnabled(on) {
  vitals.hungerEnabled = !!on;
  starveTimer = 0;
  renderVitals();
}

function eatBerry() {
  consumeSelectedItem();
  if (vitals.hungerEnabled) vitals.hunger = Math.min(HUNGER_MAX, vitals.hunger + BERRY_FOOD);
}

function updateVitals(dtSeconds, headUnderwater) {
  const x = camera.position.x, z = camera.position.z;
  const moved = Number.isNaN(vitalsLastX) ? 0 : Math.hypot(x - vitalsLastX, z - vitalsLastZ);
  vitalsLastX = x;
  vitalsLastZ = z;
  if (gamePaused || !isSurvival()) { renderVitals(); return; }
  const dt = dtSeconds;

  if (vitals.hungerEnabled && moved < 2) {
    vitals.hunger = Math.max(0, vitals.hunger - moved / HUNGER_BLOCKS_PER_POINT);
  }

  if (vitals.hungerEnabled && vitals.hunger <= 0) {
    starveTimer += dt;
    if (starveTimer >= STARVE_INTERVAL) {
      starveTimer = 0;
      if (vitals.hp > 1 || STARVE_CAN_KILL) damagePlayer(1, "starve");
    }
  } else {
    starveTimer = 0;
  }

  const fed = !vitals.hungerEnabled || vitals.hunger >= REGEN_MIN_HUNGER;
  if (fed && vitals.hp > 0 && vitals.hp < HP_MAX) {
    regenTimer += dt;
    if (regenTimer >= REGEN_INTERVAL) {
      regenTimer = 0;
      vitals.hp = Math.min(HP_MAX, vitals.hp + 1);
    }
  } else {
    regenTimer = 0;
  }

  if (headUnderwater) {
    vitals.air = Math.max(0, vitals.air - dt);
    if (vitals.air <= 0) {
      drownTimer += dt;
      if (drownTimer >= DROWN_INTERVAL) {
        drownTimer = 0;
        damagePlayer(DROWN_DAMAGE, "drown");
      }
    }
  } else {
    vitals.air = Math.min(AIR_MAX, vitals.air + dt * 6);
    drownTimer = 0;
  }

  renderVitals();
}

function rebuildChunkAtBlock(x, z) {
  const cx = Math.floor(x / chunkSize), cz = Math.floor(z / chunkSize);
  const chunkKey = cx + "," + cz;
  if (chunks[chunkKey]) removeChunkMesh(chunkKey);
  generateChunk(cx, cz);
}

function setBushType(key, type) {
  setPlacedBlock(key, type);
  getBlockTypeSet(BUSH_FULL).delete(key);
  getBlockTypeSet(BUSH_EMPTY).delete(key);
  getBlockTypeSet(type).add(key);
}

function harvestBush(x, y, z) {
  const key = blockKey(x, y, z);
  playBlockSound('place');
  setBushType(key, BUSH_EMPTY);
  bushRipeAt.set(key, berryClock + BERRY_GROW_SECONDS);
  if (isSurvival()) {
    const n = 2 + Math.floor(Math.random() * 2);
    for (let i = 0; i < n; i++) {
      spawnDrop("blueberry", 1, x + 0.5, y + 0.6, z + 0.5, (Math.random() - 0.5) * 1.8, 2.2, (Math.random() - 0.5) * 1.8);
    }
  }
  rebuildChunkAtBlock(x, z);
}

function saplingTreeParts(x, y, z) {
  const parts = [];
  for (let i = 0; i < 7; i++) parts.push([x, y + i, z, "log"]);
  [1, 2, 1, 2, 1, 1].forEach((radius, i) => {
    const narrow = i % 2 === 0;
    for (let dx = -radius; dx <= radius; dx++) {
      for (let dz = -radius; dz <= radius; dz++) {
        if ((dx === 0 && dz === 0) || Math.abs(dx) + Math.abs(dz) > (narrow ? 1 : radius + 1)) continue;
        parts.push([x + dx, y + 1 + i, z + dz, "leaves"]);
      }
    }
  });
  parts.push([x, y + 7, z, "leaves"]);
  return parts;
}

function isCellFree(key) {
  const placed = placedBlocks.get(key);
  if (placed) return placed === "air";
  if (solidBlocks.has(key) || waterBlocksGlobal.has(key)) return false;
  return !Object.values(blockTypeSets).some((set) => set.has(key));
}

function growSapling(key) {
  const [x, y, z] = key.split(",").map(Number);
  if (!getChunk(x, z)) return false;
  const soil = blockTypeForDrop(blockKey(x, y - 1, z));
  if (soil !== "dirt" && soil !== "grass") return false;

  const px = Math.floor(camera.position.x), py = Math.floor(camera.position.y), pz = Math.floor(camera.position.z);
  for (let i = 0; i < 7; i++) {
    if (i > 0 && !isCellFree(blockKey(x, y + i, z))) return false;
    if (px === x && pz === z && Math.abs(py - (y + i)) <= 1) return false;
  }

  const dirty = new Map();
  for (const [bx, by, bz, type] of saplingTreeParts(x, y, z)) {
    const k = blockKey(bx, by, bz);
    if (k !== key && !isCellFree(k)) continue;
    if (bx === px && bz === pz && Math.abs(by - py) <= 1) continue;
    setPlacedBlock(k, type);
    solidBlocks.add(k);
    for (const t in blockTypeSets) blockTypeSets[t].delete(k);
    getBlockTypeSet(type).add(k);
    dirty.set(Math.floor(bx / chunkSize) + "," + Math.floor(bz / chunkSize), [bx, bz]);
  }
  for (const [, [bx, bz]] of dirty) invalidateLightAround(bx, bz);
  for (const [chunkKey, [bx, bz]] of dirty) if (chunks[chunkKey]) rebuildChunkAtBlock(bx, bz);
  return true;
}

function updateSaplings(dtSeconds) {
  saplingClock += dtSeconds;
  saplingCheckTimer += dtSeconds;
  if (saplingCheckTimer < 1) return;
  saplingCheckTimer = 0;
  for (const [key, growAt] of saplingGrowAt) {
    if (saplingClock < growAt) continue;
    if (placedBlocks.get(key) !== "sapling" || growSapling(key)) saplingGrowAt.delete(key);
  }
}

function updateBerries(dtSeconds) {
  berryClock += dtSeconds;
  berryCheckTimer += dtSeconds;
  if (berryCheckTimer < 1) return;
  berryCheckTimer = 0;
  const dirty = new Map();
  for (const [key, ripeAt] of bushRipeAt) {
    if (berryClock < ripeAt) continue;
    bushRipeAt.delete(key);
    if (placedBlocks.get(key) !== BUSH_EMPTY) continue;
    setBushType(key, BUSH_FULL);
    const [bx, , bz] = key.split(",").map(Number);
    dirty.set(Math.floor(bx / chunkSize) + "," + Math.floor(bz / chunkSize), [bx, bz]);
  }
  for (const [, [bx, bz]] of dirty) rebuildChunkAtBlock(bx, bz);
}

const LEAF_SUPPORT_DISTANCE = 4;
const LEAF_DECAY_DELAY = 1.5;
const LEAF_DECAY_INTERVAL = 0.4;
const LEAF_DECAY_BATCH = 2;
const leafDecayQueue = new Set();
const persistentLeaves = new Set();
let leafDecayTimer = 0;
const NEIGHBORS_6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

function treePartAt(x, y, z) {
  const key = blockKey(x, y, z);
  const placed = placedBlocks.get(key);
  if (placed !== undefined) return placed === "log" || placed === "leaves" ? placed : null;
  if (getBlockTypeSet("log").has(key)) return "log";
  if (getBlockTypeSet("leaves").has(key)) return "leaves";
  return null;
}

function isLogGrounded(x, y, z) {
  const queue = [[x, y, z]], seen = new Set([blockKey(x, y, z)]);
  for (let i = 0; i < queue.length && i < 64; i++) {
    const [cx, cy, cz] = queue[i];
    if (!treePartAt(cx, cy - 1, cz) && isBlockSolid(cx, cy - 1, cz)) return true;
    for (const [dx, dy, dz] of NEIGHBORS_6) {
      const nx = cx + dx, ny = cy + dy, nz = cz + dz, key = blockKey(nx, ny, nz);
      if (seen.has(key) || treePartAt(nx, ny, nz) !== "log") continue;
      seen.add(key);
      queue.push([nx, ny, nz]);
    }
  }
  return false;
}

function isLeafSupported(x, y, z) {
  const queue = [[x, y, z, 0]], seen = new Set([blockKey(x, y, z)]);
  for (let i = 0; i < queue.length; i++) {
    const [cx, cy, cz, dist] = queue[i];
    for (const [dx, dy, dz] of NEIGHBORS_6) {
      const nx = cx + dx, ny = cy + dy, nz = cz + dz, key = blockKey(nx, ny, nz);
      if (seen.has(key)) continue;
      seen.add(key);
      const part = treePartAt(nx, ny, nz);
      if (part === "log" && isLogGrounded(nx, ny, nz)) return true;
      if (part === "leaves" && dist + 1 < LEAF_SUPPORT_DISTANCE) queue.push([nx, ny, nz, dist + 1]);
    }
  }
  return false;
}

function scheduleLeafDecay(x, y, z) {
  const queue = [[x, y, z]], seen = new Set([blockKey(x, y, z)]);
  for (let i = 0; i < queue.length; i++) {
    const [cx, cy, cz] = queue[i];
    for (const [dx, dy, dz] of NEIGHBORS_6) {
      const nx = cx + dx, ny = cy + dy, nz = cz + dz, key = blockKey(nx, ny, nz);
      if (seen.has(key) || Math.abs(nx - x) > 6 || Math.abs(nz - z) > 6 || ny - y > 16 || y - ny > 6) continue;
      seen.add(key);
      const part = treePartAt(nx, ny, nz);
      if (!part) continue;
      queue.push([nx, ny, nz]);
      if (part === "leaves" && !persistentLeaves.has(key) && !isLeafSupported(nx, ny, nz)) {
        if (!leafDecayQueue.size) leafDecayTimer = LEAF_DECAY_DELAY;
        leafDecayQueue.add(key);
      }
    }
  }
}

function decayLeaf(key, x, y, z) {
  if (isSurvival()) spawnBlockDrops("leaves", x, y, z, key);
  setPlacedBlock(key, "air");
  solidBlocks.delete(key);
  treeBlocks.delete(key);
  for (const t in blockTypeSets) blockTypeSets[t].delete(key);
  invalidateLightAround(x, z);
  for (const dx of [-2, 0, 2]) for (const dz of [-2, 0, 2]) markChunkDirtyAt(x + dx, z + dz);
}

function updateLeafDecay(dtSeconds) {
  if (!leafDecayQueue.size) return;
  leafDecayTimer -= dtSeconds;
  if (leafDecayTimer > 0) return;
  leafDecayTimer = LEAF_DECAY_INTERVAL;

  const keys = Array.from(leafDecayQueue);
  let left = LEAF_DECAY_BATCH;
  while (left > 0 && keys.length) {
    const [key] = keys.splice(Math.floor(Math.random() * keys.length), 1);
    const [x, y, z] = key.split(",").map(Number);
    if ([-6, 6].some((dx) => [-6, 6].some((dz) => !getChunk(x + dx, z + dz)))) continue;
    leafDecayQueue.delete(key);
    if (treePartAt(x, y, z) !== "leaves" || persistentLeaves.has(key) || isLeafSupported(x, y, z)) continue;
    decayLeaf(key, x, y, z);
    left--;
  }
}

function breakBlock() {
    raycaster.setFromCamera(centerRayNdc, camera);
    const intersects = raycaster.intersectObjects(scene.children, true);
    if (intersects.length === 0) return;

    const { x, y, z } = targetCell(intersects[0]);
    breakBlockAt(x, y, z);
}

function breakBlockAt(x, y, z, hintType) {
    playBlockSound('break');

    const key = blockKey(x, y, z);
    if (isSurvival()) spawnBlockDrops(blockTypeForDrop(key, hintType), x, y, z, key);
    const wasWater = waterBlocksGlobal.has(key);
    const wasLog = blockTypeForDrop(key, hintType) === "log";
    persistentLeaves.delete(key);
    leafDecayQueue.delete(key);
    const broken = placedBlocks.get(key);
    let partner = null;
    if (["door", "bed"].includes(Blocks.get(broken)?.model)) {
        const [px, py, pz] = partnerPos(broken, x, y, z);
        const otherKey = blockKey(px, py, pz);
        if (Blocks.variant(placedBlocks.get(otherKey))?.item === Blocks.variant(broken).item) {
            setPlacedBlock(otherKey, "air");
            solidBlocks.delete(otherKey);
            for (const t in blockTypeSets) blockTypeSets[t].delete(otherKey);
            partner = [px, pz];
        }
    }
    setPlacedBlock(key, "air");
    solidBlocks.delete(key);
    waterBlocksGlobal.delete(key);
    waterLevels.delete(key);
    for (const t in blockTypeSets) blockTypeSets[t].delete(key);
    bushRipeAt.delete(key);
    saplingGrowAt.delete(key);
    treeBlocks.delete(key);
    delete chests[key];
    delete chestCounts[key];
    if (activeChestKey === key) { activeChestKey = null; chestBox.items = []; chestBox.counts = []; closeAllModals(); }

    if (wasWater) {
        scheduleWaterRecheck(x, y, z);
    }

    const cx = Math.floor(x / chunkSize);
    const cz = Math.floor(z / chunkSize);
    const chunkKey = cx + "," + cz;
    invalidateLightAround(x, z);
    if (chunks[chunkKey]) removeChunkMesh(chunkKey);
    generateChunk(cx, cz);
    if (partner) rebuildChunkAtBlock(...partner);
    if (wasLog) scheduleLeafDecay(x, y, z);
    scareFoxesAt(x + 0.5, y, z + 0.5);
    scareCatsAt(x + 0.5, y, z + 0.5);
}

function getPlayerGroundBelow(x, y, z) {
  const half = player.width / 2;
  const inset = half * 0.9;
  const samples = [
    [0, 0],
    [-inset, -inset], [-inset, inset],
    [inset, -inset], [inset, inset],
    [-inset, 0], [inset, 0], [0, -inset], [0, inset]
  ];
  let highest = minHeight;
  for (const [ox, oz] of samples) {
    const sx = x + ox;
    const sz = z + oz;
    const bx = Math.floor(sx);
    const bz = Math.floor(sz);
    const support = getGroundBelow(bx, y, bz, sx - bx, sz - bz);
    if (support > highest) highest = support;
  }
  return highest;
}

function getGroundBelow(x, y, z, fx = 0.5, fz = 0.5) {
  const surface = getHeight(x, z);

  for (let by = Math.floor(y); by >= minHeight; by--) {
    const key = blockKey(x, by, z);
    const placed = placedBlocks.get(key);

    if (placed === "air") continue;

    if (placed && isSolid(placed)) {
      if (isStairsType(placed)) return by + stairTopHeight(placed, fx, fz);
      if (Blocks.isThin(placed)) {
        if (Blocks.get(placed).model === "slab" && Blocks.variant(placed).half === "top" && by + 0.5 > y) continue;
        const top = thinTopHeight(placed, fx, fz);
        if (top < 0) continue;
        return by + top;
      }
      return by + 1;
    }

    if (!placed) {
      if (treeBlocks.has(key)) return by + 1;

      if (by < surface) {
        if (isCaveAt(x, by, z, surface)) continue;
        return by + 1;
      }
      if (solidBlocks.has(key)) return by + 1;
    }
  }
  return minHeight;
}

const clock = new THREE.Clock();

joyX = 0; 
joyY = 0; 

const joystick = document.getElementById('joystick');
const stick = document.getElementById('stick');
let joystickActive = false;
let joystickTouchId = null; 

function getStickSize() {
  return stick.offsetWidth || 40;
}

function setStickPosition(dx, dy, rect) {
  const stickSize = getStickSize();
  const halfJoystick = rect.width / 2;
  const halfStick = stickSize / 2;
  const maxDist = halfJoystick - halfStick;
  const dist = Math.hypot(dx, dy);
  if (dist > maxDist) {
    dx = (dx / dist) * maxDist;
    dy = (dy / dist) * maxDist;
  }
  stick.style.left = (halfJoystick + dx - halfStick) + 'px';
  stick.style.top = (halfJoystick + dy - halfStick) + 'px';
  joyX = dx / maxDist;
  joyY = -dy / maxDist; 
}

function resetJoystick() {
  const rect = joystick.getBoundingClientRect();
  const half = rect.width / 2;
  const stickSize = getStickSize();
  stick.style.left = (half - stickSize / 2) + 'px';
  stick.style.top = (half - stickSize / 2) + 'px';
  joyX = 0;
  joyY = 0;
  joystickActive = false;
  joystickTouchId = null;
}

function handleJoystickStart(clientX, clientY) {
  joystickActive = true;
  const rect = joystick.getBoundingClientRect();
  const centerX = rect.left + rect.width / 2;
  const centerY = rect.top + rect.height / 2;
  const dx = clientX - centerX;
  const dy = clientY - centerY;
  setStickPosition(dx, dy, rect);
}

function handleJoystickMove(clientX, clientY) {
  if (!joystickActive) return;
  const rect = joystick.getBoundingClientRect();
  const centerX = rect.left + rect.width / 2;
  const centerY = rect.top + rect.height / 2;
  const dx = clientX - centerX;
  const dy = clientY - centerY;
  setStickPosition(dx, dy, rect);
}

joystick.addEventListener('mousedown', (e) => {
  e.stopPropagation();
  handleJoystickStart(e.clientX, e.clientY);
});
document.addEventListener('mousemove', (e) => {
  if (joystickActive) handleJoystickMove(e.clientX, e.clientY);
});
document.addEventListener('mouseup', () => {
  if (joystickActive) resetJoystick();
});

joystick.addEventListener('touchstart', (e) => {
  e.preventDefault();
  e.stopPropagation();
  const touch = e.changedTouches[0];
  if (joystickTouchId === null) {
    joystickTouchId = touch.identifier;
    handleJoystickStart(touch.clientX, touch.clientY);
  }
}, { passive: false });

document.addEventListener('touchmove', (e) => {
  let targetTouch = null;
  for (const touch of e.changedTouches) {
    if (touch.identifier === joystickTouchId) {
      targetTouch = touch;
      break;
    }
  }
  if (targetTouch && joystickActive) {
    e.preventDefault();
    handleJoystickMove(targetTouch.clientX, targetTouch.clientY);
  }
}, { passive: false });

document.addEventListener('touchend', (e) => {
  for (const touch of e.changedTouches) {
    if (touch.identifier === joystickTouchId) {
      e.preventDefault();
      resetJoystick();
      break;
    }
  }
});

document.addEventListener('touchcancel', (e) => {
  if (joystickTouchId !== null) {
    resetJoystick();
  }
});

resetJoystick();
let mobUpdateAccumulator = 0;
const MOB_UPDATE_INTERVAL = 1 / 30;
let positionHudTimer = 0;

let gamePaused = false;

function togglePause(force) {
  gamePaused = (force === undefined) ? !gamePaused : !!force;

  const btn = document.getElementById("pauseBtn");
  if (btn) btn.textContent = gamePaused ? "▶" : "≡";

  const overlay = document.getElementById("pauseOverlay");
  if (overlay) overlay.style.display = gamePaused ? "flex" : "none";

  if (gamePaused) {
    stopBreaking();
    if (document.exitPointerLock) document.exitPointerLock();
    controls.forward = controls.back = controls.left = controls.right = controls.jump = controls.sneak = false;
    if (typeof resetJoystick === "function") resetJoystick();
  } else {
    if (typeof clock !== "undefined" && clock.getDelta) clock.getDelta();
  }
}

document.getElementById("pauseBtn").addEventListener("click", (e) => {
  e.stopPropagation();
  togglePause();
});

document.getElementById("pauseOverlay").addEventListener("click", (e) => {
  e.stopPropagation();
  togglePause(false);
});

document.addEventListener("keydown", (e) => {
  if (document.activeElement && document.activeElement.tagName === "INPUT") return;
  if (e.key === "Shift") { controls.sneak = true; e.preventDefault(); }
  if (e.key === "p" || e.key === "P") {
    e.preventDefault();
    togglePause();
  }
});

document.addEventListener("keyup", (e) => {
  if (e.key === "Shift") controls.sneak = false;
});
window.addEventListener("blur", () => { controls.sneak = false; });

function isPlayerUnderwater() {
  return waterBlocksGlobal.has(blockKey(
    Math.floor(camera.position.x),
    Math.floor(camera.position.y),
    Math.floor(camera.position.z)
  ));
}

const SNOW_FLAKE_COUNT = 700;
const SNOW_BOX = 26;
const SNOW_BOX_UP = 10;
const SNOW_BOX_DOWN = 8;
const SNOW_BOX_H = SNOW_BOX_UP + SNOW_BOX_DOWN;

const snowFlakeData = {
  pos: new Float32Array(SNOW_FLAKE_COUNT * 3),
  fall: new Float32Array(SNOW_FLAKE_COUNT),
  sway: new Float32Array(SNOW_FLAKE_COUNT),
  phase: new Float32Array(SNOW_FLAKE_COUNT)
};
const snowFlakeGeometry = new THREE.BufferGeometry();
snowFlakeGeometry.setAttribute("position", new THREE.BufferAttribute(snowFlakeData.pos, 3));
snowFlakeGeometry.setDrawRange(0, 0);
const snowFlakeMaterial = new THREE.PointsMaterial({
  map: textures.snowflakes,
  size: 0.16,
  sizeAttenuation: true,
  transparent: true,
  alphaTest: 0.1,
  depthWrite: false
});
const snowFlakes = new THREE.Points(snowFlakeGeometry, snowFlakeMaterial);
snowFlakes.frustumCulled = false;
snowFlakes.visible = false;
scene.add(snowFlakes);

for (let i = 0; i < SNOW_FLAKE_COUNT; i++) {
  snowFlakeData.fall[i] = 1.2 + Math.random() * 1.6;
  snowFlakeData.sway[i] = 0.2 + Math.random() * 0.5;
  snowFlakeData.phase[i] = Math.random() * Math.PI * 2;
}

function scatterSnowFlakes() {
  const cp = camera.position;
  for (let i = 0; i < SNOW_FLAKE_COUNT; i++) {
    snowFlakeData.pos[i * 3]     = cp.x + (Math.random() - 0.5) * SNOW_BOX;
    snowFlakeData.pos[i * 3 + 1] = cp.y - SNOW_BOX_DOWN + Math.random() * SNOW_BOX_H;
    snowFlakeData.pos[i * 3 + 2] = cp.z + (Math.random() - 0.5) * SNOW_BOX;
  }
}
scatterSnowFlakes();

let snowSolidCursor = 0;
let snowTimeAcc = 0;
const _snowSkyScratch = new THREE.Color();

function randomWeatherTime(snowing) {
  return snowing ? 120 + Math.random() * 180 : 60 + Math.random() * 120;
}

function refreshWinterActive() {
  const active = winter.mode === "on" || (winter.mode === "auto" && isWinterMonth());
  if (active === winter.active) return;
  winter.active = active;
  if (active && winter.snowMode === "auto") {
    winter.snowing = true;
    winter.weatherTimer = randomWeatherTime(true);
  }
  if (!active) winter.snowing = false;
}

function setWinterMode(mode) {
  winter.mode = mode;
  refreshWinterActive();
  if (winter.snowing && winter.fall < 0.01) scatterSnowFlakes();
}

function setSnowMode(mode) {
  winter.snowMode = mode;
  if (mode === "auto") winter.weatherTimer = randomWeatherTime(winter.snowing);
}

function setSnowLevel(level) {
  winter.level = Math.min(1, Math.max(0, level));
  snowUniforms.uSnowLevel.value = winter.level;
}

function updateSnowFlakes(dtSeconds) {
  const active = Math.floor(SNOW_FLAKE_COUNT * winter.intensity * winter.fall);
  snowFlakeGeometry.setDrawRange(0, active);
  snowFlakes.visible = active > 0;
  if (active <= 0) return;

  snowTimeAcc += dtSeconds;
  const cp = camera.position;
  const half = SNOW_BOX / 2;
  const pos = snowFlakeData.pos;
  const yMin = cp.y - SNOW_BOX_DOWN;
  const yMax = cp.y + SNOW_BOX_UP;

  for (let i = 0; i < active; i++) {
    const i3 = i * 3;
    let x = pos[i3], y = pos[i3 + 1], z = pos[i3 + 2];
    y -= snowFlakeData.fall[i] * dtSeconds;
    x += Math.sin(snowTimeAcc * 0.8 + snowFlakeData.phase[i]) * snowFlakeData.sway[i] * dtSeconds;
    z += Math.cos(snowTimeAcc * 0.7 + snowFlakeData.phase[i] * 1.3) * snowFlakeData.sway[i] * dtSeconds;

    if (x < cp.x - half) x += SNOW_BOX; else if (x > cp.x + half) x -= SNOW_BOX;
    if (z < cp.z - half) z += SNOW_BOX; else if (z > cp.z + half) z -= SNOW_BOX;
    if (y < yMin) y += SNOW_BOX_H; else if (y > yMax) y -= SNOW_BOX_H;

    pos[i3] = x; pos[i3 + 1] = y; pos[i3 + 2] = z;
  }

  const checks = Math.min(active, 80);
  for (let k = 0; k < checks; k++) {
    const i = (snowSolidCursor + k) % active;
    const i3 = i * 3;
    if (isBlockSolid(Math.floor(pos[i3]), Math.floor(pos[i3 + 1]), Math.floor(pos[i3 + 2]))) {
      pos[i3 + 1] = yMax - Math.random() * 2;
    }
  }
  snowSolidCursor = (snowSolidCursor + checks) % Math.max(1, active);

  snowFlakeGeometry.attributes.position.needsUpdate = true;
}

function updateWinter(dtSeconds) {
  winterCheckTimer -= dtSeconds;
  if (winterCheckTimer <= 0) {
    winterCheckTimer = 1;
    refreshWinterActive();
  }

  if (!winter.active) {
    winter.snowing = false;
  } else if (winter.snowMode === "on") {
    winter.snowing = true;
  } else if (winter.snowMode === "off") {
    winter.snowing = false;
  } else {
    winter.weatherTimer -= dtSeconds;
    if (winter.weatherTimer <= 0) {
      winter.snowing = !winter.snowing;
      winter.weatherTimer = randomWeatherTime(winter.snowing);
    }
  }

  if (winter.active && winter.snowing) {
    if (winter.level < 1) setSnowLevel(winter.level + dtSeconds * winter.intensity / winter.growSeconds);
  } else if (!winter.active && winter.level > 0) {
    setSnowLevel(winter.level - dtSeconds / winter.meltSeconds);
  }

  const coldHere = isColdAt(Math.floor(camera.position.x), Math.floor(camera.position.z));
  const fallTarget = winter.snowing || (coldHere && winter.snowMode !== "off") ? 1 : 0;
  const fallStep = dtSeconds * 0.5;
  if (winter.fall < fallTarget) winter.fall = Math.min(fallTarget, winter.fall + fallStep);
  else if (winter.fall > fallTarget) winter.fall = Math.max(fallTarget, winter.fall - fallStep);

  const tintTarget = winter.fall * winter.intensity;
  winter.tint += (tintTarget - winter.tint) * Math.min(1, dtSeconds * 1.5);
  if (winter.tint < 0.001) winter.tint = 0;

  const dayF = THREE.MathUtils.clamp((Math.sin(time) + 0.3) / 0.8, 0.15, 1);
  snowFlakeMaterial.color.setScalar(dayF);

  updateSnowFlakes(dtSeconds);
}

function applyWinterSky() {
  if (winter.tint <= 0) return;
  const k = winter.tint * 0.65;
  const bg = scene.background;
  const lum = bg.r * 0.3 + bg.g * 0.59 + bg.b * 0.11;
  _snowSkyScratch.setRGB(lum * 0.92, lum * 0.96, lum * 1.02);
  bg.lerp(_snowSkyScratch, k);
  const fc = scene.fog.color;
  const flum = fc.r * 0.3 + fc.g * 0.59 + fc.b * 0.11;
  _snowSkyScratch.setRGB(flum * 0.92, flum * 0.96, flum * 1.02);
  fc.lerp(_snowSkyScratch, k);
}

const droppedItems=[]; const MAX_DROPPED=150; const DROP_LIFETIME=300;
const _dropGeometry=new THREE.BoxGeometry(0.28,0.28,0.28); const _dropLoader=new THREE.TextureLoader(); const _dropMaterials={};
function spawnDrop(item,count,x,y,z,vx=0,vy=1.8,vz=0){if(!item||count<=0)return;let mat=_dropMaterials[item];if(!mat){const tex=_dropLoader.load(textureMap[item]||textureMap.stone);tex.magFilter=THREE.NearestFilter;tex.minFilter=THREE.NearestFilter;mat=new THREE.MeshLambertMaterial({map:tex});_dropMaterials[item]=mat;}const mesh=new THREE.Mesh(_dropGeometry,mat);mesh.position.set(x,y,z);mesh.raycast=()=>{};scene.add(mesh);droppedItems.push({item,count,x,y,z,vx,vy,vz,age:0,mesh});if(droppedItems.length>MAX_DROPPED){scene.remove(droppedItems[0].mesh);droppedItems.shift();}}
function blockTypeForDrop(key,hint){if(hint)return hint;for(const t in blockTypeSets)if(blockTypeSets[t].has(key))return t;return placedBlocks.get(key)||null;}
function spawnBlockDrops(type,x,y,z,key){
  if(!isSurvival()||!type||type==="air"||type==="water")return;
  if(type==="logTop")type="log";
  const def=Blocks.get(type);
  const toss=(item)=>spawnDrop(item,1,x+.5,y+.5,z+.5,(Math.random()-.5)*1.5,2.1,(Math.random()-.5)*1.5);
  if(def?.randomDrop){const it=def.randomDrop[Math.floor(Math.random()*def.randomDrop.length)];if(it)toss(it);return;}
  const drop=def?.drop===undefined?Blocks.itemOf(type):def.drop;
  if(drop&&typeof drop==="object"){
    const n=drop.min+Math.floor(Math.random()*(drop.max-drop.min+1));
    for(let i=0;i<n;i++)toss(drop.item);
    return;
  }
  if(textureMap[drop])toss(drop);
  const items=chests[key]||[];
  const counts=chestCounts[key]||[];
  for(let i=0;i<items.length;i++){
    const it=items[i];
    const count=it?(counts[i]||1):0;
    if(it&&count>0)spawnDrop(it,count,x+.5,y+.6,z+.5,(Math.random()-.5)*1.5,2,(Math.random()-.5)*1.5);
  }
}
const DROP_RADIUS=.14, DROP_RISE_SPEED=6, PICKUP_DELAY=1;
function dropGround(x,cy,z){const bx=Math.floor(x),bz=Math.floor(z);return getGroundBelow(bx,cy,bz,x-bx,z-bz);}
function dropInside(x,y,z){return y<dropGround(x,Math.floor(y),z);}

function moveDrop(d,dt){
  if(dropInside(d.x,d.y,d.z)){
    let free=Math.floor(d.y);
    while(dropGround(d.x,free,d.z)>free)free++;
    d.y=Math.min(free+DROP_RADIUS,d.y+DROP_RISE_SPEED*dt);
    d.vx=d.vy=d.vz=0;
    return;
  }
  d.vy-=9.8*dt;
  const nx=d.x+d.vx*dt, nz=d.z+d.vz*dt;
  if(dropInside(nx,d.y,nz)){d.vx=d.vz=0;}else{d.x=nx;d.z=nz;}
  d.vx*=.98;
  d.vz*=.98;

  const ground=dropGround(d.x,Math.floor(d.y-DROP_RADIUS),d.z);
  let y=d.y+d.vy*dt;
  if(d.vy>0&&dropInside(d.x,y+DROP_RADIUS,d.z)){y=d.y;d.vy=0;}
  if(y-DROP_RADIUS<=ground){
    y=ground+DROP_RADIUS;
    if(d.vy<0)d.vy=0;
    d.vx*=.72;
    d.vz*=.72;
  }
  d.y=y;
}

function updateDrops(dt){
  const px=camera.position.x, py=camera.position.y-0.9, pz=camera.position.z;
  for(let i=droppedItems.length-1;i>=0;i--){
    const d=droppedItems[i];
    d.age+=dt;
    if(d.age>DROP_LIFETIME){scene.remove(d.mesh);droppedItems.splice(i,1);continue;}
    moveDrop(d,dt);

    if(d.y<minHeight){scene.remove(d.mesh);droppedItems.splice(i,1);continue;}
    if(d.age>PICKUP_DELAY&&isSurvival()&&Math.hypot(d.x-px,d.z-pz)<1.35&&Math.abs(d.y-py)<1.8){
      const left=addToInventory(d.item,d.count);
      if(left===0){scene.remove(d.mesh);droppedItems.splice(i,1);continue;}
      d.count=left;
    }
    d.mesh.position.set(d.x,d.y+.15+Math.sin(d.age*3)*.035,d.z);
    d.mesh.rotation.y+=dt*2;
  }
}

const ICE_TICK_INTERVAL = 0.25;
const ICE_FREEZE_CHANCE = 0.3;
const ICE_MELT_CHANCE = 0.3;
const ICE_ROOF_CHECK = 16;
let iceTickTimer = 0;
let iceChunkCursor = 0;

function keyToXYZ(key) {
  const c1 = key.indexOf(",");
  const c2 = key.indexOf(",", c1 + 1);
  return [Number(key.slice(0, c1)), Number(key.slice(c1 + 1, c2)), Number(key.slice(c2 + 1))];
}

function isRoofAbove(x, y, z) {
  if (y + 1 < getHeight(x, z)) return true;
  const maxY = Math.min(maxHeight, y + ICE_ROOF_CHECK);
  for (let yy = y + 1; yy <= maxY; yy++) {
    if (isBlockSolid(x, yy, z)) return true;
  }
  return false;
}

function freezeWaterAt(x, y, z) {
  const key = blockKey(x, y, z);
  waterBlocksGlobal.delete(key);
  waterLevels.delete(key);
  waterFlowQueued.delete(key);
  setPlacedBlock(key, "ice");
  solidBlocks.add(key);
  getBlockTypeSet("ice").add(key);
  scheduleWaterRecheck(x, y, z);
  markChunkDirtyAt(x, z);
}

function meltIceAt(x, y, z) {
  const key = blockKey(x, y, z);
  getBlockTypeSet("ice").delete(key);
  solidBlocks.delete(key);
  setPlacedBlock(key, "water");
  waterBlocksGlobal.add(key);
  waterLevels.set(key, 0);
  enqueueWaterFlow(key);
  markChunkDirtyAt(x, z);
}

function freezeChunkWater(cx, cz) {
  const tried = new Set();
  const tryFreeze = (x, y, z) => {
    const key = blockKey(x, y, z);
    if (tried.has(key) || !waterBlocksGlobal.has(key)) return;
    tried.add(key);
    if (waterBlocksGlobal.has(blockKey(x, y + 1, z))) return;
    const cold = isColdAt(x, z);
    if (!winter.active && !cold) return;
    if (!cold && Math.random() > ICE_FREEZE_CHANCE) return;
    if (isRoofAbove(x, y, z)) return;
    freezeWaterAt(x, y, z);
  };

  for (let x = cx * chunkSize; x < cx * chunkSize + chunkSize; x++) {
    for (let z = cz * chunkSize; z < cz * chunkSize + chunkSize; z++) {
      tryFreeze(x, waterLevel - 1, z);
    }
  }
  const placedKeys = placedBlocksByChunk.get(cx + "," + cz);
  if (placedKeys) {
    const waterKeys = [];
    for (const bkey of placedKeys) if (placedBlocks.get(bkey) === "water") waterKeys.push(bkey);
    for (const bkey of waterKeys) {
      const [x, y, z] = keyToXYZ(bkey);
      tryFreeze(x, y, z);
    }
  }
}

function meltChunkIce(cx, cz) {
  const placedKeys = placedBlocksByChunk.get(cx + "," + cz);
  if (!placedKeys) return;
  const iceKeys = [];
  for (const bkey of placedKeys) if (placedBlocks.get(bkey) === "ice") iceKeys.push(bkey);
  for (const bkey of iceKeys) {
    if (Math.random() > ICE_MELT_CHANCE) continue;
    const [x, y, z] = keyToXYZ(bkey);
    if (isColdAt(x, z)) continue;
    const touchesWater =
      waterBlocksGlobal.has(blockKey(x + 1, y, z)) || waterBlocksGlobal.has(blockKey(x - 1, y, z)) ||
      waterBlocksGlobal.has(blockKey(x, y, z + 1)) || waterBlocksGlobal.has(blockKey(x, y, z - 1)) ||
      waterBlocksGlobal.has(blockKey(x, y + 1, z)) || waterBlocksGlobal.has(blockKey(x, y - 1, z));
    if (touchesWater) meltIceAt(x, y, z);
  }
}

function updateIce(dtSeconds) {
  iceTickTimer -= dtSeconds;
  if (iceTickTimer > 0) return;
  iceTickTimer = ICE_TICK_INTERVAL;

  const keys = Object.keys(chunks);
  if (keys.length === 0) return;
  iceChunkCursor = (iceChunkCursor + 1) % keys.length;
  const comma = keys[iceChunkCursor].indexOf(",");
  const cx = Number(keys[iceChunkCursor].slice(0, comma));
  const cz = Number(keys[iceChunkCursor].slice(comma + 1));

  freezeChunkWater(cx, cz);
  if (!winter.active) meltChunkIce(cx, cz);
}

const NIGHT_BIAS_AMOUNT = 0.35;
let nightBias = -NIGHT_BIAS_AMOUNT;

function dayCycleSpeedMultiplier(dtSeconds) {
  const target = winter.active ? NIGHT_BIAS_AMOUNT : -NIGHT_BIAS_AMOUNT;
  nightBias += (target - nightBias) * Math.min(1, dtSeconds * 0.3);

  const nightSpeed = 1 / (1 + nightBias);
  const daySpeedMul = 1 / (1 - nightBias);
  const x = THREE.MathUtils.clamp((Math.sin(time) + 0.25) / 0.5, 0, 1);
  const s = x * x * (3 - 2 * x);
  return THREE.MathUtils.lerp(nightSpeed, daySpeedMul, s);
}

function animate() {
  requestAnimationFrame(animate);

  const delta = clock.getDelta();
  const dtSeconds = Math.min(delta, 0.1);
  const dt = dtSeconds * 60;

  const yawRad = THREE.MathUtils.degToRad(yaw);
  const sinYaw = Math.sin(yawRad);
  const cosYaw = Math.cos(yawRad);
  let dirX = 0;
  let dirZ = 0;
  if (Math.abs(joyX) > 0.05 || Math.abs(joyY) > 0.05) {
    dirX = -joyY * sinYaw + joyX * cosYaw;
    dirZ = -joyY * cosYaw - joyX * sinYaw;
    const dirLength = Math.hypot(dirX, dirZ);
    if (dirLength > 0) {
      dirX /= dirLength;
      dirZ /= dirLength;
    }
  }
  const isMoving = dirX !== 0 || dirZ !== 0;

  const inWater = isPlayerUnderwater();
  const moveSpeed = inWater ? 0.055 : (controls.sneak ? 0.028 : 0.08);

  let nx = camera.position.x + dirX * moveSpeed * dt;
  let nz = camera.position.z + dirZ * moveSpeed * dt;

  if (canMove3D(nx, camera.position.y, camera.position.z) ||
      (onGround && (canMove3D(nx, camera.position.y + 0.55, camera.position.z) || canMove3D(nx, camera.position.y + 1.1, camera.position.z)))) {
    camera.position.x = nx;
  }
  if (canMove3D(camera.position.x, camera.position.y, nz) ||
      (onGround && (canMove3D(camera.position.x, camera.position.y + 0.55, nz) || canMove3D(camera.position.x, camera.position.y + 1.1, nz)))) {
    camera.position.z = nz;
  }

  if (isMoving && onGround && !inWater) {
    footstepTimer += dtSeconds;
    if (footstepTimer >= footstepInterval) {
      playFootstepSound();
      footstepTimer = 0;
    }
  } else {
    footstepTimer = footstepInterval;
  }

  const groundX = Math.floor(camera.position.x);
  const groundZ = Math.floor(camera.position.z);
  const ground = getPlayerGroundBelow(
    camera.position.x,
    camera.position.y,
    camera.position.z
  ) + (controls.sneak ? 1.25 : 1.65);

  if (inWater) {
    if (controls.jump) {
      velocityY = Math.max(velocityY, 0.04);
      onGround = false;
    } else {
      velocityY -= 0.002 * dt;
    }
    velocityY *= Math.pow(0.8, dt);
    velocityY = Math.max(-0.06, Math.min(0.10, velocityY));
  } else {
    if (controls.jump && onGround) {
      velocityY = 0.167;
      onGround = false;
    }
    velocityY -= 0.012 * dt;
  }

  let nextY = camera.position.y + velocityY * dt;

  if (velocityY > 0) {
    if (!canMove3D(camera.position.x, nextY, camera.position.z)) {
      velocityY = 0;
      nextY = Math.max(Math.floor(nextY + 0.15) - 0.2, camera.position.y);
    }
  }

  camera.position.y = nextY;

  if (camera.position.y <= ground) {
    camera.position.y = ground;
    velocityY = 0;
    onGround = true;
    landPlayer(ground);
  } else {
    trackFall(camera.position.y, inWater);
  }
  updateVitals(dtSeconds, inWater);

  camera.rotation.order = "YXZ";
  camera.rotation.y = THREE.MathUtils.degToRad(yaw);
  camera.rotation.x = THREE.MathUtils.degToRad(pitch);

  updateChunks();
  updateWaterSimulation(dtSeconds);
  processDirtyWaterChunks();

  mobUpdateAccumulator += dtSeconds;
  if (mobUpdateAccumulator >= MOB_UPDATE_INTERVAL) {
    const mobDtSeconds = Math.min(mobUpdateAccumulator, 0.1);
    mobUpdateAccumulator = 0;
    const mobDt = mobDtSeconds * 60;
    updateFoxes(mobDt, mobDtSeconds);
    updateCats(mobDt, mobDtSeconds);
    updateFishes(mobDt, mobDtSeconds);
  }

  waterTimeUniform.value += dtSeconds;

  time += daySpeed * dt * dayCycleSpeedMultiplier(dtSeconds);

  const sunDistance = 45;
  light.position.x = camera.position.x + Math.cos(time) * sunDistance;
  light.position.y = Math.sin(time) * sunDistance;
  light.position.z = camera.position.z + Math.sin(time) * sunDistance;
  light.target.position.copy(camera.position);
  light.target.updateMatrixWorld();
  updateTorchLights(dtSeconds);

  const sunHeight = Math.sin(time);

  if (sunHeight > 0.05) {
    const t = Math.min(1, (sunHeight - 0.05) / 0.6);
    scene.background.lerpColors(skySunset, skyDay, t);
    light.intensity = THREE.MathUtils.lerp(0.7, 1.25, sunHeight);
    ambient.color.lerpColors(ambientDayStart, ambientDayEnd, t);
    ambient.intensity = THREE.MathUtils.lerp(0.2, 0.38, sunHeight);
    scene.fog.color.lerpColors(skySunset, skyDay, t);
  } else if (sunHeight > -0.25) {
    const t = (sunHeight + 0.25) / 0.3;
    scene.background.lerpColors(skyNight, skySunset, t);
    light.intensity = THREE.MathUtils.lerp(0.02, 0.12, t);
    ambient.color.lerpColors(ambientNightStart, ambientNightEnd, t);
    ambient.intensity = THREE.MathUtils.lerp(0.035, 0.075, t);
    scene.fog.color.lerpColors(skyNight, skySunset, t);
  } else {
    scene.background.copy(skyNight);
    light.intensity = 0.01;
    ambient.color.setHex(0x34364f);
    ambient.intensity = 0.035;
    scene.fog.color.copy(skyNight);
  }

  updateWinter(dtSeconds);
  updateIce(dtSeconds);
  updateDrops(dtSeconds);
  updateBerries(dtSeconds);
  updateSaplings(dtSeconds);
  updateLeafDecay(dtSeconds);
  applyWinterSky();
  applyCaveFog(dtSeconds);
  updateUnderwaterFog(dtSeconds);
  updateTargetBlockOutline();
  updateBreaking(dtSeconds);

  renderer.render(scene, camera);

  positionHudTimer += dtSeconds;
  if (positionHudTimer >= 0.1) {
    positionHudTimer = 0;
    const posPan = document.getElementById("posPan");
    const positionText = Math.round(camera.position.x) + ", " +
      Math.round(camera.position.y) + ", " +
      Math.round(camera.position.z);
    if (posPan.textContent !== positionText) posPan.textContent = positionText;
  }
}

document.getElementById('posPan').addEventListener('click', function() {
  navigator.clipboard.writeText(Math.round(camera.position.x) + ", " +
    Math.round(camera.position.y) + ", " +
    Math.round(camera.position.z)).catch(() => {alert("error")});
});

window.addEventListener('resize', function() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

document.getElementById("container").addEventListener("contextmenu", e => {
  e.preventDefault();
  placeBlock();
});
document.getElementById("btnC").onclick = () => placeBlock();

const btnBreak = document.getElementById("btnB");
btnBreak.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  e.stopPropagation();
  breakHeld = true;
});
for (const evt of ["pointerup", "pointercancel", "pointerleave"]) {
  btnBreak.addEventListener(evt, stopBreaking);
}
btnBreak.addEventListener("contextmenu", (e) => e.preventDefault());

document.getElementById("container").addEventListener("mousedown", e => {
  if (document.pointerLockElement === document.body && e.button === 0) {
    breakHeld = true;
  }
});
window.addEventListener("mouseup", (e) => {
  if (e.button === 0) stopBreaking();
});
window.addEventListener("blur", stopBreaking);
document.addEventListener("pointerlockchange", () => {
  if (!document.pointerLockElement) stopBreaking();
});

let isSoundEnabled = true;

function noSound() {
    soundEnabled = !soundEnabled;
    const btn = document.getElementById('soundBtn');
    if (btn) btn.innerText = soundEnabled ? '🔈' : '🔇';
}

let db;

const request = indexedDB.open("CatcraftDB", 1);

request.onupgradeneeded = (event) => {
  db = event.target.result;
  if (!db.objectStoreNames.contains("savegame")) {
    db.createObjectStore("savegame");
  }
};

request.onsuccess = (event) => {
  db = event.target.result;

  loadGameData();
};

request.onerror = (event) => {
  console.error("Ошибка открытия IndexedDB", event);
};

window.catcraftWorldLoaded = false;
let catcraftNetId = 0;
const catcraftNetPrefix = Math.random().toString(36).slice(2, 8) + "-";
const catcraftKnownChests = new Map(), catcraftKnownDrops = new Map();
let catcraftKnownEnv = "";
const catcraftEnv = () => JSON.stringify([gameMode, winter.mode, winter.snowMode]);
const catcraftClock = () => ({time, level:winter.level, intensity:winter.intensity});
const catcraftBlock = key => [key, placedBlocks.get(key), waterLevels.get(key), persistentLeaves.has(key)];
const catcraftChestJson = key => JSON.stringify([chests[key], chestCounts[key]]);
const catcraftDrop = d => ({id:d.id, item:d.item, count:d.count, x:d.x, y:d.y, z:d.z});
const catcraftMobKinds = () => [["foxes",foxes,spawnFox],["cats",cats,spawnCat],["fishes",fishes,spawnFish]];
const CATCRAFT_MOB_FIELDS = ["x","y","z","yaw","state","hp","maxHp","chunkKey","curlAmount","climbAmount","climbHeight"];

window.catcraftCollectChanges = function () {
  const out = {};
  if (catcraftDirtyBlocks.size) {
    out.blocks = Array.from(catcraftDirtyBlocks, catcraftBlock);
    catcraftDirtyBlocks.clear();
  }
  const changedChests = [];
  for (const key in chests) {
    const json = catcraftChestJson(key);
    if (catcraftKnownChests.get(key) !== json) { catcraftKnownChests.set(key, json); changedChests.push([key, chests[key], chestCounts[key]]); }
  }
  for (const key of catcraftKnownChests.keys()) if (!chests[key]) { catcraftKnownChests.delete(key); changedChests.push([key, null]); }
  if (changedChests.length) out.chests = changedChests;
  const up = [], del = [], alive = new Set();
  for (const d of droppedItems) {
    if (!d.id) d.id = catcraftNetPrefix + (++catcraftNetId);
    alive.add(d.id);
    if (catcraftKnownDrops.get(d.id) !== d.count) { catcraftKnownDrops.set(d.id, d.count); up.push(catcraftDrop(d)); }
  }
  for (const id of catcraftKnownDrops.keys()) if (!alive.has(id)) { catcraftKnownDrops.delete(id); del.push(id); }
  if (up.length || del.length) out.drops = {up, del};
  const env = catcraftEnv();
  if (env !== catcraftKnownEnv) { catcraftKnownEnv = env; out.env = JSON.parse(env); }
  return Object.keys(out).length ? out : null;
};

window.catcraftExportMobs = function () {
  const out = {};
  for (const [name, list] of catcraftMobKinds()) out[name] = list.map(m => {
    if (!m.netId) m.netId = catcraftNetPrefix + (++catcraftNetId);
    const s = {netId:m.netId};
    for (const f of CATCRAFT_MOB_FIELDS) if (m[f] !== undefined) s[f] = m[f];
    return s;
  });
  return out;
};

window.catcraftExportFull = function () {
  return {full:true, seed, worldId, clock:catcraftClock(), env:JSON.parse(catcraftEnv()), mobs:window.catcraftExportMobs(),
    blocks:Array.from(placedBlocks.keys(), catcraftBlock),
    chests:Object.keys(chests).map(k => [k, chests[k], chestCounts[k]]),
    drops:{up:droppedItems.map(catcraftDrop), del:[]}};
};

function catcraftApplyBlocks(blocks, full) {
  const dirtyChunks = new Map();
  const touch = key => { const [x,,z] = keyToXYZ(key); dirtyChunks.set(Math.floor(x/chunkSize)+","+Math.floor(z/chunkSize), [x,z]); };
  const forget = key => {
    solidBlocks.delete(key); waterBlocksGlobal.delete(key); waterLevels.delete(key);
    treeBlocks.delete(key); persistentLeaves.delete(key); leafDecayQueue.delete(key);
    for (const t in blockTypeSets) blockTypeSets[t].delete(key);
  };
  if (full) {
    catcraftDirtyBlocks.clear();
    const incoming = new Set(blocks.map(b => b[0]));
    for (const key of Array.from(placedBlocks.keys())) if (!incoming.has(key)) {
      touch(key); forget(key); placedBlocks.delete(key);
      const [x,,z] = keyToXYZ(key);
      placedBlocksByChunk.get(Math.floor(x/chunkSize)+","+Math.floor(z/chunkSize))?.delete(key);
      blockSolidityCache.delete(key); lightOpaqueCache.delete(key);
    }
  }
  for (const [key, type, level, persistent] of blocks) {
    const same = placedBlocks.get(key) === type && (waterLevels.get(key) ?? null) === (level ?? null);
    if (same) continue;
    forget(key);
    setPlacedBlock(key, type);
    catcraftDirtyBlocks.delete(key);
    if (type === "water") { waterBlocksGlobal.add(key); waterLevels.set(key, level ?? WATER_MAX_SPREAD); }
    else if (type !== "air") { if (isSolid(type)) solidBlocks.add(key); getBlockTypeSet(type).add(key); }
    else { bushRipeAt.delete(key); saplingGrowAt.delete(key); }
    if (persistent) persistentLeaves.add(key);
    touch(key);
  }
  if (!dirtyChunks.size) return;
  mobGroundCache.clear(); lightCache.clear();
  for (const [ck, [x,z]] of dirtyChunks) {
    invalidateLightAround(x, z);
    if (chunks[ck]) rebuildChunkAtBlock(x, z);
  }
}

window.catcraftApplyChanges = function (data) {
  if (data.clock) { time = data.clock.time; winter.intensity = data.clock.intensity; if (data.clock.level !== winter.level) setSnowLevel(data.clock.level); }
  if (data.env) {
    const [mode, winterMode, snowMode] = data.env;
    if (GAME_MODES.includes(mode) && mode !== gameMode) setGameMode(mode);
    winter.mode = winterMode; winter.snowMode = snowMode; refreshWinterActive();
    catcraftKnownEnv = catcraftEnv();
  }
  if (data.blocks) catcraftApplyBlocks(data.blocks, data.full);
  if (data.chests) {
    if (data.full) for (const k in chests) if (!data.chests.some(c => c[0] === k)) { delete chests[k]; delete chestCounts[k]; catcraftKnownChests.delete(k); }
    for (const [key, items, counts] of data.chests) {
      if (!items) {
        delete chests[key]; delete chestCounts[key]; catcraftKnownChests.delete(key);
        if (activeChestKey === key) { activeChestKey = null; chestBox.items = []; chestBox.counts = []; closeAllModals(); }
        continue;
      }
      (chests[key] || (chests[key] = [])).splice(0, Infinity, ...items);
      (chestCounts[key] || (chestCounts[key] = [])).splice(0, Infinity, ...(counts || []));
      catcraftKnownChests.set(key, catcraftChestJson(key));
      if (activeChestKey === key) renderChestInventory(key);
    }
  }
  if (data.drops) {
    const gone = new Set(data.drops.del);
    for (let i = droppedItems.length - 1; i >= 0; i--) {
      const d = droppedItems[i];
      if (data.full || gone.has(d.id)) { scene.remove(d.mesh); droppedItems.splice(i, 1); catcraftKnownDrops.delete(d.id); }
    }
    for (const n of data.drops.up) {
      let d = droppedItems.find(o => o.id === n.id);
      if (!d) { spawnDrop(n.item, n.count, n.x, n.y, n.z, 0, 0, 0); d = droppedItems[droppedItems.length-1]; d.id = n.id; }
      d.count = n.count; catcraftKnownDrops.set(n.id, n.count);
    }
  }
  if (data.mobs) for (const [name, list, spawn] of catcraftMobKinds()) {
    const incoming = new Map(data.mobs[name].map(m => [m.netId, m]));
    for (let i = list.length - 1; i >= 0; i--) if (!incoming.has(list[i].netId)) { scene.remove(list[i].mesh); list.splice(i, 1); }
    const have = new Map(list.map(m => [m.netId, m]));
    for (const [id, s] of incoming) {
      const m = have.get(id) || spawn(s.x, s.y, s.z);
      const hpChanged = m.hp !== s.hp;
      Object.assign(m, s);
      if (hpChanged && m.healthBar) { redrawHealthBar(m.healthBar, m.hp / m.maxHp); m.healthBar.visible = true; m.healthBarTimer = MOB_HEALTHBAR_VISIBLE_TIME; }
    }
  }
};
window.catcraftClock = catcraftClock;

function catcraftSmoothMobs(list, dtSeconds) {
  const k = Math.min(1, dtSeconds * 12);
  for (const m of list) {
    m.mesh.position.x += (m.x - m.mesh.position.x) * k;
    m.mesh.position.y += (m.y - m.mesh.position.y) * k;
    m.mesh.position.z += (m.z - m.mesh.position.z) * k;
    m.mesh.rotation.y = m.yaw || 0;
  }
}

window.catcraftHitMob = function (id) {
  for (const [, list] of catcraftMobKinds()) {
    const i = list.findIndex(m => m.netId === id);
    if (i < 0) continue;
    damageMob(list[i], camera.position.x, camera.position.z);
    if (list[i].hp <= 0) { scene.remove(list[i].mesh); list.splice(i, 1); }
  }
};

function catcraftFinishWorldLoad() {
  window.catcraftWorldLoaded = true;
  catcraftDirtyBlocks.clear();
  window.dispatchEvent(new Event("catcraft-world-loaded"));
}

function saveGameData(cb) {
  if (!db || _worldParams.has("join")) { if (typeof cb === "function") cb(); return; }

  const placedBlocksArr = Array.from(placedBlocks.entries());
  const waterLevelsArr = Array.from(waterLevels.entries());

  const foxesArr = new Array(foxes.length);
  for (let i = 0, len = foxes.length; i < len; i++) {
    const f = foxes[i];
    foxesArr[i] = {
      x: f.x, y: f.y, z: f.z,
      yaw: f.yaw, state: f.state, stateTimer: f.stateTimer,
      sleepiness: f.sleepiness, curlAmount: f.curlAmount, chunkKey: f.chunkKey
    };
  }

  const catsArr = new Array(cats.length);
  for (let i = 0, len = cats.length; i < len; i++) {
    const c = cats[i];
    catsArr[i] = {
      x: c.x, y: c.y, z: c.z,
      baseX: c.baseX, baseZ: c.baseZ, yaw: c.yaw,
      state: c.state, stateTimer: c.stateTimer, sleepiness: c.sleepiness,
      curlAmount: c.curlAmount, climbAmount: c.climbAmount,
      climbHeight: c.climbHeight, chunkKey: c.chunkKey
    };
  }

  const fishesArr = new Array(fishes.length);
  for (let i = 0, len = fishes.length; i < len; i++) {
    const f = fishes[i];
    fishesArr[i] = {
      x: f.x, y: f.y, z: f.z,
      yaw: f.yaw, state: f.state, stateTimer: f.stateTimer, chunkKey: f.chunkKey
    };
  }

  const chestsArr = Object.entries(chests).map(([k, items]) => [k, items, (chestCounts[k] || []).slice()]);

  const gameData = {
    player: {
      x: camera.position.x,
      y: camera.position.y,
      z: camera.position.z,
      yaw: yaw,
      pitch: pitch
    },
    placedBlocks: placedBlocksArr,
    bushTimers: Array.from(bushRipeAt, ([k, t]) => [k, Math.max(0, t - berryClock)]),
    saplingTimers: Array.from(saplingGrowAt, ([k, t]) => [k, Math.max(0, t - saplingClock)]),
    waterLevels: waterLevelsArr,
    leafDecay: Array.from(leafDecayQueue),
    persistentLeaves: Array.from(persistentLeaves),
    time: time,
    bedSpawn: bedSpawn,
    gameMode: gameMode,
    vitals: { hp: vitals.hp, hunger: vitals.hunger, hungerEnabled: vitals.hungerEnabled },
    winter: { mode: winter.mode, snowMode: winter.snowMode, level: winter.level, intensity: winter.intensity },
    foxes: foxesArr,
    cats: catsArr,
    fishes: fishesArr,
    chests: chestsArr,
    hotbarItems: hotbarItems.slice(),
    hotbarCounts: hotbarCounts.slice(),
    storageItems: storageItems.slice(),
    storageCounts: storageCounts.slice(),
    drops: droppedItems.map(d => ({item:d.item,count:d.count,x:d.x,y:d.y,z:d.z})),
    selectedSlot: selectedSlot,
    brains: {
      fox: foxBrain.serialize(),
      cat: catBrain.serialize(),
      fish: fishBrain.serialize()
    }
  };

  const transaction = db.transaction(["savegame"], "readwrite");
  const store = transaction.objectStore("savegame");
  store.put(gameData, saveKey);
  if (typeof cb === "function") {
    transaction.oncomplete = () => cb();
    transaction.onerror = () => cb();
    transaction.onabort = () => cb();
  }

  console.log("Saved!");
}

function loadGameData() {
  const transaction = db.transaction(["savegame"], "readonly");
  const store = transaction.objectStore("savegame");
  const request = store.get(saveKey);

  request.onsuccess = (event) => {
    const data = event.target.result;
    if (!data) {
      camera.position.y = 100;
      resetFall();
      hotbarItems[0] = "pickaxe";
      hotbarCounts[0] = 1;
      selectedItem = hotbarItems[selectedSlot] || "";
      renderHotbar();
      catcraftFinishWorldLoad();
      return;
    }

    if (data.player) {
      camera.position.set(data.player.x, data.player.y, data.player.z);
      yaw = data.player.yaw;
      pitch = data.player.pitch;
      resetFall();
    }

    if (typeof data.time === "number") {
      time = data.time;
    }
    bedSpawn = Array.isArray(data.bedSpawn) ? data.bedSpawn : null;

    if (GAME_MODES.includes(data.gameMode)) setGameMode(data.gameMode);

    if (data.vitals) {
      const v = data.vitals;
      if (Number.isFinite(v.hp)) vitals.hp = Math.max(1, Math.min(HP_MAX, v.hp));
      if (Number.isFinite(v.hunger)) vitals.hunger = Math.max(0, Math.min(HUNGER_MAX, v.hunger));
      vitals.hungerEnabled = v.hungerEnabled !== false;
    }

    if (data.winter) {
      const w = data.winter;
      winter.intensity = typeof w.intensity === "number" ? w.intensity : 1;
      if (["auto", "on", "off"].includes(w.snowMode)) winter.snowMode = w.snowMode;
      winter.mode = ["auto", "on", "off"].includes(w.mode) ? w.mode : (w.enabled ? "on" : "auto");
      setSnowLevel(typeof w.level === "number" ? w.level : 0);
      refreshWinterActive();
    }

    if (Array.isArray(data.hotbarItems)) {
      for (let i = 0; i < hotbarItems.length; i++) hotbarItems[i] = data.hotbarItems[i] || "";
    }
    if (Array.isArray(data.storageItems)) {
      for (let i = 0; i < storageItems.length; i++) storageItems[i] = data.storageItems[i] || "";
    }
    const restoreCounts=(items,counts,saved)=>{for(let i=0;i<items.length;i++)counts[i]=items[i]?Math.max(1,Math.min(maxStackFor(items[i]),Array.isArray(saved)&&saved[i]>0?saved[i]:maxStackFor(items[i]))):0;};
    restoreCounts(hotbarItems,hotbarCounts,data.hotbarCounts); restoreCounts(storageItems,storageCounts,data.storageCounts);
    if(Array.isArray(data.drops))for(const d of data.drops)if(d&&textureMap[d.item]&&Number.isFinite(d.x)&&Number.isFinite(d.y)&&Number.isFinite(d.z))spawnDrop(d.item,d.count||1,d.x,d.y,d.z);
    if (Number.isInteger(data.selectedSlot) && data.selectedSlot >= 0 && data.selectedSlot < hotbarItems.length) {
      selectedSlot = data.selectedSlot;
    }
    selectedItem = hotbarItems[selectedSlot] || "";
    renderHotbar();
    renderStorage();

    if (data.brains) {
      foxBrain.loadFrom(data.brains.fox);
      catBrain.loadFrom(data.brains.cat);
      fishBrain.loadFrom(data.brains.fish);
    }

    if (data.placedBlocks) {
      placedBlocks.clear();
      placedBlocksByChunk.clear();
      mobGroundCache.clear();
      blockSolidityCache.clear(); lightOpaqueCache.clear(); lightCache.clear();
      solidBlocks.clear();
      waterBlocksGlobal.clear();
      waterLevels.clear();
      waterFlowQueue.length = 0;
      waterFlowQueueHead = 0;
      waterFlowQueued.clear();
      waterRecheckQueue.clear();
      dirtyWaterChunks.clear();
      for (const t in blockTypeSets) blockTypeSets[t].clear();
      bushRipeAt.clear();
      saplingGrowAt.clear();
      leafDecayQueue.clear();
      persistentLeaves.clear();
      for (const key of data.leafDecay || []) leafDecayQueue.add(key);
      for (const key of data.persistentLeaves || []) persistentLeaves.add(key);

      for (let i = 0, len = data.placedBlocks.length; i < len; i++) {
        const entry = data.placedBlocks[i];
        const key = entry[0];
        const type = entry[1];
        setPlacedBlock(key, type);
        if (type !== "air" && isSolid(type)) solidBlocks.add(key);
        if (type === "water") waterBlocksGlobal.add(key);
        else if (type !== "air") getBlockTypeSet(type).add(key);
        if (type === BUSH_EMPTY) bushRipeAt.set(key, berryClock + BERRY_GROW_SECONDS);
      }
      const savedSaplings = new Map(Array.isArray(data.saplingTimers) ? data.saplingTimers : []);
      for (const [key, type] of placedBlocks) {
        if (type !== "sapling") continue;
        const left = savedSaplings.get(key);
        saplingGrowAt.set(key, saplingClock + (Number.isFinite(left) ? left : SAPLING_GROW_SECONDS));
      }
      if (Array.isArray(data.bushTimers)) {
        for (const entry of data.bushTimers) {
          if (Array.isArray(entry) && bushRipeAt.has(entry[0]) && Number.isFinite(entry[1])) {
            bushRipeAt.set(entry[0], berryClock + Math.max(0, entry[1]));
          }
        }
      }

      if (data.waterLevels) {
        for (let i = 0, len = data.waterLevels.length; i < len; i++) {
          const entry = data.waterLevels[i];
          const key = entry[0];
          const level = entry[1];
          if (waterBlocksGlobal.has(key)) { waterLevels.set(key, level); enqueueWaterFlow(key); }
        }
      }
      for (const key of waterBlocksGlobal) {
        if (!waterLevels.has(key)) waterLevels.set(key, WATER_MAX_SPREAD);
        enqueueWaterFlow(key);
      }

      if (data.chests) {
        for (let i = 0, len = data.chests.length; i < len; i++) {
          const entry = data.chests[i];
          chests[entry[0]] = entry[1];
          chestCounts[entry[0]] = Array.isArray(entry[2]) ? entry[2] : entry[1].map(v => v ? 1 : 0);
        }
      }

      for (let i = 0, len = foxes.length; i < len; i++) scene.remove(foxes[i].mesh);
      foxes.length = 0;
      for (let i = 0, len = cats.length; i < len; i++) scene.remove(cats[i].mesh);
      cats.length = 0;
      for (let i = 0, len = fishes.length; i < len; i++) scene.remove(fishes[i].mesh);
      fishes.length = 0;

      if (data.foxes) for (const f of data.foxes) foxSpawnedChunks.add(f.chunkKey);
      if (data.cats) for (const c of data.cats) catSpawnedChunks.add(c.chunkKey);
      if (data.fishes) for (const fi of data.fishes) fishSpawnedChunks.add(fi.chunkKey);

      for (const key in chunks) removeChunkMesh(key);
      chunks = {};
      lastChunkX = NaN;
      lastChunkZ = NaN;
      chunkGenerationQueue.length = 0;
      chunkGenerationCursor = 0;
      mobGroundCache.clear();
      blockSolidityCache.clear(); lightOpaqueCache.clear(); lightCache.clear();
      updateChunks();

      if (data.foxes) {
        for (const f of data.foxes) {
          const fox = spawnFox(f.x, f.y, f.z);
          Object.assign(fox, {
            yaw: f.yaw, state: f.state, stateTimer: f.stateTimer,
            sleepiness: f.sleepiness, curlAmount: f.curlAmount, chunkKey: f.chunkKey
          });
        }
      }
      if (data.cats) {
        for (const c of data.cats) {
          const cat = spawnCat(c.x, c.y, c.z);
          Object.assign(cat, {
            baseX: c.baseX, baseZ: c.baseZ, yaw: c.yaw, state: c.state,
            stateTimer: c.stateTimer, sleepiness: c.sleepiness, curlAmount: c.curlAmount,
            climbAmount: c.climbAmount, climbHeight: c.climbHeight, chunkKey: c.chunkKey
          });
        }
      }
      if (data.fishes) {
        for (const fi of data.fishes) {
          const fish = spawnFish(fi.x, fi.y, fi.z);
          Object.assign(fish, {
            yaw: fi.yaw, state: fi.state, stateTimer: fi.stateTimer, chunkKey: fi.chunkKey
          });
        }
      }
    }

    console.log("Loaded!");
    catcraftFinishWorldLoad();
  };
}

setInterval(() => {
  saveGameData();
}, 20000);

window.addEventListener("message", (e) => {
  if (!e.data || e.data.type !== "catcraft-save") return;
  saveGameData(() => {
    try { parent.postMessage({ type: "catcraft-saved" }, "*"); } catch (err) {}
  });
});

updateChunks();
animate();