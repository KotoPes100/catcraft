(function () {
  const chatContainer      = document.getElementById("chatContainer");
  const chatMessagesEl     = document.getElementById("chatMessages");
  const chatInputContainer = document.getElementById("chatInputContainer");
  const chatInputEl        = document.getElementById("chatInput");
  const chatToggleBtn      = document.getElementById("chatToggleBtn");

  let chatOpen = false;
  const commandHistory = [];
  let historyIndex = -1;

  window.chatPrint = addChatMessage;

  function addChatMessage(text, cls) {
    const div = document.createElement("div");
    div.className = "chatMsg" + (cls ? " " + cls : "");
    div.textContent = text;
    chatMessagesEl.appendChild(div);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;

    setTimeout(() => {
      if (div.parentNode) div.parentNode.removeChild(div);
    }, 15000);
  }

  function openChat(prefill) {
    chatOpen = true;
    chatInputContainer.classList.add("visible");
    chatInputEl.value = prefill || "";
    chatInputEl.focus();
    if (document.exitPointerLock) document.exitPointerLock();
    historyIndex = commandHistory.length;
  }

  function closeChat() {
    chatOpen = false;
    chatInputContainer.classList.remove("visible");
    chatInputEl.value = "";
    chatInputEl.blur();
  }

function captureScreenshotDataURL() {
  const outline = (typeof targetBlockOutline !== "undefined") ? targetBlockOutline : null;
  const prevOutlineVisible = outline ? outline.visible : false;
  if (outline) outline.visible = false;

  const prevPixelRatio = renderer.getPixelRatio();
  const maxDim = Math.max(window.innerWidth, window.innerHeight);
  const shotRatio = Math.min(2, Math.max(1, 2048 / maxDim));

  let dataURL = "";
  let shotW = 0, shotH = 0;

  try {
    renderer.setPixelRatio(shotRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.render(scene, camera);
    shotW = renderer.domElement.width;
    shotH = renderer.domElement.height;
    dataURL = renderer.domElement.toDataURL("image/png");
  } finally {
    renderer.setPixelRatio(prevPixelRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
    if (outline) outline.visible = prevOutlineVisible;
    renderer.render(scene, camera);
  }

  return { dataURL, width: shotW, height: shotH };
}

function dataURLToBlob(dataURL) {
  try {
    const byteString = atob(dataURL.split(",")[1]);
    const bytes = new Uint8Array(byteString.length);
    for (let i = 0; i < byteString.length; i++) bytes[i] = byteString.charCodeAt(i);
    return new Blob([bytes], { type: "image/png" });
  } catch (_) {
    return null;
  }
}

function takeScreenshot() {
  if (typeof renderer === "undefined" || typeof scene === "undefined" || typeof camera === "undefined") {
    addChatMessage("Screenshot unavailable: renderer not found", "error");
    return;
  }

  let shot;
  try {
    shot = captureScreenshotDataURL();
  } catch (err) {
    addChatMessage("Screenshot failed: " + (err && err.message ? err.message : err), "error");
    return;
  }

  const { dataURL, width, height } = shot;
  if (!dataURL || dataURL === "data:," || dataURL.length < 100) {
    addChatMessage("Screenshot failed: empty canvas", "error");
    return;
  }

  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  const filename = `catcraft-${stamp}.png`;
  const blob = dataURLToBlob(dataURL);

  if (blob && navigator.clipboard && navigator.clipboard.write && typeof ClipboardItem !== "undefined") {
    try {
      navigator.clipboard.write([new ClipboardItem({ "image/png": blob })])
        .then(() => addChatMessage("Screenshot copied to clipboard", "success"))
        .catch(() => {});
    } catch (_) {}
  }

  try {
    const a = document.createElement("a");
    a.download = filename;
    a.rel = "noopener";
    let url = dataURL;
    if (blob) {
      url = URL.createObjectURL(blob);
      setTimeout(() => URL.revokeObjectURL(url), 15000);
    }
    a.href = url;
    document.body.appendChild(a);
    a.click();
    a.remove();
  } catch (_) {}

  showScreenshotPreview(dataURL, filename);

  addChatMessage(`Screenshot ${width}×${height} → ${filename}`, "success");
}

function showScreenshotPreview(dataURL, filename) {
  const old = document.getElementById("screenshotPreviewOverlay");
  if (old) old.remove();

  const isTouch = ("ontouchstart" in window) || (navigator.maxTouchPoints > 0);

  const overlay = document.createElement("div");
  overlay.id = "screenshotPreviewOverlay";
  overlay.style.cssText =
    "position:fixed;inset:0;z-index:99999;background:rgba(0,0,0,0.85);" +
    "display:flex;flex-direction:column;align-items:center;justify-content:center;" +
    "gap:10px;padding:16px;box-sizing:border-box;";

  const img = document.createElement("img");
  img.src = dataURL;
  img.alt = filename;
  img.style.cssText =
    "max-width:100%;max-height:72vh;image-rendering:pixelated;" +
    "border:2px solid deepskyblue;background:#000;" +
    "box-shadow:0 0 24px rgba(0,180,255,0.35);";

  const hint = document.createElement("div");
  hint.textContent = isTouch
    ? "Long-press the image to save it"
    : "Right-click the image → “Save image as…” or press Download";
  hint.style.cssText = "color:#cfe8ff;font-family:monospace;font-size:12px;text-align:center;";

  const mkBtn = (label, onClick) => {
    const b = document.createElement("div");
    b.textContent = label;
    b.style.cssText =
      "padding:10px 16px;font-family:monospace;font-size:15px;color:#fff;" +
      "background:rgba(0,180,255,0.4);border:1px solid deepskyblue;cursor:pointer;" +
      "user-select:none;-webkit-user-select:none;";
    b.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
    return b;
  };

  const row = document.createElement("div");
  row.style.cssText = "display:flex;gap:10px;";
  row.appendChild(mkBtn("💾 Download", () => {
    const a = document.createElement("a");
    a.href = dataURL;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }));
  row.appendChild(mkBtn("✕ Close", () => overlay.remove()));

  overlay.appendChild(img);
  overlay.appendChild(hint);
  overlay.appendChild(row);

  overlay.addEventListener("click", (e) => {
    e.stopPropagation();
    if (e.target === overlay) overlay.remove();
  });

  document.body.appendChild(overlay);
}

  function executeCommand(rawCmd) {
    const parts = rawCmd.trim().split(/\s+/);
    const name  = parts[0].toLowerCase();

    if (name === "/help") {
      addChatMessage("Available commands:", "success");
      addChatMessage("  /help                    — this help", "success");
      addChatMessage("  /pos                     — show coordinates", "success");
      addChatMessage("  /tp <x> <y> <z>          — teleport", "success");
      addChatMessage("  /time set <day|sunset|night>", "success");
      addChatMessage("  /time get                — current time", "success");
      addChatMessage("  /give <item> [slot 0-8]  — give item", "success");
      addChatMessage("  /clear                   — clear hotbar", "success");
      addChatMessage("  /spawn <fox|cat|fish> [count]", "success");
      addChatMessage("  /kill [fox|cat|fish]     — remove nearby mobs", "success");
      addChatMessage("  /gamemode <survival|creative> — game mode (alias /gm)", "success");
      addChatMessage("  /hunger [on|off]         — hunger system", "success");
      addChatMessage("  /winter [auto|on|off]    — season (auto: Dec, Jan, Feb only)", "success");
      addChatMessage("  /winter speed <sec>      — seconds to full snow cover", "success");
      addChatMessage("  /snowfall [auto|on|off]  — snowfall (winter only)", "success");
      addChatMessage("  /snowfall <0-100>        — snowfall density", "success");
      addChatMessage("  /snow <0-100|clear|max>  — snow layer (winter only)", "success");
      addChatMessage("  /seed                    — show seed", "success");
      addChatMessage("  /screenshot              — save a PNG of the view", "success");
      return;
    }

    if (name === "/pos") {
      const p = camera.position;
      addChatMessage(`X: ${p.x.toFixed(2)}  Y: ${p.y.toFixed(2)}  Z: ${p.z.toFixed(2)}`, "success");
      return;
    }

    if (name === "/tp") {
      if (parts.length < 4) return addChatMessage("Usage: /tp <x> <y> <z>", "error");
      const x = parseFloat(parts[1]), y = parseFloat(parts[2]), z = parseFloat(parts[3]);
      if (isNaN(x) || isNaN(y) || isNaN(z)) return addChatMessage("Invalid coordinates", "error");
      camera.position.set(x, y, z);
      if (typeof resetFall === "function") resetFall();
      addChatMessage(`Teleported to ${x}, ${y}, ${z}`, "success");
      return;
    }

    if (name === "/seed") {
      addChatMessage(`World seed: ${seed}`, "success");
      return;
    }

if (name === "/time") {
  if (parts[1] === "get") {
    const phase = Math.sin(time) * 0.5 + 0.5;
    const label = phase > 0.7 ? "day" : phase < 0.3 ? "night" : "twilight";
    addChatMessage(`Time: ${label} (${(phase * 100).toFixed(0)}%)`, "success");
    return;
  }

  if (parts[1] === "set" && parts[2]) {
    const presets = {
      day:      Math.PI / 2,
      noon:     Math.PI / 2,
      sunset:   Math.PI,
      sunrise:  0,
      night:    -Math.PI / 2,
      midnight: -Math.PI / 2
    };
    const key = parts[2].toLowerCase();
    const val = presets[key];

    if (val !== undefined) {
      time = val;
      addChatMessage(`Time set to: ${parts[2]}`, "success");
    } else if (!isNaN(parseFloat(parts[2]))) {
      time = parseFloat(parts[2]);
      addChatMessage(`Time set to: ${time}`, "success");
    } else {
      addChatMessage("Unknown time. Use: day, sunset, night, or a number", "error");
    }
    return;
  }

  if (parts[1] !== undefined && !isNaN(parseFloat(parts[1]))) {
    time = parseFloat(parts[1]);
    addChatMessage(`Time set to: ${time}`, "success");
    return;
  }

  addChatMessage("Usage: /time get | /time set <day|sunset|night|number>", "error");
  return;
}

    if (name === "/give") {
      if (!parts[1]) return addChatMessage("Usage: /give <item> [slot 0-8]", "error");
      const item = parts[1].toLowerCase();
      if (!textureMap[item]) return addChatMessage(`Unknown item: ${item}`, "error");
      const slot = parts[2] !== undefined ? parseInt(parts[2], 10) : selectedSlot;
      if (isNaN(slot) || slot < 0 || slot > 8) return addChatMessage("Slot must be 0-8", "error");
      hotbarItems[slot] = item;
      selectedItem = hotbarItems[selectedSlot];
      renderHotbar();
      addChatMessage(`Gave item ${item} to slot ${slot}`, "success");
      return;
    }

    if (name === "/clear") {
      for (let i = 0; i < hotbarItems.length; i++) hotbarItems[i] = "";
      selectedItem = "";
      renderHotbar();
      addChatMessage("Hotbar cleared", "success");
      return;
    }

    if (name === "/spawn") {
      if (!parts[1]) return addChatMessage("Usage: /spawn <fox|cat|fish> [count]", "error");
      const type  = parts[1].toLowerCase();
      const count = Math.min(Math.max(parseInt(parts[2], 10) || 1, 1), 20);
      const px = camera.position.x, pz = camera.position.z;

      if (type === "fox" || type === "cat") {
        for (let i = 0; i < count; i++) {
          const ang  = Math.random() * Math.PI * 2;
          const dist = 3 + Math.random() * 4;
          const sx = px + Math.sin(ang) * dist;
          const sz = pz + Math.cos(ang) * dist;
          const sy = getHeight(Math.floor(sx), Math.floor(sz)) + 1;
          if (type === "fox") spawnFox(sx, sy, sz);
          else               spawnCat(sx, sy, sz);
        }
        addChatMessage(`Spawned: ${count} × ${type}`, "success");
      } else if (type === "fish") {
        if (typeof spawnFish !== "function") {
          return addChatMessage("Fish spawning is unavailable", "error");
        }
        let spawnX = px, spawnY = camera.position.y, spawnZ = pz;
        let foundWater = false, bestDist = 900;
        if (typeof waterBlocksGlobal !== "undefined") {
          for (const key of waterBlocksGlobal) {
            const c = key.split(",");
            const wx = parseInt(c[0], 10), wy = parseInt(c[1], 10), wz = parseInt(c[2], 10);
            const d2 = (wx - px) ** 2 + (wz - pz) ** 2;
            if (d2 < bestDist) {
              bestDist = d2;
              spawnX = wx + 0.5; spawnY = wy + 0.5; spawnZ = wz + 0.5;
              foundWater = true;
            }
          }
        }
        for (let i = 0; i < count; i++) {
          spawnFish(
            spawnX + (Math.random() - 0.5) * 2,
            spawnY + (Math.random() - 0.5),
            spawnZ + (Math.random() - 0.5) * 2
          );
        }
        addChatMessage(`Spawned: ${count} × fish${foundWater ? " (in nearest water)" : ""}`, "success");
      } else {
        addChatMessage(`Unknown mob: ${type}. Use: fox, cat, fish`, "error");
      }
      return;
    }

    if (name === "/kill") {
      const killType = parts[1]?.toLowerCase();
      if (killType && !["fox", "cat", "fish"].includes(killType)) {
        return addChatMessage(`Unknown mob: ${killType}`, "error");
      }
      const px = camera.position.x, pz = camera.position.z;
      const R = 30, R2 = R * R;
      let killed = 0;

      const killFrom = (list) => {
        if (!Array.isArray(list)) return;
        for (let i = list.length - 1; i >= 0; i--) {
          const m = list[i];
          if ((m.x - px) ** 2 + (m.z - pz) ** 2 < R2) {
            scene.remove(m.mesh);
            list.splice(i, 1);
            killed++;
          }
        }
      };

      if (!killType || killType === "fox")  killFrom(foxes);
      if (!killType || killType === "cat")  killFrom(cats);
      if (!killType || killType === "fish" && typeof fishes !== "undefined") killFrom(fishes);

      addChatMessage(`Killed ${killed} mob(s) within ${R} blocks`, "success");
      return;
    }

    if (name === "/gamemode" || name === "/gm") {
      if (typeof setGameMode !== "function") return addChatMessage("Game modes are unavailable", "error");
      const arg = (parts[1] || "").toLowerCase();
      if (arg === "") {
        addChatMessage(`Game mode: ${gameMode}`, "success");
        return;
      }
      const modes = { survival: "survival", s: "survival", "0": "survival", creative: "creative", c: "creative", "1": "creative" };
      const mode = modes[arg];
      if (!mode) return addChatMessage("Usage: /gamemode <survival|creative>", "error");
      setGameMode(mode);
      addChatMessage(mode === "creative" ? "Game mode: creative (blocks break in 0.1s)" : "Game mode: survival", "success");
      return;
    }

    if (name === "/hunger") {
      if (typeof setHungerEnabled !== "function") return addChatMessage("Hunger system is unavailable", "error");
      const arg = (parts[1] || "").toLowerCase();
      if (arg === "") {
        addChatMessage(`Hunger: ${vitals.hungerEnabled ? "on" : "off"}`, "success");
        return;
      }
      if (["on", "true", "1"].includes(arg)) {
        setHungerEnabled(true);
        addChatMessage("Hunger is on", "success");
      } else if (["off", "false", "0"].includes(arg)) {
        setHungerEnabled(false);
        addChatMessage("Hunger is off: no hunger loss, HP regenerates", "success");
      } else {
        addChatMessage("Usage: /hunger [on|off]", "error");
      }
      return;
    }

    if (name === "/winter") {
      if (typeof setWinterMode !== "function") return addChatMessage("Winter mode is unavailable", "error");
      const arg = (parts[1] || "").toLowerCase();

      if (arg === "speed") {
        const sec = parseFloat(parts[2]);
        if (isNaN(sec) || sec < 1 || sec > 3600) return addChatMessage("Usage: /winter speed <1-3600 seconds>", "error");
        winter.growSeconds = sec;
        addChatMessage(`Snow will cover the ground in ${sec}s`, "success");
        return;
      }

      if (arg === "" || arg === "status") {
        addChatMessage(
          `Winter: ${winter.mode}${winter.mode === "auto" ? " (Dec–Feb only)" : ""} — it is ${winter.active ? "winter now" : "not winter now"}`, "success");
        addChatMessage(
          `Snowfall: ${winter.snowMode}${winter.snowing ? " (snowing)" : " (not snowing)"}, density ${Math.round(winter.intensity * 100)}%, ` +
          `snow layer ${Math.round(winter.level * 100)}%`, "success");
        return;
      }

      if (!["auto", "on", "off"].includes(arg)) return addChatMessage("Usage: /winter [auto|on|off|speed <sec>]", "error");
      setWinterMode(arg);
      if (arg === "auto") {
        addChatMessage(winter.active ? "Winter: auto — it is winter now" : "Winter: auto — not winter now, no snow", "success");
      } else if (arg === "on") {
        addChatMessage("Winter is on: snow can fall and lie", "success");
      } else {
        addChatMessage("Winter is off: the snow will melt", "success");
      }
      return;
    }

    if (name === "/snow") {
      if (typeof setSnowLevel !== "function") return addChatMessage("Winter mode is unavailable", "error");
      const arg = (parts[1] || "").toLowerCase();
      if (arg === "") {
        addChatMessage(`Snow layer: ${Math.round(winter.level * 100)}%`, "success");
        return;
      }
      let pct;
      if (arg === "clear" || arg === "none") pct = 0;
      else if (arg === "max" || arg === "full") pct = 100;
      else pct = parseFloat(arg);
      if (isNaN(pct) || pct < 0 || pct > 100) return addChatMessage("Usage: /snow <0-100|clear|max>", "error");
      if (pct > 0 && !winter.active) return addChatMessage("Snow can lie only in winter. Use /winter on", "error");
      setSnowLevel(pct / 100);
      addChatMessage(`Snow layer set to ${Math.round(pct)}%`, "success");
      return;
    }

    if (name === "/snowfall") {
      if (typeof setSnowMode !== "function") return addChatMessage("Winter mode is unavailable", "error");
      const arg = (parts[1] || "").toLowerCase();
      if (arg === "") {
        addChatMessage(`Snowfall: ${winter.snowMode}, ${winter.snowing ? "snowing" : "not snowing"}, density ${Math.round(winter.intensity * 100)}%`, "success");
        return;
      }
      if (["auto", "on", "off"].includes(arg)) {
        if (arg === "on" && !winter.active) return addChatMessage("Snow can fall only in winter. Use /winter on", "error");
        setSnowMode(arg);
        addChatMessage(`Snowfall: ${arg}`, "success");
        return;
      }
      const pct = parseFloat(arg);
      if (isNaN(pct) || pct < 0 || pct > 100) return addChatMessage("Usage: /snowfall [auto|on|off|0-100]", "error");
      winter.intensity = pct / 100;
      addChatMessage(`Snowfall density: ${Math.round(pct)}%`, "success");
      return;
    }

if (name === "/screenshot") {
  takeScreenshot();
  return;
}

if (name === "/save") {
  saveGameData();
  return;
}

    addChatMessage(`${playerNick}: ${name}`, "cmd");
  }

  chatInputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      const cmd = chatInputEl.value.trim();
      if (cmd) {
        commandHistory.push(cmd);
        historyIndex = commandHistory.length;
        addChatMessage("> " + cmd, "cmd");
        executeCommand(cmd);
      }
      closeChat();
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeChat();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (historyIndex > 0) {
        historyIndex--;
        chatInputEl.value = commandHistory[historyIndex];
      }
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      if (historyIndex < commandHistory.length - 1) {
        historyIndex++;
        chatInputEl.value = commandHistory[historyIndex];
      } else {
        historyIndex = commandHistory.length;
        chatInputEl.value = "";
      }
    }
    e.stopPropagation();
  });

  document.addEventListener("keydown", (e) => {
    if (document.activeElement === chatInputEl) return;
    if (e.key === "t" || e.key === "T") {
      e.preventDefault();
      openChat();
    } else if (e.key === "/") {
      e.preventDefault();
      openChat("/");
    }
  });

  chatToggleBtn.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (chatOpen) closeChat();
    else openChat();
  });

  document.addEventListener("pointerdown", (e) => {
    if (!chatOpen) return;
    if (chatContainer.contains(e.target)) return;
    if (chatToggleBtn.contains(e.target)) return;
    closeChat();
  }, true);

  setTimeout(() => {
    addChatMessage("Press T or / to open chat. Type /help for a list of commands.", "success");
  }, 2500);
})();