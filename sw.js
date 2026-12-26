// Catcraft PWA — cache version 1.2.2
const CACHE_NAME = "catcraft-pwa-v1.2.2";
const CORE_FILES = [
  "./",
  "./blocks.js",
  "./blocks.json",
  "./chat.js",
  "./game.html",
  "./index.html",
  "./manifest.webmanifest",
  "./pwa-icon-192.png",
  "./pwa-icon-512.png",
  "./skins.js",
  "./textures/Light.png",
  "./textures/apple.png",
  "./textures/bed.png",
  "./textures/bedrock.png",
  "./textures/blue-flower.png",
  "./textures/blueberry-bush-with-berris.png",
  "./textures/blueberry-bush.png",
  "./textures/blueberry.png",
  "./textures/box.png",
  "./textures/brick.png",
  "./textures/dirt.png",
  "./textures/fish.png",
  "./textures/glass.png",
  "./textures/granite.png",
  "./textures/grass_block_side.png",
  "./textures/grass_block_top.png",
  "./textures/ice.png",
  "./textures/leaves.png",
  "./textures/log.png",
  "./textures/log_top.png",
  "./textures/metal-ingot.png",
  "./textures/metal-ore.png",
  "./textures/oak-log.png",
  "./textures/oak_sapling.png",
  "./textures/pickaxe.png",
  "./textures/planks.png",
  "./textures/red-flower.png",
  "./textures/sand.png",
  "./textures/skins/default.png",
  "./textures/skins/skins.json",
  "./textures/snow.png",
  "./textures/snowflakes.png",
  "./textures/spruce_sapling.png",
  "./textures/stick.png",
  "./textures/stone.png",
  "./textures/water.png",
  "./three.js",
  "./wallpaper-winter.jpg",
  "./world.js"
];

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    // Only files verified to exist in this release are precached.
    await cache.addAll(CORE_FILES);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys
      .filter(key => key.startsWith("catcraft-pwa-") && key !== CACHE_NAME)
      .map(key => caches.delete(key)));
    await self.clients.claim();
  })());
});

// Online: always fetch the current file first and replace its cached copy.
// Offline: use the last successfully cached copy.
async function freshFirst(request) {
  const cache = await caches.open(CACHE_NAME);
  const url = new URL(request.url);
  const keyUrl = new URL(url.href);
  keyUrl.search = "";
  keyUrl.hash = "";
  const key = keyUrl.href;

  try {
    const response = await fetch(request, { cache: "no-store" });
    if (response && response.ok) {
      await cache.put(key, response.clone());
    }
    return response;
  } catch (error) {
    const cached = await cache.match(key);
    if (cached) return cached;
    if (request.mode === "navigate") {
      const fallback = await cache.match(new URL("./index.html", self.registration.scope).href);
      if (fallback) return fallback;
    }
    return new Response("Catcraft resource is not available offline.", {
      status: 503,
      headers: { "Content-Type": "text/plain; charset=utf-8" }
    });
  }
}

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith(freshFirst(request));
});
