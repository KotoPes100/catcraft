const CACHE_NAME = "catcraft-pwa-v1.2.6";
const CORE_FILES = [
  "./textures/bedrock.png",
  "./textures/water.png",
  "./textures/dirt.png",
  "./textures/metal-ingot.png",
  "./textures/grass_block_side.png",
  "./textures/planks.png",
  "./textures/oak_sapling.png",
  "./textures/sand.png",
  "./textures/oak-log.png",
  "./textures/stone.png",
  "./textures/log_top.png",
  "./textures/blueberry.png",
  "./textures/blueberry-bush.png",
  "./textures/box.png",
  "./textures/glass.png",
  "./textures/log.png",
  "./textures/blueberry-bush-with-berris.png",
  "./textures/leaves.png",
  "./textures/Light.png",
  "./textures/brick.png",
  "./textures/apple.png",
  "./textures/fish.png",
  "./textures/granite.png",
  "./textures/grass_block_top.png",
  "./textures/pickaxe.png",
  "./textures/snowflakes.png",
  "./textures/snow.png",
  "./textures/red-flower.png",
  "./textures/blue-flower.png",
  "./textures/metal-ore.png",
  "./textures/ice.png",
  "./textures/stick.png",
  "./textures/bed.png",
  "./textures/spruce_sapling.png",
  "./textures/skins/default.png",
  "./textures/skins/skins.json",
  "./blocks.js",
  "./blocks.json",
  "./chat.js",
  "./game.html",
  "./index.html",
  "./manifest.webmanifest",
  "./pwa-icon-192.png",
  "./pwa-icon-512.png",
  "./skins.js",
  "./sw.js",
  "./three.js",
  "./wallpaper-winter.jpg",
  "./world.js"
];

function cacheKey(requestOrUrl) {
  const url = new URL(typeof requestOrUrl === "string" ? requestOrUrl : requestOrUrl.url, self.location.href);
  url.search = "";
  url.hash = "";
  return new Request(url.href, { method: "GET" });
}

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    await Promise.all(CORE_FILES.map(async path => {
      try {
        const response = await fetch(path, { cache: "reload" });
        if (response.ok) await cache.put(cacheKey(path), response);
      } catch (_) {}
    }));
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

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  const key = cacheKey(request);
  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    try {
      const response = await fetch(request);
      if (response && response.ok) await cache.put(key, response.clone());
      return response;
    } catch (_) {
      const cached = await cache.match(key);
      if (cached) return cached;
      if (request.mode === "navigate" || request.destination === "document") {
        const fallback = await cache.match("./index.html");
        if (fallback) return fallback;
      }
      return new Response("Catcraft is unavailable offline. Open it online once to cache its files.", {
        status: 503,
        headers: { "Content-Type": "text/plain; charset=utf-8" }
      });
    }
  })());
});
