const CACHE_NAME = "catcraft-static-v1.2.8";
const CACHE_PREFIX = "catcraft-static-";

const PRECACHE_URLS = [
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
  "./sw.js",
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

const SCOPE_URL = new URL(self.registration.scope);

function isSameOriginAndScope(url) {
  return url.origin === self.location.origin &&
         url.href.startsWith(SCOPE_URL.href);
}

function cacheKeyFor(request) {
  const url = new URL(request.url);

  if (url.pathname.endsWith("/game.html")) {
    url.search = "";
    url.hash = "";
  }

  return new Request(url.href, {
    method: "GET",
    credentials: "same-origin"
  });
}

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);

    await cache.addAll(PRECACHE_URLS.map(path => new URL(path, SCOPE_URL).href));

    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const cacheNames = await caches.keys();

    await Promise.all(cacheNames
      .filter(name => name.startsWith(CACHE_PREFIX) && name !== CACHE_NAME)
      .map(name => caches.delete(name)));

    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;

  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (!isSameOriginAndScope(url)) return;
  if (url.protocol !== "http:" && url.protocol !== "https:") return;

  const key = cacheKeyFor(request);

  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);

    const cached = await cache.match(key);
    if (cached) return cached;

    try {
      const response = await fetch(request);

      if (response && response.ok && response.type !== "opaque") {
        await cache.put(key, response.clone());
      }

      return response;
    } catch (error) {
      return new Response(
        "Catcraft: this resource has not been cached yet. Open it online once, then retry offline.",
        {
          status: 504,
          statusText: "Offline resource not cached",
          headers: { "Content-Type": "text/plain; charset=utf-8" }
        }
      );
    }
  })());
});
