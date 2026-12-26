const CACHE_NAME = "catcraft-pwa-v1.2.1";
const CORE_FILES = [
  "./",
  "./index.html",
  "./game.html",
  "./manifest.webmanifest",
  "./pwa-icon-192.png",
  "./pwa-icon-512.png",
  "./skins.js",
  "./three.js",
  "./blocks.js",
  "./blocks.json",
  "./world.js",
  "./chat.js",
  "./wallpaper-winter.jpg",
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
  "./textures/skins/skins.json"
];

function cacheKey(requestOrUrl) {
  const url = new URL(
    typeof requestOrUrl === "string" ? requestOrUrl : requestOrUrl.url,
    self.location.href
  );
  url.search = "";
  url.hash = "";
  return url.href;
}

async function findCachedByPath(cache, request) {
  return cache.match(cacheKey(request));
}

self.addEventListener("install", event => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE_NAME);
    // addAll is deliberate: an incomplete offline shell must not be reported
    // as a successful installation.
    await cache.addAll(CORE_FILES);
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(
      keys.filter(key => key.startsWith("catcraft-pwa-") && key !== CACHE_NAME)
          .map(key => caches.delete(key))
    );
    await self.clients.claim();
  })());
});

async function networkFirst(request) {
  const cache = await caches.open(CACHE_NAME);
  try {
    const response = await fetch(request);
    if (response && response.ok) {
      await cache.put(cacheKey(request), response.clone());
    }
    return response;
  } catch (error) {
    const cached = await findCachedByPath(cache, request);
    if (cached) return cached;

    const url = new URL(request.url);
    const isMenu = url.pathname.endsWith("/") || url.pathname.endsWith("/index.html");
    if (isMenu) {
      const menu = await cache.match(new URL("./index.html", self.registration.scope).href);
      if (menu) return menu;
    }
    return new Response(
      "Catcraft is unavailable offline. Open the game once while online to cache it.",
      { status: 503, headers: { "Content-Type": "text/plain; charset=utf-8" } }
    );
  }
}

async function staleWhileRevalidate(request) {
  const cache = await caches.open(CACHE_NAME);
  const key = cacheKey(request);
  const cached = await cache.match(key);
  const update = fetch(request).then(response => {
    if (response && response.ok) {
      return cache.put(key, response.clone()).then(() => response);
    }
    return response;
  }).catch(() => null);

  if (cached) {
    eventWaitUntilSafe(update);
    return cached;
  }
  const fresh = await update;
  return fresh || new Response("", {
    status: 504,
    statusText: "Offline and not cached"
  });
}

function eventWaitUntilSafe(promise) {
  // The cache update is best-effort when a cached response can be returned.
  promise.catch(() => {});
}

self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  if (request.mode === "navigate" || request.destination === "document") {
    event.respondWith(networkFirst(request));
  } else {
    event.respondWith(staleWhileRevalidate(request));
  }
});
