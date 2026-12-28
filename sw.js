const CACHE_NAME = "catcraft-cache-v2";
const OLD_CACHE_PREFIX = "catcraft-cache-";

const SHELL_FILES = [
  "./index.html",
  "./game.html"
];

const scopeURL = self.registration.scope;

function makeCacheKey(request) {
  const url = new URL(request.url);

  if (
    request.destination === "document" &&
    url.pathname.endsWith("/game.html")
  ) {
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

    await Promise.allSettled(
      SHELL_FILES.map(async file => {
        const response = await fetch(
          new URL(file, scopeURL),
          { cache: "reload" }
        );

        if (response.ok) {
          await cache.put(
            new URL(file, scopeURL).href,
            response
          );
        }
      })
    );

    await self.skipWaiting();
  })());
});

self.addEventListener("activate", event => {
  event.waitUntil((async () => {
    const keys = await caches.keys();

    await Promise.all(
      keys
        .filter(key =>
          key.startsWith(OLD_CACHE_PREFIX) &&
          key !== CACHE_NAME
        )
        .map(key => caches.delete(key))
    );

    await self.clients.claim();
  })());
});

self.addEventListener("fetch", event => {
  const request = event.request;

  if (request.method !== "GET") return;

  const url = new URL(request.url);

  if (url.origin !== self.location.origin) return;

  if (!url.href.startsWith(scopeURL)) return;

  if (url.protocol !== "http:" && url.protocol !== "https:") {
    return;
  }

  event.respondWith((async () => {
    const cache = await caches.open(CACHE_NAME);
    const key = makeCacheKey(request);

    try {
      const response = await fetch(request);

      if (response && response.ok && response.type !== "opaque") {
        await cache.put(key, response.clone());
      }

      return response;

    } catch (error) {
      const cached = await cache.match(key);

      if (cached) return cached;

      if (request.mode === "navigate") {
        const fallback = await cache.match(
          new URL("./index.html", scopeURL).href
        );

        if (fallback) return fallback;
      }

      return new Response(
        "The resource is not in the offline cache. Please open it while online at least once.",
        {
          status: 504,
          statusText: "Offline resource unavailable",
          headers: {
            "Content-Type": "text/plain; charset=utf-8"
          }
        }
      );
    }
  })());
});
