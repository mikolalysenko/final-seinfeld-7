// Cross-Origin Isolation Service Worker for GitHub Pages.
// Adds COOP/COEP headers to app shell & scripts so SharedArrayBuffer works on
// static hosts that don't support custom HTTP headers. Disc shard Range
// requests and /data/ assets bypass the worker completely for native streaming speed.
"use strict";

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" && req.method !== "HEAD") return;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
  if (req.headers.has("range")) return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  // Let browser handle disc shard Range requests, sync XHR & hotlinked media natively.
  if (url.pathname.includes("/data/") || url.pathname.includes("/media/")) return;

  e.respondWith(
    fetch(req).then((res) => {
      if (res.status === 0 || res.type === "opaque" || res.type === "opaqueredirect") return res;
      const headers = new Headers(res.headers);
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Resource-Policy", "same-origin");
      return new Response(res.body, {
        status: res.status,
        statusText: res.statusText,
        headers,
      });
    })
  );
});
