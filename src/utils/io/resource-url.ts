// Resolve resource URLs and cache HTTP responses independently of the file format.
import { errorMessage } from "./bytes.ts";

export type ResourceRoot = string | URL;

/** Shared options for reading snapshot resources. */
export interface ResourceReadOptions {
  /** Cache bucket key; defaults to the resolved URL. */
  cacheKey?: string;
  /** Cache Storage for small HTTP resources. Defaults to `globalThis.caches` when available. */
  cacheStorage?: CacheStorage;
  /** Cache bucket name; each reader supplies its own default. */
  cacheName?: string;
  /** Set false to bypass the cache entirely. */
  cache?: boolean;
  /** Ignore cached entries and overwrite them. */
  force?: boolean;
  signal?: AbortSignal;
  fetch?: (input: string, init?: RequestInit) => Promise<Response>;
}

const REFRESH_TIMEOUT_MS = 30_000;

export class ResourceFetchError extends Error {
  url: string;
  status: number;
  statusText: string;

  constructor(url: string, response: Response) {
    super(`GET ${url} failed: ${response.status} ${response.statusText}`);
    this.name = "ResourceFetchError";
    this.url = url;
    this.status = response.status;
    this.statusText = response.statusText;
  }
}

export function resolveUrlResource(root: ResourceRoot, rel: string): string {
  const base = ensureTrailingSlash(String(root));
  const url = isUrlLike(base) ? base : new URL(base, globalThis.location?.href);
  return new URL(rel, url).toString();
}

/** The text each URL had when this page first read it, so that one load never mixes two versions. */
const pageTexts = new Map<string, Promise<string>>();

/**
 * Read a text resource. A cached copy is returned without waiting and refreshed in the background
 * once per page, so an update reaches the next load and loading never blocks on the network or
 * fails offline. A file under a commit hash never changes and is not refreshed. Within a page,
 * every read of a URL returns the text of its first read.
 */
export function fetchCachedText(url: string, options: ResourceReadOptions = {}): Promise<string> {
  const key = `${options.cache === false ? "" : options.cacheName ?? "resource-cache-v1"}|${url}`;
  if (options.force) pageTexts.delete(key);
  let text = pageTexts.get(key);
  if (!text) {
    text = readCachedText(url, options);
    pageTexts.set(key, text);
    // A failed read is retried at the next call.
    text.catch(() => {
      if (pageTexts.get(key) === text) pageTexts.delete(key);
    });
  }
  return text;
}

async function readCachedText(url: string, options: ResourceReadOptions): Promise<string> {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") throw new Error("No fetch implementation available");
  const cache = options.cache === false ? null : await openNamedCache(options, "resource-cache-v1");
  if (cache && !options.force) {
    try {
      const hit = await cache.match(url);
      if (hit) {
        const text = await hit.text();
        if (!isPinnedHubFile(url)) void refreshCachedText(url, cache, fetchImpl);
        return text;
      }
    } catch {
      // A browser can evict a cached response or restrict access after opening the cache.
    }
  }
  const response = await fetchImpl(url, { signal: options.signal });
  if (!response.ok) throw new ResourceFetchError(url, response);
  if (cache) {
    try {
      await cache.put(url, response.clone());
    } catch (error) {
      if (typeof console !== "undefined") console.warn(`resource cache write failed: ${errorMessage(error)}`);
    }
  }
  return response.text();
}

/** Store the current version for the next load. Offline or on any failure, the cached copy stays. */
async function refreshCachedText(url: string, cache: Cache, fetchImpl: NonNullable<ResourceReadOptions["fetch"]>): Promise<void> {
  try {
    const response = await fetchImpl(url, { signal: AbortSignal.timeout(REFRESH_TIMEOUT_MS) });
    if (response.ok) await cache.put(url, response);
    else await response.body?.cancel();
  } catch {
    // Keep the cached copy.
  }
}

/** A Hub file under a commit hash (`/resolve/<40 hex>/`) never changes. */
function isPinnedHubFile(url: string): boolean {
  return /\/resolve\/[0-9a-f]{40}\//i.test(url);
}

export function isHttpResource(value: ResourceRoot): boolean {
  if (value instanceof URL) return value.protocol === "http:" || value.protocol === "https:";
  return /^https?:/i.test(value);
}

export function isUrlLike(value: string): boolean {
  return /^[a-z][a-z0-9+.-]*:/i.test(value);
}

export function ensureTrailingSlash(value: string): string {
  return value.endsWith("/") ? value : `${value}/`;
}

/** Open a browser cache when storage is available. The suffix also applies to custom names. */
export async function openNamedCache(
  options: { cacheStorage?: CacheStorage; cacheName?: string },
  defaultName: string,
  suffix = "",
): Promise<Cache | null> {
  try {
    const storage = options.cacheStorage ?? globalThis.caches;
    return storage?.open ? await storage.open((options.cacheName ?? defaultName) + suffix) : null;
  } catch {
    // Access to Cache Storage may be denied even when the API is present.
    return null;
  }
}
