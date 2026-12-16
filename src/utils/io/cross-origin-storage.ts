// Share weight files across origins with the Cross-Origin Storage (COS) API
// (https://github.com/WICG/cross-origin-storage). COS stores whole files by their SHA-256 hash, and
// the Hub lists that hash for every LFS file, so a file another site already downloaded opens from
// COS without being downloaded again. Reads take byte ranges from the stored Blob. A file downloaded
// here first lands in the IndexedDB chunk cache. Once it is complete, the chunks are joined into one
// Blob and stored in COS, which verifies the hash before it accepts the file.
//
// COS is used whenever the browser exposes `navigator.crossOriginStorage` (natively or through the
// COS extension, https://goo.gle/cos-extension): either one means the user chose to share files.

import { toArrayBuffer } from "./bytes.ts";
import type { ByteRangeOptions, ByteSource } from "./byte-source.ts";
import type { ByteRangeCache } from "./byte-range-cache.ts";

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

interface CrossOriginStorageHash {
  algorithm: "SHA-256";
  value: string;
}

interface CrossOriginStorageFileHandleOptions {
  create?: boolean;
  /** `"*"` lets every origin read the file. Omitted, only same-site documents can. */
  origins?: "*" | string[];
}

/** `navigator.crossOriginStorage`. */
interface CrossOriginStorageManager {
  getFileHandle(hash: CrossOriginStorageHash, options?: CrossOriginStorageFileHandleOptions): Promise<FileSystemFileHandle>;
}

/** Options shared by the weight openers. */
export interface CrossOriginStorageOptions {
  /** Read and store weight files in Cross-Origin Storage. Defaults to true where the API exists. */
  crossOriginStorage?: boolean;
  /** Fetches the LFS pointer, with the access token for a gated repo. */
  fetch?: FetchLike;
  signal?: AbortSignal;
}

/** Each repo revision's file listing, so that a later visit, online or not, knows the hashes without waiting. */
const HASH_CACHE_NAME = "diffusers-cos-hash-cache-v1";
const HASH_LOOKUP_TIMEOUT_MS = 4000;
/** Bytes the reader skipped that may be downloaded to complete a file for COS, as a share of its size. */
const MAX_GAP_SHARE = 0.1;
/** At least this many skipped bytes may always be downloaded (headers, alignment padding). */
const MIN_GAP_ALLOWANCE = 16 << 20;
/** Gaps closer than this are fetched as one request. */
const GAP_MERGE_DISTANCE = 1 << 20;
/** A file whose chunk cache saw no write for this long is checked for completeness and stored in COS. */
const WRITE_IDLE_MS = 2000;

/** The page's COS manager, or null when the API is missing. */
export function crossOriginStorage(): CrossOriginStorageManager | null {
  const manager = (globalThis.navigator as { crossOriginStorage?: CrossOriginStorageManager } | undefined)?.crossOriginStorage;
  return typeof manager?.getFileHandle === "function" ? manager : null;
}

function getFileHandle(
  manager: CrossOriginStorageManager,
  hash: string,
  options?: CrossOriginStorageFileHandleOptions,
): Promise<FileSystemFileHandle> {
  return manager.getFileHandle({ algorithm: "SHA-256", value: hash }, options);
}

function enabled(url: string, options: CrossOriginStorageOptions): CrossOriginStorageManager | null {
  if (options.crossOriginStorage === false || !/^https?:/i.test(url)) return null;
  return crossOriginStorage();
}

// ── Hash lookup ────────────────────────────────────────────────────────────

/** A repo revision's commit, and the SHA-256 of each of its LFS files by path. */
interface RepoListing {
  commit: string;
  hashes: Record<string, string>;
}

/** Per listing: what an earlier visit stored, and this page's lookup. */
const listings = new Map<string, { stored: Promise<RepoListing | null>; current: Promise<RepoListing | null> }>();
let hashCache: Promise<Cache | null> | undefined;

function openHashCache(): Promise<Cache | null> {
  return hashCache ??= Promise.resolve(globalThis.caches?.open(HASH_CACHE_NAME)).then((cache) => cache ?? null, () => null);
}

/** The listing request for a Hub file URL (`<origin>/<org>/<name>/resolve/<revision>/<path>`), with the file's path. */
function hubFile(url: string): { listing: string; revision: string; path: string } | null {
  try {
    const { origin, pathname } = new URL(url);
    const match = /^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(pathname);
    if (!match) return null;
    return {
      listing: `${origin}/api/models/${match[1]}/revision/${match[2]}?blobs=true`,
      revision: decodeURIComponent(match[2]),
      path: match[3].split("/").map(decodeURIComponent).join("/"),
    };
  } catch {
    return null;
  }
}

/**
 * The SHA-256 of a Hub file, from its repo's file listing: one request per repo revision lists the
 * hash of every LFS file. A listing an earlier visit stored is used without waiting, and a branch's
 * listing is looked up again in the background once per page, so an update on the branch reaches
 * the next load. Only a first visit waits for the lookup, up to a timeout. Every failure resolves
 * to null: the file then downloads without COS. Null as well for a file that is not on the Hub or
 * not in LFS.
 */
export async function resolveFileHash(url: string, options: { fetch?: FetchLike } = {}): Promise<string | null> {
  const file = hubFile(url);
  if (!file) return null;
  let entry = listings.get(file.listing);
  if (!entry) {
    const stored = readListing(file.listing);
    // The files of a commit never change, so its stored listing needs no lookup.
    const current = stored.then((known) => known && /^[0-9a-f]{40}$/i.test(file.revision)
      ? known
      : fetchListing(file.listing, options.fetch ?? globalThis.fetch));
    entry = { stored, current };
    listings.set(file.listing, entry);
  }
  // A file the stored listing lacks (one added to the repo since) waits for the lookup.
  return (await entry.stored)?.hashes[file.path] ?? (await entry.current)?.hashes[file.path] ?? null;
}

async function readListing(key: string): Promise<RepoListing | null> {
  try {
    const hit = await (await openHashCache())?.match(key);
    return hit ? validListing(await hit.json()) : null;
  } catch {
    // An evicted or unreadable entry is a miss.
    return null;
  }
}

async function fetchListing(key: string, fetchImpl: FetchLike): Promise<RepoListing | null> {
  try {
    const response = await fetchImpl(key, { signal: AbortSignal.timeout(HASH_LOOKUP_TIMEOUT_MS) });
    if (!response.ok) {
      await response.body?.cancel().catch(() => {});
      return null;
    }
    const { sha, siblings } = await response.json() as {
      sha?: unknown;
      siblings?: ReadonlyArray<{ rfilename?: unknown; lfs?: { sha256?: unknown } }>;
    };
    const hashes: Record<string, string> = {};
    for (const { rfilename, lfs } of Array.isArray(siblings) ? siblings : []) {
      if (typeof rfilename === "string" && typeof lfs?.sha256 === "string") hashes[rfilename] = lfs.sha256;
    }
    const listing = validListing({ commit: sha, hashes });
    if (listing) await (await openHashCache())?.put(key, Response.json(listing)).catch(() => {});
    return listing;
  } catch {
    // Offline, timed out, or not a listing.
    return null;
  }
}

function validListing(value: unknown): RepoListing | null {
  const { commit, hashes } = (value ?? {}) as Partial<RepoListing>;
  if (typeof commit !== "string" || !/^[0-9a-f]{40}$/i.test(commit) || !hashes || typeof hashes !== "object") return null;
  for (const hash of Object.values(hashes)) if (typeof hash !== "string" || !/^[0-9a-f]{64}$/.test(hash)) return null;
  return { commit, hashes };
}

// ── Reading ────────────────────────────────────────────────────────────────

/**
 * A byte source over a Blob. Every read is a cache hit (`readTensor`), so a load reports its bytes
 * as `fromCache`. Its `cos:` URL marks it as a local file, so CPU placement and offloading read it
 * directly, without preparing a copy in the chunk cache.
 */
export function openBlobByteSource(url: string, blob: Blob, hash: string): ByteSource {
  const read = async (begin: number, end: number, signal?: AbortSignal): Promise<Uint8Array> => {
    if (!Number.isSafeInteger(begin) || !Number.isSafeInteger(end) || begin < 0 || end < begin || end > blob.size) {
      throw new RangeError(`Invalid byte range [${begin}, ${end}) of a ${blob.size}-byte file`);
    }
    signal?.throwIfAborted();
    const bytes = new Uint8Array(await blob.slice(begin, end).arrayBuffer());
    signal?.throwIfAborted();
    return bytes;
  };
  return {
    url,
    size: blob.size,
    acceptsRanges: true,
    resourceIdentity: `sha256|${hash}`,
    writeTensorAcceptsEphemeralBytes: true,
    readRange: (begin: number, end: number, options?: ByteRangeOptions) => read(begin, end, options?.signal),
    async readRangeInto(begin, end, destination, options) {
      if (destination.byteLength !== end - begin) {
        throw new RangeError(`Destination has ${destination.byteLength} bytes; expected ${end - begin} for range [${begin}, ${end})`);
      }
      destination.set(await read(begin, end, options?.signal));
    },
    readAll: (options?: ByteRangeOptions) => read(0, blob.size, options?.signal),
    readTensor: (begin: number, end: number) => read(begin, end),
    async writeTensor(): Promise<void> {},
    async close(): Promise<void> {},
  };
}

/** What COS holds for a file: a source to read it from, or the hash to store it under once downloaded. */
export type CrossOriginStorageLookup = { source: ByteSource; hash: string } | { source: null; hash: string };

/** Open `url` from COS. Null when COS is off or unavailable, or the file's hash is unknown. */
export async function openFromCrossOriginStorage(
  url: string | URL,
  options: CrossOriginStorageOptions = {},
): Promise<CrossOriginStorageLookup | null> {
  const href = String(url);
  const manager = enabled(href, options);
  if (!manager) return null;
  const hash = await resolveFileHash(href, options);
  options.signal?.throwIfAborted();
  if (!hash) return null;
  try {
    const file = await (await getFileHandle(manager, hash)).getFile();
    options.signal?.throwIfAborted();
    return { source: openBlobByteSource(`cos:${href}`, file, hash), hash };
  } catch {
    // A miss or a failed read falls back to the download, silently.
    options.signal?.throwIfAborted();
    return { source: null, hash };
  }
}

// ── Storing ────────────────────────────────────────────────────────────────

const storing = new Map<string, Promise<boolean>>();
/** Readers open over each file's chunk cache. A file's chunks are dropped only when none is open. */
const openReaders = new Map<string, number>();

interface StoreFileOptions {
  /** The network source of the file, for the bytes its reader skipped. */
  source: ByteSource;
  cache: ByteRangeCache;
  cacheKey: string;
  hash: string;
  /** Let every origin read the stored file. Otherwise, only same-site documents can. */
  shareWithAllOrigins: boolean;
  /** The load's signal. An aborted load stores nothing, so it downloads nothing more. */
  signal?: AbortSignal;
}

/**
 * Track `cached`, a reader over the chunk cache of `cacheKey`, until it closes. With `store`, the
 * file also goes to COS: when the reader opens on a file an earlier visit cached (`cachedBefore`),
 * once its download completes, and when it closes. Pipelines keep their readers open for their whole
 * life, so the first two are what store most files. A download counts as complete when writes to the
 * chunk cache pause and the chunks cover the file but for header-sized gaps. A file fetched with a
 * custom `fetch` (which carries the access token of a gated repo) is stored for same-site reads only.
 */
export function holdChunkCache(cached: ByteSource, cacheKey: string, store: StoreFileOptions | null, cachedBefore: boolean): void {
  openReaders.set(cacheKey, (openReaders.get(cacheKey) ?? 0) + 1);
  if (store && cachedBefore) storeInCrossOriginStorageLater(store, false);
  let open = true;
  if (store) {
    const writeTensor = cached.writeTensor;
    let idle: ReturnType<typeof setTimeout> | undefined;
    cached.writeTensor = async (begin, end, bytes) => {
      try {
        return await writeTensor.call(cached, begin, end, bytes);
      } finally {
        clearTimeout(idle);
        idle = setTimeout(() => {
          if (open && !store.signal?.aborted) storeInCrossOriginStorageLater(store, false);
        }, WRITE_IDLE_MS);
      }
    };
  }
  const close = cached.close;
  cached.close = async () => {
    try {
      return await close.call(cached);
    } finally {
      if (open) {
        open = false;
        const remaining = (openReaders.get(cacheKey) ?? 1) - 1;
        if (remaining > 0) openReaders.set(cacheKey, remaining);
        else openReaders.delete(cacheKey);
        if (store && !store.signal?.aborted) storeInCrossOriginStorageLater(store, true);
      }
    }
  };
}

/** Drop a file's chunk copy once COS serves it, unless a reader still uses those chunks. */
export function dropChunkCacheLater(cache: ByteRangeCache | null, cacheKey: string): void {
  if (cache?.delete) background(() => dropChunks(cache, cacheKey));
}

async function dropChunks(cache: ByteRangeCache, cacheKey: string): Promise<void> {
  if (!openReaders.has(cacheKey)) await cache.delete?.(cacheKey)?.catch(() => {});
}

function background(task: () => unknown): void {
  const run = (): void => {
    void task();
  };
  const scheduler = (globalThis as { scheduler?: { postTask?(task: () => void, options: { priority: string }): Promise<void> } }).scheduler;
  if (scheduler?.postTask) scheduler.postTask(run, { priority: "background" }).catch(() => {});
  else setTimeout(run, 0);
}

/**
 * Store the file in COS in the background, joined from its cached chunks, then drop those chunks:
 * later loads read the file from COS. With `fillGaps`, the reader is done, and the bytes it skipped
 * may be downloaded to complete the file, unless it left most of the file unread (a text encoder's
 * embedding rows, say). Otherwise, only header-sized gaps are filled, so this never competes with a
 * download in progress.
 */
export function storeInCrossOriginStorageLater(options: StoreFileOptions, fillGaps: boolean): void {
  background(() => storeInCrossOriginStorage(options, fillGaps));
}

/** Store the file in COS. Resolves to whether COS now holds it. Never rejects. */
export function storeInCrossOriginStorage(options: StoreFileOptions, fillGaps: boolean): Promise<boolean> {
  let pending = storing.get(options.hash);
  if (!pending) {
    pending = store(options, fillGaps).finally(() => storing.delete(options.hash));
    storing.set(options.hash, pending);
  }
  return pending;
}

async function store({ source, cache, cacheKey, hash, shareWithAllOrigins }: StoreFileOptions, fillGaps: boolean): Promise<boolean> {
  const manager = crossOriginStorage();
  if (!manager) return false;
  try {
    try {
      await getFileHandle(manager, hash);
      // Another page or tab stored it meanwhile.
      await dropChunks(cache, cacheKey);
      return true;
    } catch (error) {
      if ((error as { name?: string }).name !== "NotFoundError") throw error;
    }
    const blob = await assembleFile(source, cache, cacheKey, fillGaps);
    if (!blob) return false;
    const handle = await getFileHandle(manager, hash, { create: true, ...shareWithAllOrigins && { origins: "*" } });
    const writable = await handle.createWritable();
    try {
      await writable.write(blob);
      await writable.close();
    } catch (error) {
      await writable.abort().catch(() => {});
      throw error;
    }
    // Drop the chunks only once COS confirms it holds the file, so the bytes always stay in one of the two.
    await getFileHandle(manager, hash);
    await dropChunks(cache, cacheKey);
    return true;
  } catch {
    // The file stays in the chunk cache, silently.
    return false;
  }
}

/**
 * The whole file as one Blob of its cached chunks. The cache keeps chunks as Blobs, so this reads
 * none of them into memory. The bytes no chunk holds (the header, padding between tensors) are
 * downloaded, unless there are too many of them. Null when the file can't be completed.
 */
async function assembleFile(source: ByteSource, cache: ByteRangeCache, key: string, fillGaps: boolean): Promise<Blob | null> {
  const size = source.size;
  if (size == null || !cache.ranges || !cache.blob) return null;
  const ranges = [...await cache.ranges(key)].sort((a, b) => a[0] - b[0]);

  // The spans no chunk covers, merging those close together into one request.
  const gaps: Array<[number, number]> = [];
  for (let position = 0, i = 0; position < size;) {
    let reach = position;
    for (; i < ranges.length && ranges[i][0] <= position; ++i) reach = Math.max(reach, ranges[i][1]);
    if (reach > position) {
      position = reach;
      continue;
    }
    const next = Math.min(size, ranges[i]?.[0] ?? size);
    const last = gaps.at(-1);
    if (last && position - last[1] < GAP_MERGE_DISTANCE) last[1] = next;
    else gaps.push([position, next]);
    position = next;
  }
  const missing = gaps.reduce((sum, [begin, end]) => sum + end - begin, 0);
  if (missing > (fillGaps ? Math.max(MIN_GAP_ALLOWANCE, size * MAX_GAP_SHARE) : MIN_GAP_ALLOWANCE)) return null;

  const fetched: Array<{ begin: number; end: number; blob: Blob }> = [];
  for (const [begin, end] of gaps) {
    const bytes = await source.readRange(begin, end);
    if (bytes.byteLength !== end - begin) return null;
    fetched.push({ begin, end, blob: new Blob([toArrayBuffer(bytes)]) });
  }

  // Walk the file, taking each span from a fetched gap or the chunk that reaches furthest.
  const chunks = new Map<string, Promise<Blob | null>>();
  const parts: Blob[] = [];
  let gap = 0;
  for (let position = 0; position < size;) {
    const span = fetched[gap];
    if (span && span.begin <= position) {
      parts.push(span.blob.slice(position - span.begin));
      position = span.end;
      ++gap;
      continue;
    }
    let best: readonly [number, number] | undefined;
    for (const range of ranges) {
      if (range[0] > position) break;
      if (range[1] > position && (!best || range[1] > best[1])) best = range;
    }
    if (!best) return null;
    const id = `${best[0]}:${best[1]}`;
    if (!chunks.has(id)) chunks.set(id, cache.blob(key, best[0], best[1]));
    const chunk = await chunks.get(id);
    if (!chunk || chunk.size !== best[1] - best[0]) return null;
    const end = Math.min(best[1], span?.begin ?? size, size);
    parts.push(chunk.slice(position - best[0], end - best[0]));
    position = end;
  }
  const blob = new Blob(parts);
  return blob.size === size ? blob : null;
}
