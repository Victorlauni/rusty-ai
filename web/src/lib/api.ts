import type {
  CuriosityAddBody,
  CuriosityAddResult,
  CuriosityListResponse,
  CuriosityItem,
  CuriosityStatus,
  ExploreReport,
  ExploreTriggerBody,
  ExplorationsResponse,
  GitDiffsReport,
  Health,
  HeartbeatReport,
  HeartbeatTriggerBody,
  JournalResponse,
  MindResponse,
  OutboxClearResponse,
  OutboxListResponse,
  OutboxMessage,
  OutboxStatus,
  TraceRef,
  TraceTag,
  TraceTagBody,
  TraceTagKind,
  TracesResponse
} from './types';

/** Error thrown for any non-2xx HTTP response or transport failure. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }

  get isBusy(): boolean {
    return this.status === 409;
  }

  get isUpstreamDown(): boolean {
    return this.status === 502;
  }
}

export async function parseErrorResponse(res: Response): Promise<ApiError> {
  let code = 'http_error';
  let message = `HTTP ${res.status} ${res.statusText}`.trim();
  try {
    const text = await res.text();
    if (text) {
      try {
        const body = JSON.parse(text) as Partial<{ error: string; code: string }>;
        if (typeof body.error === 'string') message = body.error;
        if (typeof body.code === 'string') code = body.code;
      } catch {
        message = text.slice(0, 300);
      }
    }
  } catch {
    /* keep defaults */
  }
  return new ApiError(res.status, code, message);
}

async function request<T>(
  method: 'GET' | 'POST',
  path: string,
  body?: unknown,
  signal?: AbortSignal
): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method,
      headers: body === undefined ? { Accept: 'application/json' } : { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
      cache: 'no-store'
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new ApiError(0, 'network_error', 'Cannot reach the rusty-ai web server (is `rusty-ai web` running?)');
  }
  if (!res.ok) throw await parseErrorResponse(res);
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== '') sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : '';
}

// --- Health / mind / diffs --------------------------------------------------------------
export const getHealth = (signal?: AbortSignal) => request<Health>('GET', '/api/health', undefined, signal);
export const getMind = (signal?: AbortSignal) => request<MindResponse>('GET', '/api/mind', undefined, signal);
export const getDiffs = (limit = 10, signal?: AbortSignal) =>
  request<GitDiffsReport>('GET', `/api/diffs${qs({ limit })}`, undefined, signal);

// --- Outbox -----------------------------------------------------------------------------
export const getOutbox = (status?: OutboxStatus | 'all', limit = 50, signal?: AbortSignal) =>
  request<OutboxListResponse>('GET', `/api/outbox${qs({ status, limit })}`, undefined, signal);
export const markOutboxRead = (id: number) => request<OutboxMessage>('POST', `/api/outbox/${id}/read`);
export const dismissOutbox = (id: number) => request<OutboxMessage>('POST', `/api/outbox/${id}/dismiss`);
export const clearOutbox = () => request<OutboxClearResponse>('POST', '/api/outbox/clear');

// --- Curiosity & explorations -----------------------------------------------------------
export const getCuriosity = (status?: CuriosityStatus | 'all', limit = 100, signal?: AbortSignal) =>
  request<CuriosityListResponse>('GET', `/api/curiosity${qs({ status, limit })}`, undefined, signal);
export const addCuriosity = (body: CuriosityAddBody) => request<CuriosityAddResult>('POST', '/api/curiosity', body);
export const parkCuriosity = (id: number) => request<CuriosityItem>('POST', `/api/curiosity/${id}/park`);
export const dropCuriosity = (id: number) => request<CuriosityItem>('POST', `/api/curiosity/${id}/drop`);
export const getExplorations = (limit = 20, signal?: AbortSignal) =>
  request<ExplorationsResponse>('GET', `/api/explorations${qs({ limit })}`, undefined, signal);
export const getExplorationJournal = (id: number, signal?: AbortSignal) =>
  request<JournalResponse>('GET', `/api/explorations/${id}/journal`, undefined, signal);

// --- Traces -----------------------------------------------------------------------------
export const getTraces = (tag?: TraceTagKind, limit = 30, signal?: AbortSignal) =>
  request<TracesResponse>('GET', `/api/traces${qs({ tag, limit })}`, undefined, signal);
export const tagTrace = (traceRef: TraceRef, body: TraceTagBody) =>
  request<TraceTag>('POST', `/api/traces/${encodeURIComponent(traceRef)}/tag`, body);

// --- Action triggers (409 => already running) -------------------------------------------
export const triggerExplore = (body: ExploreTriggerBody = {}) => request<ExploreReport>('POST', '/api/explore', body);
export const triggerHeartbeat = (body: HeartbeatTriggerBody = {}) =>
  request<HeartbeatReport>('POST', '/api/heartbeat', body);