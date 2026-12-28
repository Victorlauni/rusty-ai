import { ApiError, parseErrorResponse } from './api';
import type { ChatRequest, SseDelta, SseDone, SseError, SseMeta } from './types';

export interface ChatStreamHandlers {
  onMeta?: (meta: SseMeta) => void;
  onDelta?: (delta: SseDelta) => void;
  onDone?: (done: SseDone) => void;
  /** Terminal in-stream error event (`event: error`). */
  onError?: (err: SseError) => void;
}

export interface SseFrame {
  event: string;
  data: string;
}

/**
 * Incremental SSE frame parser. Feed decoded text chunks; complete frames (terminated by a
 * blank line) are returned and any partial tail is retained for the next chunk.
 */
export class SseParser {
  private buffer = '';

  push(chunk: string): SseFrame[] {
    this.buffer += chunk.replace(/\r\n?/g, '\n');
    const frames: SseFrame[] = [];
    let idx = this.buffer.indexOf('\n\n');
    while (idx !== -1) {
      const raw = this.buffer.slice(0, idx);
      this.buffer = this.buffer.slice(idx + 2);
      const frame = parseFrame(raw);
      if (frame) frames.push(frame);
      idx = this.buffer.indexOf('\n\n');
    }
    return frames;
  }

  /** Flush a trailing frame that was not blank-line terminated. */
  flush(): SseFrame[] {
    const raw = this.buffer;
    this.buffer = '';
    const frame = raw.trim() ? parseFrame(raw) : null;
    return frame ? [frame] : [];
  }
}

function parseFrame(raw: string): SseFrame | null {
  let event = 'message';
  const data: string[] = [];
  for (const line of raw.split('\n')) {
    if (!line || line.startsWith(':')) continue;
    const colon = line.indexOf(':');
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'event') event = value;
    else if (field === 'data') data.push(value);
  }
  if (data.length === 0) return null;
  return { event, data: data.join('\n') };
}

function dispatch(frame: SseFrame, h: ChatStreamHandlers): void {
  let payload: unknown;
  try {
    payload = JSON.parse(frame.data);
  } catch {
    return; // ignore malformed frames
  }
  switch (frame.event) {
    case 'meta':
      h.onMeta?.(payload as SseMeta);
      break;
    case 'delta':
      h.onDelta?.(payload as SseDelta);
      break;
    case 'done':
      h.onDone?.(payload as SseDone);
      break;
    case 'error':
      h.onError?.(payload as SseError);
      break;
    default:
      break;
  }
}

/**
 * Stream `POST /api/chat`. Resolves when the stream ends; rejects with `ApiError` for HTTP
 * failures (e.g. 502 `upstream_unreachable`) and with an `AbortError` when `signal` aborts.
 */
export async function streamChat(
  request: ChatRequest,
  handlers: ChatStreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  let res: Response;
  try {
    res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(request),
      signal,
      cache: 'no-store'
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') throw err;
    throw new ApiError(0, 'network_error', 'Cannot reach the rusty-ai web server (is `rusty-ai web` running?)');
  }
  if (!res.ok) throw await parseErrorResponse(res);
  if (!res.body) throw new ApiError(0, 'no_body', 'Streaming is not supported by this browser.');

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      for (const frame of parser.push(decoder.decode(value, { stream: true }))) dispatch(frame, handlers);
    }
    for (const frame of parser.push(decoder.decode())) dispatch(frame, handlers);
    for (const frame of parser.flush()) dispatch(frame, handlers);
  } finally {
    try {
      reader.releaseLock();
    } catch {
      /* already released */
    }
  }
}