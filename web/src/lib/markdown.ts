/**
 * Tiny, strict Markdown -> HTML renderer for model/journal text.
 *
 * Safety model: every character of the source is HTML-escaped BEFORE any markup is added,
 * markup is produced only from fixed templates, and links are limited to http(s) URLs. The
 * output therefore contains no attacker-controlled tags or attributes.
 *
 * Supported: paragraphs, headings, **bold**, *italic* / _italic_, `inline code`, fenced code
 * blocks, bullet / numbered lists, blockquotes, and [text](http(s)://url) links.
 */

const ESCAPES: Record<string, string> = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;'
};

export function escapeHtml(input: string): string {
  return input.replace(/[&<>"']/g, (c) => ESCAPES[c] ?? c);
}

// Private-use sentinels for placeholders; stripped from the input so they cannot be forged.
const CODE_MARK = '\u0001';
const LINK_MARK = '\u0002';
// eslint-disable-next-line no-control-regex
const SENTINELS = /[\u0000-\u0002]/g;

function emphasis(escaped: string): string {
  return escaped
    .replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>')
    .replace(/__([^_\n]+?)__/g, '<strong>$1</strong>')
    .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/(^|[^\w])_([^_\s][^_\n]*?)_(?!\w)/g, '$1<em>$2</em>');
}

export function isSafeHttpUrl(url: string): boolean {
  if (!/^https?:\/\/[^\s<>"'`]+$/i.test(url)) return false;
  try {
    const u = new URL(url);
    return u.protocol === 'http:' || u.protocol === 'https:';
  } catch {
    return false;
  }
}

function renderInline(src: string): string {
  const codes: string[] = [];
  const links: Array<{ text: string; url: string }> = [];

  let s = src.replace(/`([^`\n]+)`/g, (_m, code: string) => {
    codes.push(code);
    return `${CODE_MARK}${codes.length - 1}${CODE_MARK}`;
  });
  s = s.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (m, text: string, url: string) => {
    if (!isSafeHttpUrl(url)) return m; // left as plain (escaped) text
    links.push({ text, url });
    return `${LINK_MARK}${links.length - 1}${LINK_MARK}`;
  });

  s = emphasis(escapeHtml(s));

  s = s.replace(new RegExp(`${LINK_MARK}(\\d+)${LINK_MARK}`, 'g'), (_m, i: string) => {
    const link = links[Number(i)];
    if (!link) return '';
    return `<a href="${escapeHtml(link.url)}" target="_blank" rel="noopener noreferrer nofollow">${emphasis(
      escapeHtml(link.text)
    )}</a>`;
  });
  s = s.replace(new RegExp(`${CODE_MARK}(\\d+)${CODE_MARK}`, 'g'), (_m, i: string) => {
    return `<code>${escapeHtml(codes[Number(i)] ?? '')}</code>`;
  });
  return s;
}

export function renderMarkdown(source: string): string {
  const text = source.replace(SENTINELS, '').replace(/\r\n?/g, '\n');
  const lines = text.split('\n');
  const out: string[] = [];
  let i = 0;

  const isBlockStart = (l: string): boolean =>
    /^```/.test(l) ||
    /^\s{0,3}#{1,6}\s+\S/.test(l) ||
    /^\s*[-*+]\s+\S/.test(l) ||
    /^\s*\d+[.)]\s+\S/.test(l) ||
    /^\s{0,3}>\s?/.test(l);

  while (i < lines.length) {
    const line = lines[i] ?? '';

    if (line.trim() === '') {
      i++;
      continue;
    }

    const fence = /^```\s*([\w+-]*)\s*$/.exec(line);
    if (fence) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i] ?? '')) {
        body.push(lines[i] ?? '');
        i++;
      }
      i++; // closing fence (or end of a still-streaming block)
      const lang = (fence[1] ?? '').toLowerCase().replace(/[^\w+-]/g, '');
      out.push(
        `<pre class="md-code"${lang ? ` data-lang="${lang}"` : ''}><code>${escapeHtml(body.join('\n'))}</code></pre>`
      );
      continue;
    }

    const heading = /^\s{0,3}(#{1,6})\s+(.*\S)\s*$/.exec(line);
    if (heading) {
      const level = Math.min(6, (heading[1]?.length ?? 1) + 2);
      out.push(`<h${level}>${renderInline(heading[2] ?? '')}</h${level}>`);
      i++;
      continue;
    }

    if (/^\s*[-*+]\s+\S/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*+]\s+\S/.test(lines[i] ?? '')) {
        items.push(renderInline((lines[i] ?? '').replace(/^\s*[-*+]\s+/, '')));
        i++;
      }
      out.push(`<ul>${items.map((it) => `<li>${it}</li>`).join('')}</ul>`);
      continue;
    }

    if (/^\s*\d+[.)]\s+\S/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+[.)]\s+\S/.test(lines[i] ?? '')) {
        items.push(renderInline((lines[i] ?? '').replace(/^\s*\d+[.)]\s+/, '')));
        i++;
      }
      out.push(`<ol>${items.map((it) => `<li>${it}</li>`).join('')}</ol>`);
      continue;
    }

    if (/^\s{0,3}>\s?/.test(line)) {
      const quote: string[] = [];
      while (i < lines.length && /^\s{0,3}>\s?/.test(lines[i] ?? '')) {
        quote.push((lines[i] ?? '').replace(/^\s{0,3}>\s?/, ''));
        i++;
      }
      out.push(`<blockquote>${quote.map(renderInline).join('<br>')}</blockquote>`);
      continue;
    }

    const para: string[] = [];
    while (i < lines.length && (lines[i] ?? '').trim() !== '' && !isBlockStart(lines[i] ?? '')) {
      para.push(lines[i] ?? '');
      i++;
    }
    if (para.length === 0) {
      // Defensive: never loop forever on an unexpected line.
      para.push(lines[i] ?? '');
      i++;
    }
    out.push(`<p>${para.map(renderInline).join('<br>')}</p>`);
  }

  return out.join('');
}