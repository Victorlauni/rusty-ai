import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

declare const process: { env: Record<string, string | undefined> };

// Dev server proxies the rusty-ai localhost API (`rusty-ai web`, default 127.0.0.1:8082).
// The Rust server enforces Host/Origin CSRF checks, so the proxy rewrites Host and drops the
// browser's dev-server Origin (Sec-Fetch-Site stays same-origin from the browser's viewpoint).
const API_TARGET = process.env.RUSTY_AI_API ?? 'http://127.0.0.1:8082';

export default defineConfig({
  plugins: [svelte()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: API_TARGET,
        changeOrigin: true,
        configure(proxy) {
          proxy.on('proxyReq', (proxyReq) => {
            proxyReq.removeHeader('origin');
          });
        }
      },
      '/mcp': {
        target: API_TARGET,
        changeOrigin: true,
        configure(proxy) {
          proxy.on('proxyReq', (proxyReq) => {
            proxyReq.removeHeader('origin');
          });
        }
      },
      '/avatar': {
        target: API_TARGET,
        changeOrigin: true
      }
    }
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    sourcemap: false,
    cssCodeSplit: false,
    // Keep CSP (`script-src 'self'`) happy: no inline module-preload polyfill.
    modulePreload: { polyfill: false }
  }
});