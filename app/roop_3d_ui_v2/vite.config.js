import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'
import { dirname, resolve } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
// React UI 1.0 of Roop 3D. V2 has its own screens and visuals, but reaches the engine through 1.0's LOGIC
// modules (the API client, contracts, live-preview payload builder, frame scrubber, model catalog), so the
// engine contract has one source. Nothing visual is imported from there (no components, no CSS).
const V1 = resolve(here, '../roop_3d_ui/src')

const apiPort = process.env.ROOP3D_PORT || '8030'
const port = process.env.PORT ? Number(process.env.PORT) : 5175
const target = `http://127.0.0.1:${apiPort}`

export default defineConfig({
  // Served by roop_3d/server/api.py under /v2/ beside React UI 1.0 at "/". Routing is hash based, so only
  // asset URLs need the prefix and Vite rewrites them from `base`.
  base: '/v2/',
  plugins: [react()],
  resolve: {
    alias: { '@v1': V1 },
    // 1.0's modules sit outside this root; without dedupe their `react` import would resolve to
    // roop_3d_ui/node_modules and the app would run two Reacts.
    dedupe: ['react', 'react-dom'],
  },
  server: {
    host: '127.0.0.1',
    port,
    strictPort: true,
    proxy: {
      '/api': { target, changeOrigin: true, ws: true },
    },
    fs: { allow: [here, V1] },
  },
  preview: { port, proxy: { '/api': { target, changeOrigin: true, ws: true } } },
  build: { chunkSizeWarningLimit: 1200 },
})
