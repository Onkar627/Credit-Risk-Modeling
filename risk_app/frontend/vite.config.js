import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'

export default defineConfig(({ mode }) => {
  const demo = mode === 'demo'
  return {
    server: { host: '127.0.0.1', proxy: { '/api': 'http://127.0.0.1:8000' } },
    base: demo ? './' : '/',
    // Keep the aggregate report separate from the FastAPI build and its local assets.
    define: {
      __SNAPSHOT__: demo ? readFileSync(new URL('../snapshot.json', import.meta.url), 'utf8') : 'null'
    },
    build: { outDir: demo ? '../demo' : '../public', emptyOutDir: true, license: true }
  }
})
