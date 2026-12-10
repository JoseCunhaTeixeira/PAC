import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // The unit tests beside their code; the e2e's (e2e/) run by Playwright.
  test: { include: ['src/**/*.test.ts'], css: true },
})
