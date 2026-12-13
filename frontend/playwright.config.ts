import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  use: {
    channel: 'chrome',
    baseURL: 'http://127.0.0.1:8765',
    viewport: { width: 1440, height: 1080 },
    locale: 'pt-BR',
  },
  webServer: {
    command: '../.venv/bin/python -B ../scripts/dataset_explorer.py',
    url: 'http://127.0.0.1:8765',
  },
})
