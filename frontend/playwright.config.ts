import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',
  use: {
    channel: 'chrome',
    baseURL: 'http://127.0.0.1:18765',
    viewport: { width: 1440, height: 1080 },
    locale: 'pt-BR',
  },
  webServer: [{
    command: '../.venv/bin/python -B e2e/catalog_fixture.py',
    timeout: 150000,
    url: 'http://127.0.0.1:18765',
  }, {
    command: '../.venv/bin/python -B e2e/serve_temp.py 18766',
    url: 'http://127.0.0.1:18766',
  }],
})
