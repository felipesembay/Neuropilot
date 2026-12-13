import { test, expect } from '@playwright/test'
import type { Session } from '../src/catalog'

test('catálogo local, pesquisa, filtros, detalhes e ordenação', async ({ page, request }, info) => {
  const rows: Session[] = await (await request.get('/api/v1/sessions')).json()
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  await page.goto('/')
  const entries = page.locator('tbody tr')
  await expect(entries).toHaveCount(rows.length)
  test.skip(rows.length === 0, 'Acervo local vazio')
  const details = page.getByRole('complementary')
  await expect(details.getByRole('heading', {level: 2})).toBeVisible()
  await page.screenshot({path: info.outputPath('catalogo.png'), fullPage: true})
  const target = rows[0]
  const search = page.getByRole('searchbox')
  await search.fill(target.session_id.toUpperCase())
  await entries.filter({hasText: target.session_id}).getByRole('button').first().click()
  await expect(details.getByRole('heading', {name: target.session_id})).toBeVisible()
  await search.fill('sem resultados /')
  await expect(entries).toHaveCount(0)
  await page.getByText('Limpar busca e filtros').click()
  await page.getByText('Filtros', {exact: true}).click()
  await page.getByLabel('Qualidade técnica').selectOption(target.technical_status)
  await expect(entries).toHaveCount(rows.filter(row => row.technical_status === target.technical_status).length)
  await page.getByRole('button', {name: 'Limpar', exact: true}).click()
  await page.getByRole('button', {name:'Frames', exact: true}).click()
  const maximum = Math.max(...rows.map(r => r.frames ?? 0))
  if (maximum) await expect(entries.first()).toContainText(maximum.toLocaleString('pt-BR'))
  expect(errors).toEqual([])
})
