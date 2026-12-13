import {expect, test} from '@playwright/test'

// Sem page.route: navegador, FastAPI, sistema de arquivos e subprocesso reais.
test.use({baseURL: 'http://127.0.0.1:18766'})

test('lixeira real: descartar, restaurar e excluir', async ({page})=>{
  await page.goto('/')
  const confirm = (name:string) => page.getByRole('dialog').getByRole('button',{name, exact:true}).click()
  const discard = async () => {
    await page.getByRole('button',{name:'Mover para a lixeira temporaria'}).click()
    await confirm('Mover para a lixeira')
    await expect(page.getByText('Nenhuma sessão disponível.')).toBeVisible()
    await page.getByRole('button',{name:'Lixeira', exact:true}).click()
  }
  await discard()
  await page.getByRole('button',{name:'Restaurar'}).click()
  await confirm('Restaurar')
  await expect(page.getByText('Nenhuma sessão disponível.')).toBeVisible()
  await page.getByRole('button',{name:'Catálogo'}).click()
  await discard()
  await page.getByRole('button',{name:'Excluir permanentemente temporaria'}).click()
  await confirm('Excluir permanentemente')
  await expect(page.getByText('Nenhuma sessão disponível.')).toBeVisible()
})

test('gravação real: verificação, subprocesso e cancelamento na contagem', async ({page})=>{
  await page.goto('/')
  await page.getByRole('button',{name:/Nova gravação/}).click()
  const start = page.getByRole('button',{name:'Iniciar gravação'})
  await expect(page.getByText(/^Controle ·/)).toBeVisible()
  await page.locator('.screens button').first().click()
  test.skip(!await start.isEnabled(), 'requer controle físico, monitor X11 e espaço livre')
  await page.getByLabel('Nome da sessão').fill('cancelada')
  await page.getByLabel('Contagem regressiva (s)').fill('300')
  await start.click()
  const panel = page.getByRole('region',{name:'Acompanhamento da gravação'})
  await expect(panel).toContainText('Contagem regressiva',{timeout:30000})
  await panel.getByRole('button',{name:'Cancelar'}).click()
  await expect(panel).toContainText('Gravação cancelada',{timeout:15000})
})

test('servidor antigo é identificado em vez de falhar em silêncio', async ({page})=>{
  await page.route('**/api/v1/recording', route=>route.fulfill({status:404, json:{detail:'Not Found'}}))
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('Reinicie scripts/dataset_explorer.py')
})
