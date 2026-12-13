import {expect, test} from '@playwright/test'

test('temas persistem e sistema acompanha o navegador', async ({page}, info)=>{
  await page.goto('/')
  const theme = page.getByLabel('Tema')
  const background = () => page.locator('html').evaluate(el=>getComputedStyle(el).backgroundColor)
  const dark = await background()
  await theme.selectOption('light')
  await expect.poll(background).not.toBe(dark)
  const light = await background()
  await page.reload()
  await expect(theme).toHaveValue('light')
  await expect.poll(background).toBe(light)
  await expect(page.locator('tbody tr').first()).toBeVisible()
  await page.screenshot({path:info.outputPath('light.png'),fullPage:true})
  await theme.selectOption('system')
  await page.emulateMedia({colorScheme:'dark'})
  await expect.poll(background).toBe(dark)
  await page.emulateMedia({colorScheme:'light'})
  await expect.poll(background).toBe(light)
  await theme.selectOption('dark')
  await expect.poll(background).toBe(dark)
})

const frame = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180"><rect width="320" height="180" fill="teal"/></svg>'

test('seleção, contagem e atualização durante gravação simulada', async ({page}, info)=>{
  let status:Record<string,unknown> = {state:'idle',active:false}
  let submitted = {}
  let catalogs = 0
  await page.route('**/api/v1/sessions', route=>{catalogs++; return route.continue()})
  await page.route('**/api/v1/recording**', route=>{
    const request = route.request()
    const path = request.url().split('/').pop()
    if (path==='options') return route.fulfill({json:{
      monitors:['DP-1','DP-2'].map((name,i)=>({id:name,name,width:1920,height:1080,x:1920*i,y:0,image:frame})),
      controller:'Controle de teste', name:'temporaria', free:30*2**30, minimum:10, stop:5, rate:350,
      snapshot_hz:120,video:{encoder:'h264_nvenc',target_fps:60,preset:'p2',cq:21,tune:'ll'},
    }})
    if (path==='start') {
      submitted = request.postDataJSON()
      status = {active:true,job:'test',name:'temporaria',state:'countdown',remaining:5,free:30*2**30,
        duration:null,monitor:'DP-2',fps:60,size:0,reasons:[]}
    }
    if (path==='stop') status = {...status,active:false,state:'completed',technical:'approved',
      reasons:['semantic_review_pending']}
    return route.fulfill({json:status})
  })
  await page.goto('/')
  await page.getByRole('button',{name:/Nova gravação/}).click()
  await expect(page.getByRole('button',{name:'Iniciar gravação'})).toBeDisabled()
  await page.getByRole('button',{name:/DP-2/}).click()
  const options = page.getByRole('combobox',{name:'Duração'}).locator('option')
  await expect(options).toHaveText(['1 minuto','2 minutos','5 minutos','10 minutos',
    'Personalizada (segundos)','Livre — até parar'])
  for (const theme of ['dark','light']) {
    await page.locator('html').evaluate((el,t)=>el.dataset.theme=t, theme)
    for (const width of [1440, 600]) {
      await page.setViewportSize({width,height:1080})
      // Cada filho fica dentro do card; cards e blocos do formulário não se sobrepõem.
      expect(await page.getByRole('dialog').evaluate(dialog=>{
        const box = (e:Element)=>e.getBoundingClientRect()
        const overlap = (list:Element[])=>list.some((a,i)=>list.slice(i+1).some(b=>{
          const [p,q] = [box(a),box(b)]
          return p.left<q.right-1 && q.left<p.right-1 && p.top<q.bottom-1 && q.top<p.bottom-1
        }))
        const cards = [...dialog.querySelectorAll('.screens button')]
        return {
          outside: cards.some(c=>[...c.children].some(e=>{
            const [p,q] = [box(e),box(c)]
            return p.top<q.top-1 || p.bottom>q.bottom+1 || p.left<q.left-1 || p.right>q.right+1
          })),
          cards: overlap(cards),
          blocks: overlap([...dialog.querySelector('form')!.children]),
          horizontal: dialog.scrollWidth>dialog.clientWidth,
          columns: new Set(cards.map(c=>Math.round(box(c).top))).size,
          ratio: Math.round(100*box(cards[0].querySelector('img')!).width/box(cards[0].querySelector('img')!).height),
          width: Math.round(box(dialog).width),
        }
      })).toEqual({outside:false,cards:false,blocks:false,horizontal:false,
        columns:width>900?1:2,ratio:178,width:width>900?900:566})
      await page.screenshot({path:info.outputPath(`modal-${theme}-${width}.png`)})
    }
  }
  await page.setViewportSize({width:1440,height:1080})
  await page.getByLabel('Duração').selectOption('free')
  await page.getByRole('button',{name:'Iniciar gravação'}).click()
  const panel = page.getByRole('region',{name:'Acompanhamento da gravação'})
  await expect(panel).toContainText('Contagem regressiva')
  expect(submitted).toEqual({name:'temporaria',monitor:'DP-2',duration:null,countdown:5})
  status = {...status,state:'recording',elapsed:277,size:1.12e9}
  await page.reload()
  await expect(panel).toContainText('Gravação em andamento')
  await expect(panel).toContainText('00:04:37')
  await expect(panel).toContainText('1,12 GB')
  await panel.screenshot({path:info.outputPath('painel.png')})
  await expect(page.getByRole('button',{name:/Nova gravação/})).toBeDisabled()
  await expect.poll(()=>catalogs).toBe(2)
  await panel.getByRole('button',{name:'Parar gravação'}).click()
  await expect(panel).toContainText('Gravação concluída')
  await expect(panel).toContainText('Revisão semântica pendente')
  await expect.poll(()=>catalogs).toBe(3)
})

test('descarte exige confirmação e permite cancelar', async ({page})=>{
  const sample = {session_id:'temporaria',session_status:'completed',frames:23,storage_bytes:12000,
    eligible_frames:0,eligible_for_training:false,technical_status:'approved',semantic_review:'pending',
    rejection_reasons:[],duration_s:1}
  await page.route('**/api/v1/sessions**',route=>route.fulfill({json:route.request().url().endsWith('sessions')?[sample]:sample}))
  let confirmed = false
  await page.route('**/api/v1/management/**',route=>{
    if (route.request().url().endsWith('confirm')) confirmed=true
    return route.fulfill({json:{name:'temporaria',action:'discard',frames:23,storage_bytes:12000,token:'mock'}})
  })
  await page.goto('/')
  await page.getByRole('button',{name:'Mover para a lixeira temporaria'}).click()
  const dialog = page.getByRole('dialog')
  await expect(dialog).toContainText('23 frames')
  await expect(dialog).toContainText('12.000 bytes')
  await dialog.getByText('Cancelar').click()
  await expect(dialog).toBeHidden()
  expect(confirmed).toBe(false)
})
