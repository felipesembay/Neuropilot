import {expect,test} from '@playwright/test'

test('Analytics global, contribuição, filtros e comparação',async({page,request},info)=>{
  const result=await request.get('/api/v1/analytics/overview')
  expect(result.ok()).toBeTruthy()
  const {sessions,totals,stats}=await result.json()
  test.skip(sessions.length<2,'São necessárias duas sessões com tabelas válidas')
  await page.goto('/#analytics')
  const counters=page.locator('.analytics-counts')
  await expect(counters).toContainText(totals.frames.toLocaleString('pt-BR'))
  await expect(page.locator('.axis-cards svg')).toHaveCount(stats.used?4:0)
  await page.screenshot({path:info.outputPath('analytics.png'),fullPage:true})
  await page.getByText('Selecionar sessões para comparar').click()
  for(const session of sessions.slice(0,2))await page.getByLabel(session.name,{exact:true}).check()
  await expect(page.getByText('2 selecionada(s)')).toBeVisible()
  await page.getByLabel('Ponderação').selectOption('time')
  await expect(page.getByText(/intervalos utilizados/)).toBeVisible({timeout:15000})
  await page.getByLabel('População').selectOption('eligible')
  if(!sessions.slice(0,2).some((s:{eligible:boolean})=>s.eligible))
    await expect(page.getByText('Sem amostras nesta população.')).toBeVisible({timeout:15000})
})

test('timeline em PTS, cursores separados, amostra e imagem',async({page,request},info)=>{
  const catalog=await (await request.get('/api/v1/sessions')).json()
  const session=catalog.find((s:{session_id:string})=>s.session_id==='warehouse')??
    catalog.find((s:{frames:number})=>s.frames>100)
  test.skip(!session,'Sem sessão local para inspeção')
  const name=session.session_id
  const base='/api/v1/sessions/'+name+'/replay'
  const manifest=await (await request.get(base+'/manifest')).json()
  await page.goto('/#replay/'+name)
  const tracks=page.locator('.tracks')
  await expect(tracks.locator('svg')).toHaveCount(5,{timeout:15000})
  const cursor=page.locator('[data-current]')
  await expect(cursor).toHaveAttribute('data-current','0')
  await tracks.scrollIntoViewIfNeeded()
  const box=(await tracks.boundingBox())!
  const position={x:Math.round(box.width*.61),y:12}
  await tracks.hover({position})
  await expect(page.getByRole('tooltip')).toHaveAttribute('data-capture',/^\d+$/)
  const tip=await page.getByRole('tooltip').textContent()
  const id=Number(tip!.match(/Frame (\d+)/)![1])
  const {rows:[row]}=await (await request.get(base+'/samples?revision='+manifest.revision+'&start='+id+'&limit=1')).json()
  expect(tip).toContain(row.capture_ns)
  expect(tip).toContain(row.pts_ns)
  await expect(cursor).toHaveAttribute('data-current','0')
  await tracks.click({position})
  await expect(cursor).toHaveAttribute('data-current',String(id))
  await expect(page.locator('canvas')).toHaveAttribute('data-frame',String(id))
  if(row.valid)await expect(page.locator('.sticks b').first()).toHaveAttribute('title',String(row.throttle))
  await page.screenshot({path:info.outputPath('timeline.png'),fullPage:true})
  await page.getByRole('button',{name:'+',exact:true}).click()
  await expect(tracks.locator('svg')).toHaveCount(5)
  await expect(cursor).toHaveAttribute('data-current',String(id))
  await page.getByText('Ajustar tudo').click()
  await page.getByText('Reproduzir',{exact:true}).click()
  await expect(page.getByText('Pausar',{exact:true})).toBeVisible()
  await expect.poll(()=>page.evaluate(()=>{
    const image=document.querySelector('canvas')?.dataset.frame
    return image===document.querySelector<HTMLElement>('[data-current]')?.dataset.current?Number(image):-1
  })).toBeGreaterThan(id)
})

test('janela móvel, tema e memória do heap',async({page,request})=>{
  const sessions=await (await request.get('/api/v1/sessions')).json()
  const candidate=sessions.filter((r:{frames:number})=>r.frames>100).sort((a:{frames:number},b:{frames:number})=>b.frames-a.frames)[0]
  test.skip(!candidate,'Sem sessão para inspeção')
  const devtools=await page.context().newCDPSession(page)
  async function heap(){
    await devtools.send('HeapProfiler.collectGarbage')
    return Math.round((await devtools.send('Runtime.getHeapUsage')).usedSize/1048576*10)/10
  }
  await page.goto('/')
  await expect(page.locator('tbody tr').first()).toBeVisible()
  const baseline=await heap()
  await page.setViewportSize({width:600,height:900})
  await page.getByLabel('Tema').selectOption('light')
  await page.goto('/#analytics')
  await expect(page.locator('.analytics-counts')).toBeVisible({timeout:15000})
  expect(await page.evaluate(()=>document.body.scrollWidth)).toBeLessThanOrEqual(600)
  const analytics=await heap()
  const started=Date.now()
  await page.goto('/#replay/'+candidate.session_id)
  await expect(page.locator('.tracks svg')).toHaveCount(5,{timeout:15000})
  console.log('Abertura com Replay (ms)',Date.now()-started)
  expect(await page.evaluate(()=>document.body.scrollWidth)).toBeLessThanOrEqual(600)
  const sizes=[await heap()]
  for(let n=0;n<3;n++){
    await page.getByRole('button',{name:'+',exact:true}).click()
    await expect(page.locator('.tracks svg')).toHaveCount(5)
    sizes.push(await heap())
  }
  console.log('Heap JS MiB', {baseline,analytics,replay:sizes})
  expect(Math.max(analytics,...sizes)-baseline).toBeLessThan(256)
})

test('limite inválido explica o intervalo aceito, sem culpar o acervo',async({page})=>{
  await page.goto('/#analytics')
  await page.getByLabel('Centro ± %').fill('30')
  await expect(page.getByRole('alert')).toContainText('Centro aceita de 0 a 25%',{timeout:15000})
})
