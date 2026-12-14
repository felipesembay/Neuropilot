import {expect,test} from '@playwright/test'

test('fronteira 2516/2517 em prévia somente leitura',async({page,request},info)=>{
  const name='20261213-162128'
  const res=await request.get('/api/v1/sessions/'+name+'/curation')
  test.skip(!res.ok(),'Referência indisponível')
  const state=await res.json()
  test.skip(state.intervals.length>0,'Referência já revisada pelo responsável')
  await page.route('**/curation/*',route=>route.request().url().endsWith('/preview')?route.continue():route.abort())
  await page.goto('/#replay/'+name)
  const input=page.getByLabel('frame_id')
  await input.fill('2517')
  await input.press('Enter')
  await expect(page.locator('canvas')).toHaveAttribute('data-frame','2517',{timeout:15000})
  await expect(page.locator('[data-current]')).toHaveAttribute('data-current','2517')
  await input.blur()
  const preview=page.waitForResponse(r=>r.url().endsWith('/curation/preview'))
  await page.keyboard.press('i')
  await page.getByText('Excluir seleção',{exact:true}).click()
  const summary=await (await preview).json()
  expect(summary.intervals[0]).toMatchObject({first:2517,last:2517,start_ns:'4235189442092',first_pts:'41950880000'})
  expect(summary.excluded).toBe(1)
  await expect(page.locator('.cur-impact')).toContainText('Prévia')
  await page.locator('.timeline').screenshot({path:info.outputPath('fronteira.png')})
  await page.getByText('Desfazer',{exact:true}).click()
  await page.keyboard.press('i')
  await page.getByLabel('Fim seguinte').click()
  await expect(page.getByLabel('Fim',{exact:true})).toHaveValue('2518')
  await page.getByLabel('Motivo').selectOption('')
  await page.getByPlaceholder('Descreva o motivo').pressSequentially('io')
  await expect(page.getByLabel('Fim',{exact:true})).toHaveValue('2518')
  await page.getByPlaceholder('Descreva o motivo').blur()
  await page.keyboard.press('o')
  await expect(page.getByLabel('Fim',{exact:true})).toHaveValue('2517')
  await page.keyboard.press('Escape')
  await expect(page.locator('.cur-band.draft')).toHaveCount(0)
  await expect(page.getByText('Excluir seleção',{exact:true})).toBeDisabled()
})

test('arraste, ajuste, seleção até o fim e confirmação cancelada',async({page,request},info)=>{
  const rows=await (await request.get('/api/v1/sessions')).json()
  const session=rows.find((s:{technical_status:string,frames:number,eligible_for_training:boolean})=>
    s.technical_status==='approved'&&s.frames>20&&!s.eligible_for_training)
  test.skip(!session,'Sem sessão pendente')
  await page.route('**/curation/*',route=>route.request().url().endsWith('/preview')?route.continue():route.abort())
  await page.goto('/#replay/'+session.session_id)
  await page.getByLabel('Tema').selectOption('light')
  await page.getByRole('button',{name:'Seleção',exact:true}).click()
  const tracks=page.locator('.tracks')
  await tracks.scrollIntoViewIfNeeded()
  const box=(await tracks.boundingBox())!
  await page.mouse.move(box.x+box.width*.6,box.y+40)
  await page.mouse.down()
  await page.mouse.move(box.x+box.width*.25,box.y+40,{steps:6})
  await page.mouse.up()
  await expect(page.locator('.cur-band.draft')).toBeVisible()
  const value=async (key:string)=>Number(await page.getByLabel(key,{exact:true}).inputValue())
  expect(await value('Início')).toBeLessThan(await value('Fim'))
  await expect(page.locator('.cur-edit')).toContainText('Seleção')
  await page.locator('.timeline').screenshot({path:info.outputPath('selecao.png')})
  await page.getByRole('button',{name:'Até o final'}).click()
  expect(await value('Fim')).toBe(session.frames-1)
  await page.getByText('Cancelar · Esc').click()
  await page.getByRole('button',{name:'Confirmar edição definitiva'}).click()
  await expect(page.getByRole('dialog')).toContainText('revisei toda a sessão')
  await page.getByRole('dialog').getByText('Cancelar').click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
})

test('confirmação definitiva apaga, publica e reabre sem 409',async({page})=>{
  test.setTimeout(120000)
  const {spawn}=await import('node:child_process')
  const {once}=await import('node:events')
  const child=spawn('../.venv/bin/python',['-B','e2e/curation_fixture.py'],{stdio:['ignore','pipe','inherit']})
  try{
    const port=Number(await Promise.race([once(child.stdout,'data').then(([s])=>s.toString().trim()),
      once(child,'exit').then(()=>{throw Error('Fixture indisponível')})]))
    expect(port).toBeGreaterThan(0)
    await page.goto('http://127.0.0.1:'+port+'/#replay/t1')
    const panel=page.locator('.curation')
    const click=(name:string)=>page.getByRole('button',{name,exact:true}).click()
    const atuais=async()=>Number((await panel.locator('.cur-impact strong').first().textContent()))
    await expect(page.locator('canvas')).toHaveAttribute('data-frame','0',{timeout:15000})
    const total=await atuais()
    // Um segmento inicial curto reprova na validação; o rascunho continua editável.
    await page.getByLabel('Início',{exact:true}).fill('30')
    await page.getByLabel('Fim',{exact:true}).fill('199')
    await click('Excluir seleção')
    await click('Confirmar edição definitiva')
    const refused=page.getByRole('dialog')
    await refused.getByRole('checkbox').check()
    await refused.getByRole('button',{name:'Apagar e publicar'}).click()
    await expect(page.getByRole('status')).toContainText('Nada foi alterado',{timeout:60000})
    await expect(panel.locator('.cur-list')).toContainText('#30 – 199')
    await click('Desfazer')
    await expect(panel.locator('.cur-list')).toContainText('Todos os frames')
    const conflicts:string[]=[]
    page.on('response',r=>{if(r.status()===409)conflicts.push(r.url())})
    await page.getByLabel('Início',{exact:true}).fill('0')
    await page.getByLabel('Fim',{exact:true}).fill('99')
    await click('Excluir seleção')
    await click('Prévia do resultado')
    await expect(page.locator('canvas')).toHaveAttribute('data-frame','100')
    await click('Desfazer')
    await expect(page.getByRole('button',{name:'Prévia do resultado'})).toHaveCount(0)
    await page.getByLabel('Início',{exact:true}).fill('0')
    await page.getByLabel('Fim',{exact:true}).fill('99')
    await click('Excluir seleção')
    await click('Confirmar edição definitiva')
    const dialog=page.getByRole('dialog')
    await expect(dialog).toContainText('Serão apagados 100 frames',{timeout:15000})
    await expect(dialog).toContainText('Economia estimada')
    const apply=dialog.getByRole('button',{name:'Apagar e publicar'})
    await expect(apply).toBeDisabled()
    await dialog.getByRole('button',{name:'Cancelar'}).click()
    expect(await atuais()).toBe(total)
    await click('Confirmar edição definitiva')
    await dialog.getByRole('checkbox').check()
    await apply.click()
    await expect(panel).toContainText('Elegível · Sim',{timeout:60000})
    expect(await atuais()).toBe(total-100)
    await expect(panel).toContainText('Todos os frames estão na edição.')
    await expect(panel).toContainText('Revisão aprovada')
    await expect(page.getByRole('button',{name:'Confirmar edição definitiva'})).toBeDisabled()
    await page.reload()
    await expect(panel).toContainText('Elegível · Sim',{timeout:15000})
    await page.getByTitle('Último').click()
    await expect(page.locator('canvas')).toHaveAttribute('data-frame',String(total-101))
    expect(conflicts).toEqual([])
    // Operação em andamento suspende amostras e reprodução.
    const requests:string[]=[]
    page.on('request',r=>{if(r.url().includes('/replay/samples?'))requests.push(r.url())})
    const held=page.waitForRequest('**/curation/jobs/*')
    await page.route('**/curation/jobs/*',async route=>{
      await new Promise(resolve=>setTimeout(resolve,600))
      await route.continue()
    })
    await panel.getByText('Revalidar',{exact:true}).click()
    await held
    const count=requests.length
    await page.locator('.tracks').hover({position:{x:80,y:25}})
    await page.waitForTimeout(150)
    expect(requests).toHaveLength(count)
    await expect(page.getByText('Reproduzir',{exact:true})).toBeDisabled()
  }finally{
    if(child.exitCode===null&&child.signalCode===null){
      const end=once(child,'exit')
      child.kill('SIGINT')
      await end
    }
  }
})

test('arraste durante a edição ajusta a mesma exclusão e o texto diz que exclui',async({page})=>{
  test.setTimeout(120000)
  const {spawn}=await import('node:child_process')
  const {once}=await import('node:events')
  const child=spawn('../.venv/bin/python',['-B','e2e/curation_fixture.py'],{stdio:['ignore','pipe','inherit']})
  try{
    const port=Number(await Promise.race([once(child.stdout,'data').then(([s])=>s.toString().trim()),
      once(child,'exit').then(()=>{throw Error('Fixture indisponível')})]))
    expect(port).toBeGreaterThan(0)
    await page.goto('http://127.0.0.1:'+port+'/#replay/t1')
    const panel=page.locator('.curation')
    const click=(name:string)=>page.getByRole('button',{name,exact:true}).click()
    const atuais=async()=>Number((await panel.locator('.cur-impact strong').first().textContent()))
    await expect(page.locator('canvas')).toHaveAttribute('data-frame','0',{timeout:15000})
    await page.getByText('Marcar início · I').click()
    await page.getByLabel('Motivo').selectOption('reset')
    await expect(panel).toContainText('Excluir retira esse trecho')
    await page.getByText('Excluir seleção',{exact:true}).click()
    await expect(panel.locator('.cur-list')).toContainText('#0 – 0')
    await page.getByText('Editar',{exact:true}).click()
    const tracks=page.locator('.tracks')
    await tracks.scrollIntoViewIfNeeded()
    const box=(await tracks.boundingBox())!
    await page.mouse.move(box.x+box.width*.5,box.y+40)
    await page.mouse.down()
    await page.mouse.move(box.x+box.width*.8,box.y+40,{steps:6})
    await page.mouse.up()
    await expect(page.getByLabel('Motivo')).toHaveValue('reset')
    await page.getByText('Excluir seleção',{exact:true}).click()
    await expect(panel.locator('.cur-list button').filter({hasText:'Editar'})).toHaveCount(1)
    await expect(panel.locator('.cur-list')).not.toContainText('#0 – 0')
    await click('Confirmar edição definitiva')
    await expect(page.getByRole('dialog')).toContainText('Não há como desfazer',{timeout:15000})
  }finally{
    if(child.exitCode===null&&child.signalCode===null){
      const end=once(child,'exit')
      child.kill('SIGINT')
      await end
    }
  }
})

test('prévia curada, desfazer, restaurar e 409 obsoleto sem repetição',async({page,request})=>{
  const rows=await (await request.get('/api/v1/sessions')).json()
  const session=rows.find((s:any)=>s.technical_status==='approved'&&s.frames>120&&!s.eligible_for_training)
  test.skip(!session,'Requer sessão consultável')
  await page.route('**/curation/*',r=>r.request().url().endsWith('/preview')?r.continue():r.abort())
  await page.goto('/#replay/'+session.session_id)
  const click=(name:string)=>page.getByRole('button',{name,exact:true}).click()
  const canvas=page.locator('canvas')
  await expect(canvas).toHaveAttribute('data-frame','0')
  for(const [a,b] of [[12,29],[45,69]]){
    await page.getByLabel('Início',{exact:true}).fill(String(a))
    await page.getByLabel('Fim',{exact:true}).fill(String(b))
    await click('Excluir seleção')
    await expect(page.locator('.cur-list')).toContainText('#'+a+' – '+b)
  }
  await click('Restaurar todos os frames')
  await expect(page.locator('.cur-list')).toContainText('Todos os frames')
  await click('Desfazer')
  await expect(page.locator('.cur-list button').filter({hasText:'Editar'})).toHaveCount(2)
  await click('Prévia do resultado')
  await expect(canvas).toHaveAttribute('data-frame','0')
  await page.evaluate(()=>{
    ;(window as any).pairs=[]
    const image=document.querySelector('canvas')!
    new MutationObserver(()=>{(window as any).pairs.push([Number(image.dataset.frame),document.querySelector('.replay aside dd')?.textContent])})
      .observe(image,{attributes:true,attributeFilter:['data-frame']})
  })
  await click('Reproduzir')
  await expect.poll(async()=>Number(await canvas.getAttribute('data-frame'))).toBeGreaterThan(70)
  await click('Pausar')
  const pairs:[number,string][]=await page.evaluate(()=>(window as any).pairs)
  expect(pairs.some(([i])=>i>=30&&i<45)).toBe(true)
  for(const [id,command] of pairs){
    expect((id<12||id>=30)&&(id<45||id>=70)).toBe(true)
    if(command!=='—')expect(command).toBe(String(id))
  }
  let conflicts=0
  await page.route('**/replay/samples?**',route=>{
    conflicts++
    return route.fulfill({status:409,headers:{'X-Replay-Conflict':'stale'},json:{detail:'Sessão alterada'}})
  })
  const tracks=page.locator('.tracks')
  await tracks.hover({position:{x:60,y:10}})
  await expect(page.getByText('Atualizar sessão')).toBeVisible()
  await tracks.hover({position:{x:120,y:15}})
  await page.waitForTimeout(250)
  expect(conflicts).toBe(1)
  await expect(page.locator('.sticks circle')).toHaveCount(0)
})

test('manter seleção, restaurar trecho, múltiplos cortes físicos e reprodução pós-edição',async({page})=>{
  test.setTimeout(180000)
  const {spawn}=await import('node:child_process')
  const {once}=await import('node:events')
  const child=spawn('../.venv/bin/python',['-B','e2e/curation_fixture.py'],{stdio:['ignore','pipe','inherit']})
  try{
    const port=Number(await Promise.race([once(child.stdout,'data').then(([s])=>s.toString().trim()),
      once(child,'exit').then(()=>{throw Error('Fixture indisponível')})]))
    expect(port).toBeGreaterThan(0)
    const conflicts:string[]=[]
    page.on('response',r=>{if(r.status()===409)conflicts.push(r.url())})
    await page.goto('http://127.0.0.1:'+port+'/#replay/t1')
    const panel=page.locator('.curation')
    const canvas=page.locator('canvas')
    const click=(name:string)=>page.getByRole('button',{name,exact:true}).click()
    await expect(canvas).toHaveAttribute('data-frame','0',{timeout:15000})
    const total=Number(await panel.locator('.cur-impact strong').first().textContent())
    // Manter só a seleção cria os dois cortes complementares; Restaurar trecho remove apenas um deles.
    await page.getByLabel('Início',{exact:true}).fill('20')
    await page.getByLabel('Fim',{exact:true}).fill(String(total-21))
    await click('Manter só a seleção')
    await expect(panel.locator('.cur-list button').filter({hasText:'Restaurar trecho'})).toHaveCount(2)
    await panel.locator('.cur-list button').filter({hasText:'Restaurar trecho'}).first().click()
    await expect(panel.locator('.cur-list button').filter({hasText:'Restaurar trecho'})).toHaveCount(1)
    // Adicionar segundo corte intermediário para múltiplos cortes físicos.
    await page.getByLabel('Início',{exact:true}).fill('150')
    await page.getByLabel('Fim',{exact:true}).fill('199')
    await click('Excluir seleção')
    await expect(panel.locator('.cur-list button').filter({hasText:'Restaurar trecho'})).toHaveCount(2)
    // Prévia com salto legítimo contabiliza saltos separadamente sem erro imagem-comando.
    await click('Prévia do resultado')
    await page.getByLabel('frame_id',{exact:true}).fill('135')
    await page.getByRole('button',{name:'Ir',exact:true}).click()
    await expect(canvas).toHaveAttribute('data-frame','135',{timeout:10000})
    await click('Reproduzir')
    await page.waitForTimeout(800)
    await click('Pausar')
    await expect(page.locator('.replay .muted')).toContainText('saltos')
    // Confirmação única explicita edição definitiva e revisão semântica.
    await click('Confirmar edição definitiva')
    const dialog=page.getByRole('dialog')
    await expect(dialog).toContainText('apagar definitivamente',{timeout:15000})
    await expect(dialog).toContainText('revisão semântica')
    await expect(dialog).toContainText('validação oficial')
    await dialog.getByRole('checkbox').check()
    await dialog.getByRole('button',{name:'Apagar e publicar'}).click()
    await expect(panel).toContainText('Elegível · Sim',{timeout:90000})
    expect(Number(await panel.locator('.cur-impact strong').first().textContent())).toBe(total-70)
    // Reabertura e reprodução contínua na sessão editada com fronteira de segmento e velocidades.
    await page.reload()
    await expect(panel).toContainText('Revisão aprovada',{timeout:15000})
    await expect(canvas).toHaveAttribute('data-frame','0',{timeout:15000})
    await page.evaluate(()=>{
      ;(window as any).editedPairs=[]
      const image=document.querySelector('canvas')!
      new MutationObserver(()=>{
        const f=Number(image.dataset.frame)
        const dd=document.querySelector('.replay aside dd')?.textContent
        if(f>=0&&dd&&dd!=='—')(window as any).editedPairs.push([f,dd])
      }).observe(image,{attributes:true,attributeFilter:['data-frame']})
    })
    for(const rate of ['0.5','1','2']){
      await page.getByLabel('Velocidade').selectOption(rate)
      await click('Reproduzir')
      await page.waitForTimeout(600)
      const pause=page.getByRole('button',{name:'Pausar',exact:true})
      if(await pause.isVisible())await pause.click()
    }
    const editedPairs:[number,string][]=await page.evaluate(()=>(window as any).editedPairs)
    expect(editedPairs.length).toBeGreaterThan(20)
    for(const [id,command] of editedPairs)expect(command).toBe(String(id))
    expect(conflicts).toEqual([])
  }finally{
    if(child.exitCode===null&&child.signalCode===null){
      const end=once(child,'exit')
      child.kill('SIGINT')
      await end
    }
  }
})
