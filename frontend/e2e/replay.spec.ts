import {test,expect} from '@playwright/test'
import {readFileSync} from 'node:fs'

const sessions=['demo_002_freestyle','demo_001_warehouse','i5_e_interrupt']
test('replay, Range, passos e cobertura',async({page,request},info)=>{
  const name=sessions[0]
  const base='/api/v1/sessions/'+name+'/replay'
  const manifest=await request.get(base+'/manifest')
  test.skip(manifest.status()===404,'Demonstração local ausente')
  const {revision}=await manifest.json()
  const range=await request.get(base+'/video?revision='+revision,{headers:{Range:'bytes=20-29'}})
  expect(range.status()).toBe(206)
  expect((await range.body()).length).toBe(10)
  page.on('pageerror',e=>console.log(e))
  await page.goto('/#replay/'+name)
  const frame=page.locator('canvas')
  await expect(frame).toHaveAttribute('data-frame','0')
  await page.keyboard.press('ArrowRight')
  await expect(frame).toHaveAttribute('data-frame','1')
  await page.screenshot({path:info.outputPath('replay.png')})
  await page.getByText('Reproduzir',{exact:true}).click()
  await expect(page.locator('.replay .muted')).toContainText('associados')
  await page.waitForTimeout(2000)
  await page.getByText('Pausar',{exact:true}).click()
  console.log(await page.locator('.replay .muted').textContent())
  expect(Number(await frame.getAttribute('data-frame'))).toBeGreaterThan(10)
})

for(const name of sessions)test('100 imagens '+name,async({page})=>{
  const root=process.env.REPLAY_REFERENCE
  test.skip(!root,'Requer referência independente')
  test.setTimeout(240000)
  const rows=JSON.parse(readFileSync(root+'/'+name+'.json','utf8'))
  await page.goto('/#replay/'+name)
  await expect(page.locator('canvas')).toHaveAttribute('data-frame','0')
  const times=[]
  for(const row of rows){
    const start=Date.now()
    await page.getByLabel('frame_id',{exact:true}).fill(String(row.frame_id))
    await page.getByRole('button',{name:'Ir',exact:true}).click()
    const frame=page.locator('canvas')
    await expect(frame).toHaveAttribute('data-frame',String(row.frame_id))
    times.push(Date.now()-start)
    const digest=await frame.evaluate(async (el:HTMLCanvasElement)=>{
      const rgba=el.getContext('2d')!.getImageData(0,0,el.width,el.height).data
      const rgb=new Uint8Array(el.width*el.height*3)
      for(let i=0,j=0;i<rgba.length;i+=4){rgb[j++]=rgba[i];rgb[j++]=rgba[i+1];rgb[j++]=rgba[i+2]}
      return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',rgb)),x=>x.toString(16).padStart(2,'0')).join('')
    })
    expect(digest).toBe(row.digest)
    const values=await page.locator('.sticks b').evaluateAll(es=>es.map(e=>Number(e.title)))
    expect(values).toEqual([row.throttle,row.yaw,row.pitch,row.roll].map(x=>x===0?0:x))
    for(const k of ['pts_ns','action_id'])expect(await page.locator('dl>div').filter({hasText:k}).locator('dd').textContent()).toBe(String(row[k]))
  }
  console.log(name,rows.length,'p95 ms',times.sort((a,b)=>a-b)[94])
})

for(const name of sessions)test('cobertura integral '+name,async({page})=>{
  test.skip(!process.env.REPLAY_FULL,'Medição integral sob demanda')
  test.setTimeout(380000)
  await page.goto('/#replay/'+name)
  await expect(page.locator('canvas')).toHaveAttribute('data-frame','0')
  await page.getByText('Reproduzir',{exact:true}).click()
  await expect(page.getByText('Pausar',{exact:true})).toBeVisible()
  await expect(page.getByText('Reproduzir',{exact:true})).toBeVisible({timeout:365000})
  console.log(name,await page.locator('.replay .muted').textContent(),await page.locator('.replay section small').allTextContents())
})

test('gerações obsoletas, navegação e troca de sessão',async({page,request})=>{
  const rows=await (await request.get('/api/v1/sessions')).json()
  test.skip(!sessions.every(s=>rows.some((r:{session_id:string})=>r.session_id===s)),'Acervo mudou')
  let release!:()=>void
  const wait=new Promise<void>(resolve=>{release=resolve})
  await page.route('**/frames/1/image?**',async route=>{
    await wait
    await route.abort().catch(()=>{})
  })
  await page.goto('/#replay/'+sessions[0])
  const frame=page.locator('canvas')
  await expect(frame).toHaveAttribute('data-frame','0')
  await page.keyboard.press('ArrowRight')
  await expect(page.locator('.sticks circle')).toHaveCount(0)
  await page.keyboard.press('ArrowRight')
  await expect(frame).toHaveAttribute('data-frame','2')
  await page.keyboard.press('ArrowLeft')
  await page.goto('/#replay/'+sessions[2])
  release()
  await expect(page.locator('h1')).toHaveText(sessions[2])
  await expect(frame).toHaveAttribute('data-frame','0')
  await page.keyboard.press('End')
  await expect(frame).toHaveAttribute('data-frame',String(rows.find((r:{session_id:string})=>r.session_id===sessions[2]).frames-1))
  await page.keyboard.press('Home')
  await expect(frame).toHaveAttribute('data-frame','0')
})

test('PTS apresentado, comandos, velocidade e retomada após seek',async({page,request})=>{
  const name='demo_001_warehouse'
  const base='/api/v1/sessions/'+name+'/replay'
  const response=await request.get(base+'/manifest')
  test.skip(response.status()===404,'Demonstração local ausente')
  const {revision}=await response.json()
  const {rows}=await (await request.get(base+'/samples?limit=2048&revision='+revision)).json()
  await page.addInitScript(()=>{
    const video=HTMLVideoElement.prototype
    const original=video.requestVideoFrameCallback
    const seen:unknown[]=[]
    Object.assign(window,{seen})
    video.requestVideoFrameCallback=function(cb) {
      return original.call(this,(now,metadata)=>{
        const t=performance.now()
        cb(now,metadata)
        const elapsed=performance.now()-t
        const frame=document.querySelector('canvas')
        const values=Array.from(document.querySelectorAll<HTMLElement>('.sticks b'),e=>e.title)
        seen.push({id:Number(frame?.dataset.frame),time:metadata.mediaTime,values,elapsed})
      })
    }
  })
  const before=Date.now()
  await page.goto('/#replay/'+name)
  const frame=page.locator('canvas')
  await expect(frame).toHaveAttribute('data-frame','0')
  const initial=Date.now()-before
  for(const [i,rate] of ['0.25','0.5','1','1.5','2'].entries()){
    const target=i*300+10
    await page.getByLabel('frame_id',{exact:true}).fill(String(target))
    await page.getByRole('button',{name:'Ir',exact:true}).click()
    await expect(frame).toHaveAttribute('data-frame',String(target))
    await page.getByLabel('Velocidade').selectOption(rate)
    await page.getByText('Reproduzir',{exact:true}).click()
    await page.waitForTimeout(1300)
    await page.getByText('Pausar',{exact:true}).click()
    expect(Number(await frame.getAttribute('data-frame'))).toBeGreaterThan(target)
  }
  const seen=await page.evaluate(()=>(window as any).seen) as {id:number,time:number,values:string[],elapsed:number}[]
  expect(seen.length).toBeGreaterThan(100)
  for(const item of seen){
    const row=rows[item.id]
    expect(Math.abs(item.time*1e9-Number(row.pts_ns))).toBeLessThanOrEqual(1000)
    expect(item.values).toEqual([row.throttle,row.yaw,row.pitch,row.roll].map(String))
    expect(BigInt(row.action_ns)<=BigInt(row.capture_ns)).toBeTruthy()
  }
  console.log('Abertura ms',initial,'callbacks',seen.length,'P95 ms',seen.map(s=>s.elapsed).sort((a,b)=>a-b)[Math.ceil(.95*seen.length)-1])
})

test('comandos seguem o frame desenhado mesmo com mediaTime atrasado',async({page,request})=>{
  const name='demo_002_freestyle'
  const base='/api/v1/sessions/'+name+'/replay'
  const response=await request.get(base+'/manifest')
  test.skip(response.status()===404,'Demonstração local ausente')
  const {revision}=await response.json()
  const {rows}=await (await request.get(base+'/samples?limit=2048&revision='+revision)).json()
  await page.addInitScript(()=>{
    const video=HTMLVideoElement.prototype
    const original=video.requestVideoFrameCallback
    const seen:unknown[]=[]
    Object.assign(window,{seen})
    let drawn:number|null=null
    const context=CanvasRenderingContext2D.prototype
    const draw=context.drawImage as (...a:unknown[])=>void
    context.drawImage=function(this:CanvasRenderingContext2D,...a:unknown[]){
      drawn=a[0] instanceof VideoFrame?a[0].timestamp:null
      draw.apply(this,a)
    } as typeof context.drawImage
    video.requestVideoFrameCallback=function(cb) {
      return original.call(this,(now,m)=>{
        drawn=null
        cb(now,{...m,presentedFrames:m.presentedFrames,mediaTime:Math.max(0,m.mediaTime-.1)})
        seen.push({id:Number(document.querySelector('canvas')!.dataset.frame),us:drawn})
      })
    }
  })
  await page.goto('/#replay/'+name)
  await expect(page.locator('canvas')).toHaveAttribute('data-frame','0')
  await page.getByText('Reproduzir',{exact:true}).click()
  await expect.poll(()=>page.evaluate(()=>(window as any).seen.length),{timeout:15000}).toBeGreaterThan(30)
  await page.getByText('Pausar',{exact:true}).click()
  const seen=await page.evaluate(()=>(window as any).seen) as {id:number,us:number}[]
  for(const item of seen){
    expect(item.us).not.toBeNull()
    expect(Math.abs(item.us*1000-Number(rows[item.id].pts_ns))).toBeLessThanOrEqual(1000)
  }
})

test('falha transitória de amostras não fica em cache',async({page,request})=>{
  const name='demo_002_freestyle'
  test.skip((await request.get('/api/v1/sessions/'+name+'/replay/manifest')).status()===404,'Demonstração local ausente')
  let failures=1
  await page.route('**/replay/samples?**',route=>
    failures-->0?route.fulfill({status:409,json:{detail:'falha'}}):route.continue())
  await page.goto('/#replay/'+name)
  const frame=page.locator('canvas')
  await expect(frame).toHaveAttribute('data-frame','0')
  await expect(page.locator('.sticks circle')).toHaveCount(0)
  await page.keyboard.press('ArrowRight')
  await expect(frame).toHaveAttribute('data-frame','1')
  await expect(page.locator('.sticks circle')).toHaveCount(2)
})
