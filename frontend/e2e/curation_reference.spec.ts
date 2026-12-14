import {expect,test} from '@playwright/test'
import {spawn} from 'node:child_process'
import {once} from 'node:events'

if(process.env.CURATION_REFERENCE==='1')for(const keep of [true,false]){
  test('cópia independente '+(keep?'A manter':'B excluir'),async({page},info)=>{
    test.setTimeout(420000)
    const child=spawn('../.venv/bin/python',['-B','e2e/curation_reference.py'],{stdio:['pipe','pipe','inherit']})
    const end=once(child,'exit')
    try{
      const port=Number(await Promise.race([once(child.stdout,'data').then(([v])=>v.toString().trim()),
        end.then(()=>{throw Error('Cópia indisponível')})]))
      expect(port).toBeGreaterThan(0)
      child.stdout.on('data',s=>console.log(s.toString()))
      const responseErrors:string[]=[]
      page.on('response',r=>{if(r.status()===409)responseErrors.push(r.url())})
      await page.goto('http://127.0.0.1:'+port+'/#replay/20261213-162128')
      const panel=page.locator('.curation')
      const impact=panel.locator('.cur-impact')
      const click=(name:string)=>page.getByRole('button',{name,exact:true}).click()
      await expect(impact).toContainText('3611')
      await page.getByLabel(keep?'Fim':'Início',{exact:true}).fill(keep?'2514':'2515')
      await click(keep?'Manter só a seleção':'Excluir seleção')
      for(const n of [3611,2515,1096])await expect(impact).toContainText(String(n))
      await expect(panel).toContainText('#2515 – 3610')
      await page.locator('.timeline').screenshot({path:info.outputPath('impacto.png')})
      await click('Confirmar edição definitiva')
      const dialog=page.getByRole('dialog')
      await expect(dialog).toContainText('Serão apagados 1096 frames',{timeout:60000})
      await dialog.screenshot({path:info.outputPath('confirmacao.png')})
      await dialog.getByRole('checkbox').check()
      await dialog.getByRole('button',{name:'Apagar e publicar'}).click()
      await expect(panel).toContainText('Elegível · Sim',{timeout:240000})
      await expect(impact).toContainText('2515')
      await expect(panel).toContainText('Todos os frames estão na edição.')
      await page.reload()
      await expect(panel).toContainText('Revisão aprovada',{timeout:30000})
      const canvas=page.locator('canvas')
      await page.getByTitle('Último').click()
      await expect(canvas).toHaveAttribute('data-frame','2514',{timeout:15000})
      await expect(page.locator('.tracks svg')).toHaveCount(5)
      await page.screenshot({path:info.outputPath('publicado.png'),fullPage:true})
      expect(responseErrors).toEqual([])
      child.stdin.end('verify\n')
      expect((await end)[0]).toBe(0)
    }finally{
      if(!child.stdin.writableEnded)child.stdin.end()
      await end
    }
  })
}
