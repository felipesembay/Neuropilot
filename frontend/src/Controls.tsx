import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Icon } from './Art'
import { count, labels, size, type Session } from './catalog'

// O backend não recarrega código: após atualizar o projeto, a interface nova pode falar com o processo antigo.
export const STALE = 'Servidor do Explorer desatualizado. Reinicie scripts/dataset_explorer.py e recarregue a página.'

export async function api<T>(path: string, body?: object): Promise<T> {
  const options: RequestInit = {cache:'no-store'}
  if (body) {
    const {token} = await api<{token:string}>('csrf')
    options.method = 'POST'
    options.headers = {'Content-Type':'application/json','X-CSRF-Token':token}
    options.body = JSON.stringify(body)
  }
  const response = await fetch('/api/v1/' + path, options)
  const data = await response.json()
  // Rotas da API nunca respondem estes textos padrão: a rota não existe no processo em execução.
  if (data.detail === 'Not Found' || data.detail === 'Method Not Allowed') throw Error(STALE)
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Confira os parâmetros informados.')
  return data
}

export function Theme() {
  const [theme, set] = useState(() => localStorage.getItem('theme') || 'dark')
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('theme', theme)
  }, [theme])
  return <select className="ml-auto" aria-label="Tema" value={theme} onChange={e => set(e.target.value)}>
    <option value="dark">Escuro</option><option value="light">Claro</option><option value="system">Sistema</option>
  </select>
}

export function Dialog({title, close, children, busy=false, wide=false}: {
  title:string, close:()=>void, children:ReactNode, busy?:boolean, wide?:boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => { ref.current?.showModal() }, [])
  return <dialog ref={ref} className={wide ? 'wide':undefined} aria-label={title} onCancel={e=>{e.preventDefault(); if (!busy) close()}}>
    <div className="flex items-center justify-between"><h2>{title}</h2>
      <button type="button" aria-label="Fechar" disabled={busy} onClick={close}><Icon name="close"/></button>
    </div>
    {children}
  </dialog>
}

const actions = {discard:'Mover para a lixeira', restore:'Restaurar', purge:'Excluir permanentemente'}
type Action = keyof typeof actions
interface Preview {action:Action, name:string, token:string, frames:number|null, storage_bytes:number}

export function SessionActions({row, trash, update}: {row:Session, trash:boolean, update:()=>void}) {
  const [action, set] = useState<Action>()
  const [preview, show] = useState<Preview>()
  const [error, fail] = useState('')
  const [busy, wait] = useState(false)
  const disabled = !['completed','interrupted','rejected','failed'].includes(row.session_status)
  async function prepare(action:Action) {
    set(action); show(undefined); fail(''); wait(true)
    try { show(await api<Preview>('management/preview',{action, name:row.session_id})) }
    catch(e) { fail((e as Error).message) }
    finally { wait(false) }
  }
  async function confirm() {
    if (!preview) return
    wait(true)
    const {name,token,action} = preview
    try { await api('management/confirm',{name,token,action}); set(undefined); update() }
    catch(e) { fail((e as Error).message); show(undefined) }
    finally { wait(false) }
  }
  return <td onClick={e=>e.stopPropagation()}>
    {trash && <button disabled={disabled} className="mr-3" onClick={()=>prepare('restore')}>Restaurar</button>}
    <button className="bin" disabled={disabled} aria-label={(trash ? actions.purge : actions.discard)+' '+row.session_id}
      title={disabled ? 'Sessão em andamento ou incompleta' : trash ? actions.purge : actions.discard}
      onClick={()=>prepare(trash ? 'purge':'discard')}><Icon name="trash" size={17}/></button>
    {action && <Dialog title={actions[action]} busy={busy} close={()=>set(undefined)}>
      {preview && <>
        <strong>{preview.name}</strong>
        <p>{count(preview.frames)} frames · {size(preview.storage_bytes)} ({count(preview.storage_bytes)} bytes)</p>
        <p>{action==='purge' ? 'Todos os arquivos serão apagados. Esta ação é irreversível.' :
          action==='discard' ? 'A sessão completa poderá ser restaurada pela lixeira.' : 'A sessão voltará ao catálogo ativo.'}</p>
      </>}
      {error && <p role="alert">{error}</p>}
      <div className="buttons">
        <button disabled={busy} onClick={()=>set(undefined)}>Cancelar</button>
        {preview && <button className={action==='purge'?'danger':'primary'} disabled={busy} onClick={confirm}>
          {actions[action]}</button>}
      </div>
    </Dialog>}
  </td>
}
