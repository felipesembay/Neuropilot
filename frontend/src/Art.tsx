const paths = {
  trash: 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7M14 10v7',
  lock: 'M6 10h12v10H6z M8 10V7a4 4 0 0 1 8 0v3 M12 14v2',
  refresh: 'M20 5v6h-6 M4 19v-6h6 M20 11A8 8 0 0 0 5 8 M4 13a8 8 0 0 0 15 3',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0 M15 15l6 6',
  filter: 'M3 7h5m4 0h9M8 5h4v4H8zM3 17h10m4 0h4m-8-2h4v4h-4z',
  layers: 'M2 7l10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
  frames: 'M3 8V3h5m8 0h5v5M3 16v5h5m8 0h5v-5 M7 8h10v8H7z',
  storage: 'M2 14l4-9h12l4 9v5H2z M2 14h20 M16 16.5h.1m2.8 0h.1',
  check: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M8 12l3 3 5-6',
  film: 'M3 4h18v16H3zM7 4v16M17 4v16M3 9h4m10 0h4M3 15h4m10 0h4',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 7v5l3 2',
  down: 'M6 9l6 6 6-6',
  info: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0 M12 11v5m0-9v.5',
  close: 'M6 6l12 12M6 18L18 6',
}
export type IconName = keyof typeof paths
export function Icon({name, size = 18}: {name: IconName, size?: number}) {
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={paths[name]} />
  </svg>
}

export function Brand() {
  return <svg width="37" height="34" viewBox="0 0 38 34" fill="var(--accent)" aria-hidden="true">
    <path d="M1 7 9 3l15 17L30 4h7L27 31h-5L9 16l-5 14H0l6-20Z"/>
    <path opacity=".6" d="M14 4h12l-4 9Z"/>
  </svg>
}

// Ilustração fixa do catálogo. As curvas são decorativas e não representam telemetria.
export function Landscape() {
  return <svg className="terrain" viewBox="0 0 360 120" preserveAspectRatio="none" aria-hidden="true">
    {Array.from({length: 32}, (_, i) => (
      <path key={i} fill="none" stroke="currentColor" strokeWidth=".75" opacity={.1 + i * .012}
        d={`M-30 ${117-i*2} C65 ${18-i*2} 108 ${175-i*2} 200 ${102-i*1.7} S300 ${48-i*3.3} 405 ${112-i*2.2}`} />
    ))}
  </svg>
}
