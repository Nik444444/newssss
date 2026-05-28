import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'

const ASSETS = [
  { id: 'ALL', label: 'ALL', flag: '🌐', color: '#e2e8f0' },
  { id: 'NQ', label: 'NQ100', flag: '🇺🇸', color: '#38bdf8' },
  { id: 'EUR', label: 'EUR/USD', flag: '🇪🇺', color: '#4ade80' },
  { id: 'GBP', label: 'GBP/USD', flag: '🇬🇧', color: '#fb923c' },
  { id: 'JPY', label: 'USD/JPY', flag: '🇯🇵', color: '#f472b6' },
  { id: 'GOLD', label: 'XAU/USD', flag: '🥇', color: '#fbbf24' },
  { id: 'OIL', label: 'WTI Oil', flag: '🛢️', color: '#f87171' },
]

const SIG = {
  LONG: { color: '#4ade80', bg: 'rgba(74,222,128,0.08)', label: 'LONG ▲' },
  SHORT: { color: '#f87171', bg: 'rgba(248,113,113,0.08)', label: 'SHORT ▼' },
  WAIT: { color: '#fbbf24', bg: 'rgba(251,191,36,0.08)', label: 'WAIT' },
  AVOID: { color: '#c084fc', bg: 'rgba(192,132,252,0.08)', label: 'AVOID' },
}

const TYPE_ICONS = {
  MACRO: '📊', POLITICAL: '🏛️', CENTRAL_BANK: '🏦', CORPORATE: '🏢', GEOPOLITICAL: '🌍', RISK_ON: '🟢', RISK_OFF: '🔴',
}

const SESSIONS = [
  { id: 'asia', name: 'Азия', flag: '🔴', hours: '00:00–09:00', color: '#f87171' },
  { id: 'frankfurt', name: 'Франкфурт', flag: '🇩🇪', hours: '09:00–10:00', color: '#c084fc' },
  { id: 'london', name: 'Лондон', flag: '🇬🇧', hours: '10:00–15:00', color: '#38bdf8' },
  { id: 'ny', name: 'Нью-Йорк', flag: '🇺🇸', hours: '15:30–22:00', color: '#4ade80' },
]

function makePrompt(assetLabel) {
  return `You are a senior institutional macro trader and analyst. Generate exactly 8 realistic financial market news items for ${assetLabel} traders. Context: current liquid trading session, post-tariff environment, Fed holding rates, active geopolitical tensions.

RETURN ONLY A JSON ARRAY. No explanation. No markdown. First char [ last char ].

Each object: {"title":"specific headline with numbers and names","summary":"2 factual sentences","source":"Reuters or Bloomberg or FT or WSJ or CNBC","time":"X min ago","signal":"LONG or SHORT or WAIT or AVOID","type":"MACRO or POLITICAL or CENTRAL_BANK or CORPORATE or GEOPOLITICAL or RISK_ON or RISK_OFF","strength":3,"confidence":72,"urgency":"HIGH or MEDIUM or LOW","timeframe":"0-15min or 15-60min or 1-4h or multi-day","reasoning":"Two Russian sentences explaining causal impact on ${assetLabel}.","bull":21450,"bear":20800,"risk":"One Russian risk sentence.","tickers":["NVDA"],"sentiment":65}

Mix LONG, SHORT and WAIT. bull/bear can be null. sentiment -100..100.`
}

function makeManualPrompt(assetLabel) {
  return `Analyze a single news headline for ${assetLabel} traders. Return ONLY a JSON object. Fields: title, summary, source ("Manual"), time ("сейчас"), signal (LONG/SHORT/WAIT/AVOID), type, strength (1-5), confidence (20-90), urgency (HIGH/MEDIUM/LOW), timeframe, reasoning (Russian 2 sentences), bull (number or null), bear (number or null), risk (Russian 1 sentence), tickers (array), sentiment (-100 to 100).`
}

function makeSessionPrompt(assetLabel) {
  return `You are a professional ICT/session analyst. Create a session analysis for ${assetLabel} like an institutional dashboard. Return ONLY a JSON array with exactly 4 objects for sessions: Asia, Frankfurt, London, New York.

Each object fields:
{"session":"Asia","hours":"00:00-09:00","current":false,"direction":{"short":60,"long":40},"expectedShort":"04:05-08:55","expectedLong":"00:00-05:30","hodLod":{"hod":70,"lod":-5},"extensions":{"median":0.22,"average":0.26,"current":70,"typicalNow":30,"min":0.11,"max":0.69},"breakouts":{"prevHod":-5,"prevLod":30,"asiaHigh":30,"asiaLow":-5},"pivot":{"first":"ASIA","second":"NY","probability":45,"type":"Classic Rally","typeProbability":35},"bias":"SHORT","summary":"Russian short session reading with what to watch next."}

Use realistic percentages. Direction probabilities must total 100. Current session can be true for one session. JSON only.`
}

function extractJSON(raw) {
  if (!raw) return null
  try { return JSON.parse(raw) } catch {}
  const stripped = raw.replace(/^```(?:json)?\s*/m, '').replace(/\s*```$/m, '').trim()
  try { return JSON.parse(stripped) } catch {}
  const ai = raw.indexOf('['), bi = raw.lastIndexOf(']')
  if (ai !== -1 && bi > ai) { try { return JSON.parse(raw.slice(ai, bi + 1)) } catch {} }
  const ao = raw.indexOf('{'), bo = raw.lastIndexOf('}')
  if (ao !== -1 && bo > ao) { try { return JSON.parse(raw.slice(ao, bo + 1)) } catch {} }
  return null
}

async function callAI(systemPrompt, userMsg) {
  const groqKey = import.meta.env.VITE_GROQ_API_KEY
  const geminiKey = import.meta.env.VITE_GEMINI_API_KEY

  if (groqKey) {
    const res = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${groqKey}` },
      body: JSON.stringify({
        model: 'llama-3.3-70b-versatile',
        temperature: 0.7,
        max_tokens: 4000,
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userMsg },
        ],
      }),
    })
    const d = await res.json()
    if (d.error) throw new Error(`Groq API: ${d.error.message}`)
    const text = d.choices?.[0]?.message?.content
    if (!text) throw new Error('Пустой ответ от Groq')
    return text.trim()
  }

  if (geminiKey) {
    const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=${geminiKey}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents: [{ parts: [{ text: userMsg }] }],
        generationConfig: { temperature: 0.7, maxOutputTokens: 4000 },
      }),
    })
    const d = await res.json()
    if (d.error) throw new Error(`Gemini API: ${d.error.message}`)
    const text = d.candidates?.[0]?.content?.parts?.[0]?.text
    if (!text) throw new Error('Пустой ответ от Gemini')
    return text.trim()
  }

  throw new Error('Добавь VITE_GROQ_API_KEY в .env.local или в переменные окружения Vercel')
}

function mkId() {
  return crypto?.randomUUID?.() || Math.random().toString(36).slice(2)
}

const Countdown = memo(function Countdown({ loading, resetKey }) {
  const [seconds, setSeconds] = useState(60)
  useEffect(() => setSeconds(60), [resetKey])
  useEffect(() => {
    const id = setInterval(() => setSeconds(s => (s > 0 ? s - 1 : 60)), 1000)
    return () => clearInterval(id)
  }, [])
  if (loading) return <><span className="live-dot warn" /><span className="status warn-text">АНАЛИЗ...</span></>
  return <><span className="live-dot" /><span className="status">LIVE · {seconds}s</span></>
})

const SentBar = memo(function SentBar({ val }) {
  const v = Math.max(-100, Math.min(100, val || 0))
  const col = v > 20 ? '#4ade80' : v < -20 ? '#f87171' : '#fbbf24'
  const w = Math.abs(v) / 2
  return <div className="sent-bar"><span className="sent-mid" /><span className="sent-fill" style={{ left: v >= 0 ? '50%' : `${50 - w}%`, width: `${w}%`, background: col }} /></div>
})

const Dots = memo(function Dots({ val, color }) {
  return <div className="dots">{[1, 2, 3, 4, 5].map(i => <span key={i} className="dot" style={{ background: i <= (val || 1) ? color : 'rgba(255,255,255,0.07)' }} />)}</div>
})

const Card = memo(function Card({ item, isNew }) {
  const [open, setOpen] = useState(false)
  const sig = SIG[item.signal] || SIG.WAIT
  const icon = TYPE_ICONS[item.type] || '📰'
  return (
    <article className={`card ${open ? 'open' : ''} ${isNew ? 'new' : ''}`} style={{ borderLeftColor: sig.color }} onClick={() => setOpen(o => !o)}>
      <div className="card-top">
        <div className="card-left">
          <div className="card-badges">
            <span className="badge-sig" style={{ background: sig.bg, color: sig.color, borderColor: `${sig.color}44` }}>{sig.label}</span>
            <span className="badge-type">{icon} {(item.type || '').replace('_', ' ')}</span>
            {item.urgency === 'HIGH' && <span className="badge-high">⚡HIGH</span>}
            <span className="badge-src">{item.source} · {item.time}</span>
          </div>
          <div className={`card-title ${open ? 'full' : ''}`}>{item.title}</div>
          {!open && item.summary && <div className="card-summary">{item.summary}</div>}
          <SentBar val={item.sentiment} />
        </div>
        <div className="card-right">
          <Dots val={item.strength} color={sig.color} />
          <span className="conf" style={{ color: item.confidence >= 70 ? sig.color : item.confidence >= 45 ? '#fbbf24' : 'rgba(255,255,255,0.25)' }}>{item.confidence}%</span>
        </div>
      </div>
      {open && <div className="card-expanded">
        {item.summary && <div className="card-reasoning">{item.summary}</div>}
        <div className="card-analysis">{item.reasoning}</div>
        {(item.bull || item.bear || item.timeframe) && <div className="levels">
          {item.bull && <Level label="↑ БЫЧИЙ" value={Number(item.bull).toLocaleString()} color="#4ade80" />}
          {item.bear && <Level label="↓ МЕДВЕЖИЙ" value={Number(item.bear).toLocaleString()} color="#f87171" />}
          {item.timeframe && <Level label="⏱ ОКНО" value={item.timeframe} color="#fbbf24" small />}
        </div>}
        {item.tickers?.length > 0 && <div className="tickers">{item.tickers.map(t => <span key={t} className="ticker" style={{ borderColor: `${sig.color}33`, color: sig.color }}>{t}</span>)}</div>}
        {item.risk && <div className="risk-box">⚠️ {item.risk}</div>}
      </div>}
    </article>
  )
})

function Level({ label, value, color, small }) {
  return <div className="level-box" style={{ borderColor: `${color}26`, background: `${color}0f` }}><div className="level-label">{label}</div><div className="level-val" style={{ color, fontSize: small ? 13 : 16 }}>{value}</div></div>
}

function Skeleton() {
  return <div className="skeleton">{[...Array(6)].map((_, i) => <div key={i} className="skel-item" style={{ animationDelay: `${i * 0.1}s` }} />)}<div className="skel-label">AI АНАЛИЗИРУЕТ РЫНОК...</div></div>
}

function SessionCard({ data, fallback }) {
  const sessionMeta = SESSIONS.find(s => data?.session?.toLowerCase?.().includes(s.name.toLowerCase()) || s.id === data?.id) || fallback
  const direction = data?.direction || { short: 50, long: 50 }
  const short = Number(direction.short || 0)
  const long = Number(direction.long || 0)
  const bias = data?.bias || (long >= short ? 'LONG' : 'SHORT')
  const biasColor = bias === 'LONG' ? '#4ade80' : bias === 'SHORT' ? '#f87171' : '#fbbf24'
  return <section className={`session-card ${data?.current ? 'current' : ''}`} style={{ '--accent': sessionMeta.color }}>
    <div className="session-head"><div><h3>{sessionMeta.name} {sessionMeta.flag}</h3><p>{data?.hours || sessionMeta.hours}</p></div><span className="session-menu">⋮⋮</span></div>
    <div className="session-grid two">
      <MiniMetric label="Ожидается шорт?" value={data?.expectedShort || '—'} tone="short" />
      <MiniMetric label="Ожидается лонг?" value={data?.expectedLong || '—'} tone="long" />
    </div>
    <div className="section-label">Направление</div>
    <div className="direction-row">
      <div className="dir-box short"><span>Шорт</span><b>↘ {short}%</b></div>
      <div className="dir-box long"><span>Лонг</span><b>↗ {long}%</b></div>
    </div>
    <div className="section-label">Потенциал HOD/LOD</div>
    <div className="rings">
      <Ring label="Хай дня" value={data?.hodLod?.hod ?? 0} color="#4ade80" />
      <Ring label="Лоу дня" value={data?.hodLod?.lod ?? 0} color="#f87171" />
    </div>
    <div className="session-grid four">
      <MiniMetric label="median" value={`${data?.extensions?.median ?? '—'}%`} />
      <MiniMetric label="average" value={`${data?.extensions?.average ?? '—'}%`} />
      <MiniMetric label="текущий" value={`${data?.extensions?.current ?? '—'}%`} />
      <MiniMetric label="типично" value={`${data?.extensions?.typicalNow ?? '—'}%`} />
    </div>
    <div className="pivot-box">
      <div><span>Пивот</span><b>{data?.pivot?.first || '—'} → {data?.pivot?.second || '—'}</b></div>
      <div><span>Вероятность</span><b>{data?.pivot?.probability ?? '—'}%</b></div>
      <div><span>Тип</span><b>{data?.pivot?.type || '—'}</b></div>
    </div>
    <p className="session-summary" style={{ borderColor: `${biasColor}44` }}>{data?.summary || 'Сессионный анализ появится после генерации.'}</p>
  </section>
}

function MiniMetric({ label, value, tone }) {
  return <div className={`mini ${tone || ''}`}><span>{label}</span><b>{value}</b></div>
}

function Ring({ label, value, color }) {
  const n = Math.max(-100, Math.min(100, Number(value || 0)))
  const abs = Math.abs(n)
  return <div className="ring"><div className="ring-circle" style={{ background: `conic-gradient(${color} ${abs * 3.6}deg, rgba(255,255,255,0.07) 0)` }}><span>{n}%</span></div><small>{label}</small></div>
}

export default function App() {
  const [tab, setTab] = useState('news')
  const [asset, setAsset] = useState('NQ')
  const [sigFilter, setSigFilter] = useState('ALL')
  const [feed, setFeed] = useState([])
  const [loading, setLoading] = useState(false)
  const [sessionLoading, setSessionLoading] = useState(false)
  const [error, setError] = useState(null)
  const [lastUpdate, setLastUpdate] = useState(null)
  const [freshIds, setFreshIds] = useState(new Set())
  const [manualText, setManualText] = useState('')
  const [sessionData, setSessionData] = useState([])
  const [resetKey, setResetKey] = useState(0)
  const timerRef = useRef(null)
  const reqRef = useRef(0)

  const fetchNews = useCallback(async (assetId, { silent = false } = {}) => {
    const requestId = ++reqRef.current
    if (!silent) setLoading(true)
    setError(null)
    const assetObj = ASSETS.find(a => a.id === assetId) || ASSETS[1]
    try {
      const txt = await callAI(makePrompt(assetObj.label), `Generate 8 market news items for ${assetObj.label}. JSON array only.`)
      const parsed = extractJSON(txt)
      if (!parsed) throw new Error('Не удалось распарсить ответ AI. Попробуй ещё раз.')
      const arr = Array.isArray(parsed) ? parsed : [parsed]
      if (!arr.length) throw new Error('Пустой массив новостей.')
      if (requestId !== reqRef.current) return
      const stamped = arr.map(item => ({ ...item, id: mkId(), assetId }))
      setFeed(stamped)
      setFreshIds(new Set(stamped.map(i => i.id)))
      setTimeout(() => setFreshIds(new Set()), 12000)
      setLastUpdate(new Date())
      setResetKey(k => k + 1)
    } catch (e) {
      if (requestId === reqRef.current) setError(e.message)
    } finally {
      if (requestId === reqRef.current) setLoading(false)
    }
  }, [])

  const fetchSessions = useCallback(async (assetId) => {
    setSessionLoading(true)
    setError(null)
    const assetObj = ASSETS.find(a => a.id === assetId) || ASSETS[1]
    try {
      const txt = await callAI(makeSessionPrompt(assetObj.label), `Build session dashboard for ${assetObj.label}. JSON only.`)
      const parsed = extractJSON(txt)
      const arr = Array.isArray(parsed) ? parsed : parsed ? [parsed] : []
      if (!arr.length) throw new Error('Не удалось получить сессионный анализ.')
      setSessionData(arr)
    } catch (e) {
      setError(e.message)
    } finally {
      setSessionLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchNews(asset)
    clearInterval(timerRef.current)
    timerRef.current = setInterval(() => fetchNews(asset, { silent: true }), 60000)
    return () => clearInterval(timerRef.current)
  }, [asset, fetchNews])

  useEffect(() => {
    if (tab === 'sessions' && sessionData.length === 0 && !sessionLoading) fetchSessions(asset)
  }, [tab, asset, sessionData.length, sessionLoading, fetchSessions])

  const submitManual = async () => {
    if (!manualText.trim()) return
    const title = manualText.trim()
    setManualText('')
    setLoading(true)
    const assetObj = ASSETS.find(a => a.id === asset) || ASSETS[1]
    try {
      const txt = await callAI(makeManualPrompt(assetObj.label), `HEADLINE: ${title}`)
      const parsed = extractJSON(txt)
      if (!parsed) throw new Error('Не удалось распарсить ручной анализ.')
      const p = Array.isArray(parsed) ? parsed[0] : parsed
      const item = { ...p, title: p.title || title, source: 'Manual', time: 'сейчас', id: mkId(), assetId: asset }
      setFeed(prev => [item, ...prev])
      setFreshIds(new Set([item.id]))
      setTimeout(() => setFreshIds(new Set()), 12000)
    } catch (e) { setError(e.message) }
    setLoading(false)
  }

  const filtered = useMemo(() => feed.filter(item => sigFilter === 'ALL' || item.signal === sigFilter), [feed, sigFilter])
  const stats = useMemo(() => ({ LONG: feed.filter(i => i.signal === 'LONG').length, SHORT: feed.filter(i => i.signal === 'SHORT').length, HIGH: feed.filter(i => i.urgency === 'HIGH').length }), [feed])

  return <div className="app">
    <style>{css}</style>
    <header className="header"><div className="header-inner"><div><div className="logo"><span className="logo-market">MARKET</span><span className="logo-devils">DEVILS</span></div><div className="logo-sub">AI SIGNAL INTELLIGENCE · GROQ READY</div></div><div className="header-stats"><div className="stats-nums"><span className="green">▲{stats.LONG}</span><span className="red">▼{stats.SHORT}</span>{stats.HIGH > 0 && <span className="red blink">⚡{stats.HIGH}</span>}</div><div className="live"><Countdown loading={loading || sessionLoading} resetKey={resetKey} /></div></div></div></header>

    <main className="body">
      <div className="tabs"><button className={tab === 'news' ? 'active' : ''} onClick={() => setTab('news')}>📰 Новости</button><button className={tab === 'sessions' ? 'active' : ''} onClick={() => setTab('sessions')}>🕰️ Сессии</button></div>
      <div className="pills">{ASSETS.map(a => <button key={a.id} onClick={() => { setAsset(a.id); setSessionData([]) }} className={`pill ${asset === a.id ? 'active' : ''}`} style={{ '--asset': a.color }}>{a.flag} {a.label}</button>)}<button className="pill-refresh" onClick={() => tab === 'news' ? fetchNews(asset) : fetchSessions(asset)} disabled={loading || sessionLoading}>↻</button></div>

      {tab === 'news' && <>
        <div className="filters">{['ALL', 'LONG', 'SHORT', 'WAIT', 'AVOID'].map(f => { const sc = SIG[f]; return <button key={f} onClick={() => setSigFilter(f)} className={`filter-btn ${sigFilter === f ? 'active' : ''}`} style={{ '--sig': sc?.color || '#e2e8f0', '--sigbg': sc?.bg || 'rgba(255,255,255,0.05)' }}>{f}</button> })}<span className="filter-count">{filtered.length} сигналов</span></div>
        <div className="manual-row"><input value={manualText} onChange={e => setManualText(e.target.value)} onKeyDown={e => e.key === 'Enter' && submitManual()} placeholder="Вставь твит / заголовок → Enter для анализа" /><button onClick={submitManual} disabled={!manualText.trim() || loading}>→</button></div>
      </>}

      {error && <div className="error-box"><span>❌ {error}</span><button onClick={() => tab === 'news' ? fetchNews(asset) : fetchSessions(asset)}>Повторить</button></div>}

      {tab === 'news' ? <>
        {loading && feed.length === 0 && <Skeleton />}
        {!loading && !error && filtered.length === 0 && feed.length > 0 && <div className="empty">Нет сигналов по фильтру</div>}
        <div className="feed-list">{filtered.map(item => <Card key={item.id} item={item} isNew={freshIds.has(item.id)} />)}</div>
      </> : <>
        <div className="session-toolbar"><div><b>Сессионный анализ</b><span>Азия · Франкфурт · Лондон · Нью-Йорк</span></div><button onClick={() => fetchSessions(asset)} disabled={sessionLoading}>{sessionLoading ? 'Анализ...' : 'Обновить анализ'}</button></div>
        {sessionLoading && sessionData.length === 0 ? <Skeleton /> : <div className="sessions-grid">{SESSIONS.map((s, i) => <SessionCard key={s.id} fallback={s} data={sessionData[i]} />)}</div>}
      </>}

      <footer className="footer"><span>MARKET DEVILS © 2026</span><span>NOT FINANCIAL ADVICE</span><span>{lastUpdate ? lastUpdate.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '--:--:--'}</span></footer>
    </main>
  </div>
}

const css = `
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Orbitron:wght@700;900&display=swap');
*, *::before, *::after { box-sizing: border-box; } body { margin: 0; background: #080c14; } button, input { font-family: inherit; } input:focus { outline: none; } button { cursor: pointer; } button:disabled { opacity: .55; cursor: not-allowed; } button:active:not(:disabled) { transform: scale(.97); }
@keyframes slideUp { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } } @keyframes fadeIn { from { opacity:0; } to { opacity:1; } } @keyframes blink { 0%,100% { opacity:1; } 50% { opacity:.3; } } @keyframes shimmer { 0% { background-position:-200% 0; } 100% { background-position:200% 0; } }
::-webkit-scrollbar { width: 3px; } ::-webkit-scrollbar-track { background: #080c14; } ::-webkit-scrollbar-thumb { background: #1e2d42; border-radius: 2px; }
.app { min-height: 100vh; background: #080c14; color: #e2e8f0; font-family: 'DM Mono','Courier New',monospace; overflow-x: hidden; }
.header { background: rgba(255,255,255,0.02); border-bottom: 1px solid rgba(255,255,255,0.05); padding: 14px 20px; position: sticky; top: 0; z-index: 100; backdrop-filter: blur(10px); }
.header-inner { max-width: 1120px; margin: 0 auto; display: flex; justify-content: space-between; align-items: center; gap: 12px; } .logo { display:flex; align-items:baseline; gap:7px; } .logo-market,.logo-devils { font-family:'Orbitron',monospace; font-size:18px; font-weight:900; letter-spacing:3px; } .logo-market{color:#fff}.logo-devils{color:#f87171}.logo-sub{font-size:8px;color:rgba(255,255,255,.18);letter-spacing:3px;margin-top:1px}.header-stats{display:flex;align-items:center;gap:14px}.stats-nums{display:flex;gap:10px}.green{color:#4ade80}.red{color:#f87171}.blink{animation:blink 1.5s infinite}.live{display:flex;align-items:center;gap:5px}.live-dot{width:6px;height:6px;border-radius:50%;display:inline-block;background:#4ade80}.live-dot.warn{background:#fbbf24;animation:blink 1s infinite}.status{font-size:10px;color:#4ade80}.warn-text{color:#fbbf24}
.body { max-width: 1120px; min-height: calc(100vh - 76px); margin: 0 auto; padding: 18px 16px; } .tabs{display:flex;gap:8px;margin-bottom:14px}.tabs button{border-radius:10px;padding:9px 14px;border:1px solid rgba(255,255,255,.07);background:rgba(255,255,255,.025);color:rgba(255,255,255,.35);font-size:12px;font-weight:800}.tabs button.active{color:#fff;border-color:rgba(248,113,113,.35);background:rgba(248,113,113,.08)}
.pills{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:14px}.pill{display:flex;align-items:center;gap:5px;border-radius:8px;padding:7px 13px;font-size:11px;border:1px solid rgba(255,255,255,.07);background:rgba(255,255,255,.03);color:rgba(255,255,255,.3);transition:all .2s}.pill.active{color:var(--asset);border-color:var(--asset);background:color-mix(in srgb, var(--asset) 8%, transparent);font-weight:700}.pill-refresh{margin-left:auto;background:rgba(74,222,128,.07);border:1px solid rgba(74,222,128,.2);color:#4ade80;border-radius:8px;padding:7px 14px;font-size:12px}
.filters{display:flex;gap:5px;margin-bottom:14px;flex-wrap:wrap;align-items:center}.filter-btn{border-radius:6px;padding:5px 12px;font-size:10px;border:1px solid rgba(255,255,255,.06);background:transparent;color:rgba(255,255,255,.22);font-weight:700}.filter-btn.active{color:var(--sig);border-color:var(--sig);background:var(--sigbg)}.filter-count{font-size:10px;color:rgba(255,255,255,.18);margin-left:auto}.manual-row{display:flex;gap:8px;margin-bottom:20px}.manual-row input{flex:1;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:8px;color:#e2e8f0;font-size:12px;padding:10px 14px}.manual-row button,.session-toolbar button{background:rgba(74,222,128,.08);border:1px solid rgba(74,222,128,.25);color:#4ade80;border-radius:8px;padding:10px 18px;font-size:13px;font-weight:700}.error-box{background:rgba(248,113,113,.07);border:1px solid rgba(248,113,113,.2);border-radius:10px;padding:12px 16px;margin-bottom:16px;display:flex;align-items:center;justify-content:space-between;gap:12px}.error-box span{color:#f87171;font-size:12px}.error-box button{font-size:11px;color:#4ade80;background:rgba(74,222,128,.08);border:1px solid rgba(74,222,128,.2);border-radius:6px;padding:4px 12px;white-space:nowrap}.feed-list{min-height:520px}.empty{text-align:center;padding:60px 0;color:rgba(255,255,255,.18);font-size:12px}
.card{border-radius:12px;padding:14px 16px;margin-bottom:8px;cursor:pointer;transition:background .2s ease,border-color .2s ease;border:1px solid rgba(255,255,255,.04);border-left:3px solid;background:rgba(255,255,255,.015);contain:layout paint}.card.open{background:rgba(255,255,255,.03);border-color:rgba(255,255,255,.09)}.card.new{animation:slideUp .4s ease}.card-top{display:flex;gap:10px;align-items:flex-start}.card-left{flex:1;min-width:0}.card-badges{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:7px}.badge-sig{border-radius:5px;padding:2px 9px;font-size:10px;font-weight:800;border:1px solid}.badge-type{font-size:10px;color:rgba(255,255,255,.28)}.badge-high{font-size:10px;color:#f87171;animation:blink 1.5s infinite}.badge-src{font-size:10px;color:rgba(255,255,255,.18);margin-left:auto;white-space:nowrap}.card-title{font-size:13px;color:rgba(255,255,255,.82);line-height:1.5;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.card-title.full{white-space:normal}.card-summary{font-size:11px;color:rgba(255,255,255,.28);margin-top:3px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.sent-bar{position:relative;height:2px;background:rgba(255,255,255,.06);border-radius:2px;margin-top:6px}.sent-mid{position:absolute;left:50%;top:-1px;width:1px;height:4px;background:rgba(255,255,255,.1)}.sent-fill{position:absolute;top:0;height:100%;border-radius:2px}.card-right{display:flex;flex-direction:column;align-items:flex-end;gap:5px;flex-shrink:0}.dots{display:flex;gap:3px}.dot{width:5px;height:5px;border-radius:50%}.conf{font-size:11px;font-weight:800}.card-expanded{margin-top:14px;padding-top:14px;border-top:1px solid rgba(255,255,255,.05);animation:fadeIn .2s ease}.card-reasoning{font-size:12px;color:rgba(255,255,255,.5);line-height:1.7;margin-bottom:10px;font-style:italic}.card-analysis{font-size:13px;color:rgba(255,255,255,.82);line-height:1.75;margin-bottom:14px}.levels{display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap}.level-box{flex:1;min-width:80px;border-radius:8px;padding:9px 12px;border:1px solid}.level-label{font-size:9px;color:rgba(255,255,255,.25);margin-bottom:3px}.level-val{font-weight:800}.tickers{display:flex;gap:5px;flex-wrap:wrap;margin-bottom:10px}.ticker{border-radius:5px;padding:3px 9px;font-size:11px;font-weight:700;background:rgba(255,255,255,.05);border:1px solid}.risk-box{font-size:11px;color:#fbbf24;background:rgba(251,191,36,.06);border:1px solid rgba(251,191,36,.15);border-radius:7px;padding:8px 12px}
.skeleton{display:flex;flex-direction:column;gap:8px}.skel-item{height:74px;border-radius:12px;border-left:3px solid rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.04);background:linear-gradient(90deg,rgba(255,255,255,.02) 25%,rgba(255,255,255,.05) 50%,rgba(255,255,255,.02) 75%);background-size:200% 100%;animation:shimmer 1.6s ease infinite}.skel-label{text-align:center;margin-top:10px;font-size:11px;color:rgba(255,255,255,.18);letter-spacing:2px}
.session-toolbar{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:14px;padding:14px;border:1px solid rgba(255,255,255,.06);border-radius:14px;background:rgba(255,255,255,.025)}.session-toolbar div{display:flex;flex-direction:column;gap:4px}.session-toolbar b{font-size:14px}.session-toolbar span{font-size:10px;color:rgba(255,255,255,.28)}.sessions-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;min-height:560px}.session-card{border:1px solid rgba(255,255,255,.07);border-top:3px solid var(--accent);border-radius:18px;background:rgba(255,255,255,.025);padding:16px;box-shadow:0 16px 40px rgba(0,0,0,.12)}.session-card.current{background:linear-gradient(180deg,rgba(255,255,255,.045),rgba(255,255,255,.02))}.session-head{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:12px}.session-head h3{font-size:18px;margin:0 0 4px}.session-head p{font-size:10px;color:rgba(255,255,255,.34);margin:0}.session-menu{color:rgba(255,255,255,.23);letter-spacing:2px}.session-grid{display:grid;gap:8px;margin-bottom:12px}.session-grid.two{grid-template-columns:1fr 1fr}.session-grid.four{grid-template-columns:repeat(4,1fr)}.mini{border:1px solid rgba(255,255,255,.06);border-radius:10px;padding:8px;background:rgba(255,255,255,.025);min-width:0}.mini span,.pivot-box span{display:block;font-size:9px;color:rgba(255,255,255,.28);margin-bottom:4px}.mini b,.pivot-box b{font-size:11px;color:rgba(255,255,255,.78);word-break:break-word}.mini.short b{color:#f87171}.mini.long b{color:#4ade80}.section-label{font-size:10px;color:rgba(255,255,255,.32);margin:10px 0 7px}.direction-row{display:grid;grid-template-columns:1fr 1fr;gap:8px}.dir-box{border-radius:12px;padding:12px;border:1px solid}.dir-box span{display:block;font-size:10px;margin-bottom:6px}.dir-box b{font-size:18px}.dir-box.short{background:rgba(248,113,113,.08);border-color:rgba(248,113,113,.16);color:#f87171}.dir-box.long{background:rgba(74,222,128,.08);border-color:rgba(74,222,128,.16);color:#4ade80}.rings{display:flex;gap:18px;align-items:center;margin-bottom:14px}.ring{display:flex;flex-direction:column;align-items:center;gap:6px}.ring-circle{width:64px;height:64px;border-radius:50%;display:grid;place-items:center;position:relative}.ring-circle::after{content:'';position:absolute;inset:7px;border-radius:50%;background:#080c14}.ring-circle span{position:relative;z-index:1;font-size:13px;font-weight:800}.ring small{font-size:9px;color:rgba(255,255,255,.34)}.pivot-box{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:12px}.pivot-box>div{border:1px solid rgba(255,255,255,.06);border-radius:10px;padding:8px;background:rgba(255,255,255,.02)}.session-summary{font-size:11px;line-height:1.6;color:rgba(255,255,255,.58);margin:12px 0 0;border-left:2px solid;padding-left:10px}.footer{margin-top:32px;display:flex;justify-content:space-between;font-size:9px;color:rgba(255,255,255,.07);letter-spacing:1.5px}
@media (max-width: 760px){.header-inner{align-items:flex-start}.header-stats{flex-direction:column;align-items:flex-end;gap:6px}.sessions-grid{grid-template-columns:1fr}.session-grid.four,.pivot-box{grid-template-columns:repeat(2,1fr)}.body{padding:14px 12px}.logo-market,.logo-devils{font-size:15px}.badge-src{margin-left:0}.footer{gap:10px;flex-wrap:wrap}.manual-row{flex-direction:column}.pill-refresh{margin-left:0}}
`
