import { useEffect, useMemo, useRef, useState } from 'react';
import Aurora from './components/reactbits/Backgrounds/Aurora/Aurora.jsx';
import BlurText from './components/reactbits/TextAnimations/BlurText/BlurText.jsx';
import StarBorder from './components/reactbits/Animations/StarBorder/StarBorder.jsx';
import ShinyText from './components/reactbits/TextAnimations/ShinyText/ShinyText.jsx';
import SpotlightCard from './components/reactbits/Components/SpotlightCard/SpotlightCard.jsx';
import Markdown from './Markdown.jsx';

const KINDS = ['plan', 'action', 'observation', 'reflect', 'review', 'compact', 'error', 'done'];
const SUGGESTIONS = [
  'Research the top 3 open-source vector databases and save a comparison to report.md',
  'Write a Python module that parses ISO-8601 durations, with tests, and make them pass',
  'Find the latest stable Python version and summarize what is new in notes.md'
];
const PALETTES = {
  ember: { stops: ['#b0652c', '#4a3f2c', '#b0652c'], accent: '#e0a56a' },
  forest: { stops: ['#2f7a58', '#1f3f4d', '#2f7a58'], accent: '#7fc4a0' },
  indigo: { stops: ['#4a3fd0', '#1b7f95', '#4a3fd0'], accent: '#9aa5ff' },
  rose: { stops: ['#a63d63', '#41305f', '#a63d63'], accent: '#e59ab4' }
};
const clip = (s, n) => (s.length > n ? s.slice(0, n) + '…' : s);
const fmt = s => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;

export default function App() {
  const [goal, setGoal] = useState('');
  const [maxSteps, setMaxSteps] = useState(25);
  const [items, setItems] = useState([]);
  const [running, setRunning] = useState(false);
  const [started, setStarted] = useState(false);
  const [error, setError] = useState('');
  const [files, setFiles] = useState([]);
  const [open, setOpen] = useState(null);
  const [model, setModel] = useState('');
  const [providers, setProviders] = useState([]);
  const [provider, setProvider] = useState('');
  const [customModel, setCustomModel] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const [status, setStatus] = useState('');
  const t0 = useRef(0);
  const [palette, setPalette] = useState(() => {
    try { return localStorage.getItem('palette') in PALETTES ? localStorage.getItem('palette') : 'ember'; } catch { return 'ember'; }
  });
  const pal = PALETTES[palette];
  const pick = name => { setPalette(name); try { localStorage.setItem('palette', name); } catch {} };

  useEffect(() => {
    fetch('/api/providers').then(r => r.json()).then(ps => {
      setProviders(ps);
      setProvider((ps.find(p => p.configured) || ps[0] || {}).name || '');
    }).catch(() => {});
  }, []);

  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setElapsed(Math.round((Date.now() - t0.current) / 1000)), 1000);
    return () => clearInterval(id);
  }, [running]);

  const current = providers.find(p => p.name === provider);

  async function run() {
    setItems([]); setFiles([]); setOpen(null); setError(''); setModel(''); setStatus('');
    setRunning(true); setStarted(true); setElapsed(0); t0.current = Date.now();
    const r = await fetch('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ goal, max_steps: maxSteps, provider, model: customModel })
    });
    if (!r.ok) {
      let d = 'failed to start';
      try { d = (await r.json()).detail ?? d; } catch {}
      setError(typeof d === 'string' ? d : 'invalid request: ' + d.map(x => x.msg).join('; '));
      setRunning(false);
      return;
    }
    const { run_id } = await r.json();
    const es = new EventSource(`/api/events/${run_id}`);
    es.onmessage = e => {
      const d = JSON.parse(e.data);
      if (d.kind === 'model') setModel(d.text);
      else if (d.kind === 'status') setStatus(d.text);
      else if (d.kind === 'fatal') setError(d.error);
      else if (KINDS.includes(d.kind)) setItems(xs => [...xs, d]);
    };
    es.onerror = () => {
      es.close();
      setError(e => e || 'Connection to the server was lost.');
      setRunning(false);
    };
    es.addEventListener('end', async () => {
      es.close();
      setElapsed(Math.round((Date.now() - t0.current) / 1000));
      setRunning(false);
      setFiles(await (await fetch('/api/files')).json());
    });
  }

  const stop = () => fetch('/api/stop', { method: 'POST' }).catch(() => {});

  async function view(path) {
    try {
      setOpen(await (await fetch('/api/file?path=' + encodeURIComponent(path))).json());
    } catch {
      setError('Could not open ' + path);
    }
  }

  const { rows, plan, done } = useMemo(() => {
    const rows = []; let plan = '', done = null;
    for (const it of items) {
      if (it.kind === 'plan') plan = it.plan;
      else if (it.kind === 'action') rows.push({ type: 'step', ...it });
      else if (it.kind === 'observation') {
        const s = [...rows].reverse().find(r => r.type === 'step' && r.step === it.step);
        if (s) s.obs = it;
      } else if (it.kind === 'done') done = it;
      else rows.push({ type: 'note', ...it });
    }
    return { rows, plan, done };
  }, [items]);

  const stepCount = rows.filter(r => r.type === 'step').length;

  const form = (
    <SpotlightCard className="form" spotlightColor="rgba(255,255,255,0.14)" intensity={0.07} flare={false}>
      <textarea
        value={goal}
        onChange={e => setGoal(e.target.value)}
        placeholder="Describe the task"
        rows={started ? 2 : 4}
        disabled={running}
        onKeyDown={e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && goal.trim() && !running) run(); }}
      />
      <div className="controls">
        <div className="seg-group">
          {providers.map(p => (
            <button
              key={p.name}
              className={'seg' + (p.name === provider ? ' on' : '') + (p.configured ? '' : ' off')}
              onClick={() => setProvider(p.name)}
              disabled={running}
              title={p.configured ? '' : 'No API key set in .env'}
            >{p.name}</button>
          ))}
        </div>
        <input className="model" value={customModel} onChange={e => setCustomModel(e.target.value)}
          placeholder={current ? current.default_model : 'model'} disabled={running} />
        <label className="steps">steps
          <input type="number" min={3} max={100} value={maxSteps} onChange={e => setMaxSteps(+e.target.value)} disabled={running} />
        </label>
        {running
          ? <button className="run stop" onClick={stop}>Stop</button>
          : <StarBorder as="button" className="run-star" onClick={run} disabled={!goal.trim()} radius={8} color={pal.accent}>Run</StarBorder>}
      </div>
    </SpotlightCard>
  );

  return (
    <>
    <div className={'bg' + (started ? ' dim' : '')}>
      <Aurora key={palette} colorStops={pal.stops} amplitude={1.0} blend={0.55} speed={0.5} />
    </div>
    <div className="app">
      <header>
        <span className="brand">Agent</span>
        <div className="meta">
          <div className="palette" role="group" aria-label="Colour theme">
            {Object.entries(PALETTES).map(([name, p]) => (
              <button key={name} title={name} className={name === palette ? 'on' : ''} style={{ background: p.accent }} onClick={() => pick(name)} />
            ))}
          </div>
          {started && <span className={'pill' + (running ? ' live' : '')}>
            {running ? `running · ${fmt(elapsed)} · ${stepCount} steps` : done ? (done.success ? 'finished' : 'incomplete') : 'stopped'}
          </span>}
          {model && <span className="pill mono">{model}</span>}
        </div>
      </header>

      {!started ? (
        <main className="start">
          <BlurText text="Give it a goal. It handles the rest." delay={110} animateBy="words" trigger="load" className="hero-title" />
          <p className="sub">An autonomous agent that plans, acts, reflects and checks its own work.</p>
          {form}
          {error && <p className="err">{error}</p>}
          <ul className="try">
            {SUGGESTIONS.map(s => <li key={s}><button onClick={() => setGoal(s)}>{s}</button></li>)}
          </ul>
        </main>
      ) : (
        <main className="grid">
          <section className="left">
            {form}
            {error && <p className="err">{error}</p>}
            <ol className="timeline">
              {rows.map((r, i) => <Row key={i} r={r} last={i === rows.length - 1} running={running} done={done} />)}
            </ol>
            {running && (
              <p className="working"><ShinyText text={status || 'Working'} color="#807d74" shineColor="#f0ede6" speed={2.4} /></p>
            )}
          </section>

          <aside className="right">
            {done && (
              <SpotlightCard className={'result ' + (done.success ? 'ok' : 'warn')} spotlightColor="rgba(255,255,255,0.18)" intensity={0.08} flare={false}>
                <div className="label">{done.success ? 'Result' : 'Incomplete'} · {done.steps} steps · {fmt(elapsed)}</div>
                <Markdown text={done.answer} />
              </SpotlightCard>
            )}
            {files.length > 0 && (
              <div className="card">
                <div className="label">Files</div>
                <div className="files">
                  {files.map(f => <button key={f} className={'file' + (open?.path === f ? ' on' : '')} onClick={() => view(f)}>{f}</button>)}
                </div>
                {open && (
                  <div className="viewer">
                    {/\.md$/i.test(open.path) ? <Markdown text={open.content} /> : <pre><code>{open.content}</code></pre>}
                  </div>
                )}
              </div>
            )}
            {plan && (
              <details className="card plan" open={!done}>
                <summary>Plan</summary>
                <Markdown text={plan} />
              </details>
            )}
          </aside>
        </main>
      )}
    </div>
    </>
  );
}

function Row({ r, last, running, done }) {
  const [open, setOpen] = useState(false);
  if (r.type === 'note') {
    if (r.kind === 'reflect') return <li className="note"><span className="tag">Reflection</span><Markdown text={r.text} /></li>;
    if (r.kind === 'review') return <li className={'note ' + (r.accepted ? 'good' : 'bad')}><span className="tag">Review · {r.accepted ? 'accepted' : 'rejected'}</span>{r.reason}</li>;
    if (r.kind === 'compact') return <li className="note"><span className="tag">Context compacted</span></li>;
    if (/^invalid response/.test(r.error)) return <li className="note"><span className="tag">Retrying</span>The model's reply was not valid JSON, so the agent asked again.</li>;
    return <li className="note bad"><span className="tag">Error</span>{r.error}</li>;
  }
  const state = r.action === 'finish' && done ? (done.success ? 'ok' : 'fail')
    : !r.obs ? (running && last ? 'pending' : 'idle') : r.obs.ok ? 'ok' : 'fail';
  return (
    <li className={'step ' + state}>
      <button className="head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span className="dot" />
        <span className="name mono">{r.action}</span>
        <span className="args mono">{clip(Object.values(r.args || {}).map(v => (typeof v === 'string' ? v : JSON.stringify(v))).join(', ').replace(/\s+/g, ' '), 90)}</span>
      </button>
      {r.thought && <p className="thought">{r.thought}</p>}
      {open && (
        <div className="detail">
          <pre className="mono">{JSON.stringify(r.args, null, 2)}</pre>
          {r.obs && <pre className={'mono' + (r.obs.ok ? '' : ' bad')}>{clip(r.obs.text, 4000)}</pre>}
        </div>
      )}
    </li>
  );
}
