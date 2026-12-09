// Application shell: navigation, hash router, status sidebar and the background-job tray.
import { api } from './api.js';
import { JOB_STATUS, append, button, clear, h, icon, progressBar, statusBadge, toast } from './dom.js';
import chatView from './views/chat.js';
import diagnosticsView from './views/diagnostics.js';
import documentsView from './views/documents.js';
import memoryView from './views/memory.js';
import settingsView from './views/settings.js';

const VIEWS = {
  chat: chatView,
  documents: documentsView,
  memory: memoryView,
  diagnostics: diagnosticsView,
  settings: settingsView,
};
const NAV = [
  ['chat', '資料に質問', 'chat'],
  ['documents', '資料管理', 'files'],
  ['memory', 'メモリを探す', 'nodes'],
  ['diagnostics', '実行ログ', 'activity'],
  ['settings', 'モデル設定', 'sliders'],
];

const listeners = new Map();
const app = {
  status: null,
  navigate(hash) {
    window.location.hash = hash;
  },
  on(event, handler) {
    if (!listeners.has(event)) listeners.set(event, new Set());
    listeners.get(event).add(handler);
    return () => listeners.get(event).delete(handler);
  },
  emit(event, detail) {
    for (const handler of listeners.get(event) || []) {
      try {
        handler(detail);
      } catch (error) {
        console.error(error);
      }
    }
  },
  refreshStatus,
  trackJob(job) {
    if (!job) return;
    tray.jobs.set(job.id, job);
    tray.open = true;
    renderTray();
    pollJobs();
  },
};

// ------------------------------------------------------------------ router
let current = null;

function parseHash() {
  const parts = window.location.hash.replace(/^#\/?/, '').split('/');
  const name = VIEWS[parts[0]] ? parts[0] : 'chat';
  return { name, param: parts[1] ? decodeURIComponent(parts.slice(1).join('/')) : null };
}

async function route() {
  const { name, param } = parseHash();
  if (current && current.name === name && current.view.update) {
    current.param = param;
    await current.view.update(param);
    return;
  }
  if (current && current.view.destroy) current.view.destroy();
  for (const link of document.querySelectorAll('.nav a')) link.classList.toggle('active', link.dataset.view === name);
  const view = VIEWS[name];
  const root = document.getElementById('view');
  clear(root);
  root.className = `view ${view.flush ? 'flush' : ''}`.trim();
  document.getElementById('page-title').textContent = view.title;
  document.getElementById('page-subtitle').textContent = view.subtitle || '';
  const actions = clear(document.getElementById('page-actions'));
  current = { name, param, view };
  try {
    await view.render(root, { app, param, actions });
  } catch (error) {
    console.error(error);
    append(root, h('div', { class: 'alert danger' }, icon('alert', 16), h('div', {}, `ページを読み込めませんでした：${error.message}`)));
  }
}

// ------------------------------------------------------------------ status sidebar
function statusLine(label, dotClass, value, title) {
  return h('div', { class: 'status-line', title: title || value }, h('span', { class: `dot ${dotClass}` }), h('span', { class: 'label' }, label), h('span', { class: 'value' }, value));
}

async function refreshStatus() {
  try {
    app.status = await api.get('/api/status');
  } catch (error) {
    renderSidebarStatus(null, error.message);
    return null;
  }
  renderSidebarStatus(app.status);
  app.emit('status', app.status);
  return app.status;
}

function renderSidebarStatus(status, error) {
  const host = clear(document.getElementById('sidebar-status'));
  if (!status) {
    host.append(statusLine('サービス', 'bad', '未接続', error));
    return;
  }
  const llm = status.llm;
  host.append(statusLine('リモートモデル', llm.available ? 'ok' : 'bad', llm.model, llm.available ? `${llm.model} @ ${llm.endpoint}` : `利用できません：${llm.reason}`));
  const encoder = status.encoder;
  const encoderDot = { ready: 'ok', loading: 'busy', error: 'bad' }[encoder.state] || '';
  const encoderName = (encoder.identity && encoder.identity.model) || encoder.provider;
  const encoderText = { ready: encoderName, loading: '読み込み中…', error: '読み込み失敗', not_loaded: '未読み込み' }[encoder.state] || encoder.state;
  host.append(statusLine('エンコーダー', encoderDot, encoderText, encoder.error || `${encoder.provider} · ${encoderName}${encoder.info && encoder.info.device ? ` · ${encoder.info.device}` : ''}`));
  const memory = status.memory;
  host.append(statusLine('メモリ', memory.error ? 'bad' : 'ok', memory.error ? '不整合あり' : `${memory.version || '—'} · ${memory.engrams ?? 0} 件`, memory.error || `記憶痕跡 ${memory.engrams ?? 0} 件、原文チャンク ${memory.passages ?? 0} 件、ステージ ${memory.latest_stage ?? 0}`));
}

// ------------------------------------------------------------------ job tray
const tray = { open: false, jobs: new Map(), seenTerminal: new Set(), initialized: false };
const ACTIVE = new Set(['queued', 'running']);

async function pollJobs() {
  let jobs;
  try {
    jobs = await api.get('/api/jobs?limit=12');
  } catch {
    return;
  }
  for (const job of jobs) {
    const previous = tray.jobs.get(job.id);
    tray.jobs.set(job.id, job);
    const finished = !ACTIVE.has(job.status);
    if (finished && !tray.seenTerminal.has(job.id)) {
      tray.seenTerminal.add(job.id);
      if (tray.initialized && (!previous || ACTIVE.has(previous.status))) {
        const tone = job.status === 'succeeded' ? 'success' : job.status === 'failed' ? 'error' : 'info';
        toast(`${job.title}：${JOB_STATUS[job.status] ? JOB_STATUS[job.status][0] : job.status}${job.error ? `\n${job.error}` : ''}`, tone, job.status === 'failed' ? 8000 : 4200);
        app.emit('job-finished', job);
        refreshStatus();
      }
    }
  }
  tray.initialized = true;
  renderTray();
}

function jobItem(job) {
  const active = ACTIVE.has(job.status);
  const actions = h('div', { class: 'row', style: { gap: '4px' } });
  if (active) actions.append(button('キャンセル', { size: 'sm', tone: 'ghost', onClick: async () => { await api.post(`/api/jobs/${job.id}/cancel`); pollJobs(); } }));
  if (['failed', 'cancelled', 'interrupted'].includes(job.status)) {
    actions.append(button('再試行', { size: 'sm', tone: 'ghost', icon: 'refresh', onClick: async () => { try { app.trackJob(await api.post(`/api/jobs/${job.id}/retry`)); } catch (error) { toast(error.message, 'error'); } } }));
  }
  const events = job.events || [];
  return h('div', { class: 'job' },
    h('div', { class: 'job-title' }, h('span', { class: 'text', title: job.title }, job.title), statusBadge(JOB_STATUS, job.status)),
    active ? h('div', { class: 'job-msg' }, job.message || '') : null,
    active ? progressBar(job.progress, job.status === 'queued' || !job.progress) : null,
    job.error ? h('div', { class: 'job-error' }, job.error) : null,
    h('div', { class: 'row', style: { marginTop: '6px', justifyContent: 'space-between' } },
      events.length ? h('details', { class: 'small muted' }, h('summary', {}, `処理ログ（${events.length} 件）`), h('div', { class: 'pre small', style: { maxHeight: '160px', overflow: 'auto' } }, events.map((event) => `${new Date(event.time * 1000).toLocaleTimeString('ja-JP')}  ${event.message}`).join('\n'))) : h('span'),
      actions));
}

function renderTray() {
  const host = clear(document.getElementById('job-tray'));
  const toggle = clear(document.getElementById('job-toggle'));
  const jobs = [...tray.jobs.values()].sort((a, b) => b.created_at - a.created_at).slice(0, 12);
  const active = jobs.filter((job) => ACTIVE.has(job.status));
  toggle.append(h('button', { class: `tray-toggle ${active.length ? 'busy' : ''}`, onclick: () => { tray.open = !tray.open; renderTray(); }, title: 'バックグラウンドタスク' },
    active.length ? h('span', { class: 'spinner', style: { borderColor: 'rgba(255,255,255,.3)', borderTopColor: '#fff', width: '14px', height: '14px' } }) : icon('layers', 15),
    active.length ? `${active.length} 件のタスクを実行中` : 'バックグラウンドタスク'));
  if (!tray.open) return;
  host.append(h('div', { class: 'tray-panel' },
    h('div', { class: 'tray-head' }, icon('layers', 16), 'バックグラウンドタスク', h('span', { class: 'muted small', style: { fontWeight: 400 } }, '順番に実行します。失敗・キャンセル時は現在のメモリを維持します'), h('span', { style: { flex: 1 } }), button('', { icon: 'x', tone: 'ghost icon-only sm', onClick: () => { tray.open = false; renderTray(); } })),
    jobs.length ? jobs.map(jobItem) : h('div', { class: 'muted small', style: { padding: '14px' } }, 'バックグラウンドタスクはありません。')));
}

// ------------------------------------------------------------------ boot
function renderNav() {
  const nav = clear(document.getElementById('nav'));
  for (const [key, label, iconName] of NAV) nav.append(h('a', { href: `#/${key}`, dataset: { view: key } }, icon(iconName, 18), label));
  document.getElementById('brand-mark').append(icon('logo', 20));
  document.getElementById('brand-mark').style.color = '#fff';
}

renderNav();
window.addEventListener('hashchange', route);
await refreshStatus();
await pollJobs();
route();
setInterval(refreshStatus, 4000);
setInterval(() => {
  const anyActive = [...tray.jobs.values()].some((job) => ACTIVE.has(job.status));
  if (anyActive || Math.random() < 0.34) pollJobs();
}, 1500);
