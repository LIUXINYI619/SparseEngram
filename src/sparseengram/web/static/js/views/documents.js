// 资料管理: upload -> extract text -> preview -> split -> ingest -> report.
import { api } from '../api.js';
import {
  DOC_STATUS, FILE_TYPE, alertBox, append, badge, button, clear, drawer, emptyState, field, fmtBytes, fmtNumber, fmtTime,
  h, icon, modal, numberOrNull, statusBadge, tabs, toast,
} from '../dom.js';

const TRANSIENT = new Set(['queued', 'ingesting', 'withdrawing', 'replacing']);
const ACCEPT = '.txt,.text,.md,.markdown,.pdf,.docx';
const state = { documents: [], showSuperseded: false, selected: new Set(), files: [], defaults: { chunk_tokens: 360 } };
let ctx = null;
let els = {};
let timer = null;
let unsubscribe = null;
let openDrawer = null;

export default {
  title: '资料管理',
  subtitle: '上传 → 提取文本 → 预览 → 切分 → 写入记忆 → 检查报告',
  async render(root, context) {
    ctx = context;
    state.selected.clear();
    state.files = [];
    try {
      const settings = await api.get('/api/settings');
      state.defaults.chunk_tokens = settings.ingestion.chunk_tokens;
    } catch { /* keep defaults */ }
    build(root);
    unsubscribe = ctx.app.on('job-finished', () => { load(); if (openDrawer) openDrawer.refresh(); });
    timer = setInterval(() => { if (state.documents.some((d) => TRANSIENT.has(d.status))) load(); }, 2000);
    await load();
    if (context.param) showDetail(context.param);
  },
  update(param) {
    if (param) showDetail(param);
  },
  destroy() {
    clearInterval(timer);
    if (unsubscribe) unsubscribe();
    if (openDrawer) openDrawer.close();
  },
};

// ------------------------------------------------------------------ upload
function build(root) {
  els.fileInput = h('input', { type: 'file', multiple: true, accept: ACCEPT, hidden: true, onchange: (event) => addFiles(event.target.files) });
  els.pills = h('div', { class: 'file-pills' });
  const dropzone = h('div', {
    class: 'dropzone',
    onclick: () => els.fileInput.click(),
    ondragover: (event) => { event.preventDefault(); dropzone.classList.add('over'); },
    ondragleave: () => dropzone.classList.remove('over'),
    ondrop: (event) => { event.preventDefault(); dropzone.classList.remove('over'); addFiles(event.dataTransfer.files); },
  },
  h('div', { style: { color: 'var(--primary)' } }, icon('upload', 28)),
  h('div', { class: 'title' }, '拖入文件或点击选择'),
  h('div', { class: 'muted small' }, '支持 TXT、Markdown、带文字层的 PDF、DOCX；可一次选择多个文件'),
  els.pills);

  els.stageMode = h('select', { class: 'select', onchange: () => { els.stageNumber.hidden = els.stageMode.value !== 'fixed'; } },
    h('option', { value: 'auto' }, '自动：最新阶段 + 1'), h('option', { value: 'fixed' }, '指定阶段编号'));
  els.stageNumber = h('input', { class: 'input', type: 'number', min: 1, placeholder: '阶段编号', hidden: true, style: { marginTop: '6px' } });
  els.timeNote = h('input', { class: 'input', placeholder: '例如：2024 年度报告' });
  els.chunkTokens = h('input', { class: 'input', type: 'number', min: 64, max: 2000, value: state.defaults.chunk_tokens });
  els.autoIngest = h('input', { type: 'checkbox', checked: true });
  els.uploadButton = button('上传', { icon: 'upload', tone: 'primary', onClick: upload });

  const uploadCard = h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('upload', 18), h('h2', {}, '导入资料')),
    h('div', { class: 'card-body' },
      h('div', { class: 'grid two' },
        dropzone,
        h('div', { class: 'stack' },
          h('div', { class: 'form-grid', style: { gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' } },
            field('写入阶段', h('div', {}, els.stageMode, els.stageNumber), '同一批上传的文件写入同一个阶段。'),
            field('切分长度（约 token）', els.chunkTokens, '每个原文片段的长度上限，超长单句会被强制切开。'),
            h('div', { style: { gridColumn: '1 / -1' } }, field('资料时间说明（可选）', els.timeNote, '仅作为资料的说明记录。上传时间和写入阶段只表示资料到达的顺序，都不会被当作事实发生的时间；事实的时间条件只从原文中抽取。'))),
          h('div', { class: 'row' }, h('label', { class: 'check' }, els.autoIngest, '上传后立即写入记忆'), h('span', { style: { flex: 1 } }), els.uploadButton)))));

  els.bulk = button('写入选中资料', { icon: 'play', tone: 'primary', size: 'sm', onClick: () => ingest([...state.selected]) });
  els.showOld = h('input', { type: 'checkbox', onchange: (event) => { state.showSuperseded = event.target.checked; load(); } });
  els.table = h('div', { class: 'card-body tight' });
  const listCard = h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('files', 18), h('h2', {}, '资料列表'), els.counts = h('span', { class: 'hint' }), h('span', { class: 'spacer' }),
      els.bulk, h('label', { class: 'check small' }, els.showOld, '显示已替换的旧版本'),
      button('', { icon: 'refresh', tone: 'ghost icon-only sm', title: '刷新', onClick: load })),
    els.table);
  root.append(els.fileInput, uploadCard, listCard);
  renderPills();
}

function addFiles(fileList) {
  for (const file of fileList) {
    if (!state.files.some((existing) => existing.name === file.name && existing.size === file.size)) state.files.push(file);
  }
  els.fileInput.value = '';
  renderPills();
}

function renderPills() {
  clear(els.pills);
  for (const file of state.files) {
    els.pills.append(h('span', { class: 'chip', onclick: (event) => event.stopPropagation() },
      icon('files', 12), `${file.name} · ${fmtBytes(file.size)}`,
      h('button', { class: 'btn ghost icon-only sm', style: { height: '18px', width: '18px' }, title: '移除', onclick: (event) => { event.stopPropagation(); state.files = state.files.filter((f) => f !== file); renderPills(); } }, icon('x', 12))));
  }
  els.uploadButton.disabled = !state.files.length;
}

function stageValue(modeSelect, numberInput) {
  return modeSelect.value === 'fixed' ? numberOrNull(numberInput.value) : null;
}

async function upload() {
  if (!state.files.length) return;
  const stage = stageValue(els.stageMode, els.stageNumber);
  if (els.stageMode.value === 'fixed' && !(stage >= 1)) {
    toast('请填写有效的阶段编号（正整数）。', 'error');
    return;
  }
  const form = new FormData();
  for (const file of state.files) form.append('files', file, file.name);
  form.append('stage', stage ? String(stage) : 'auto');
  form.append('time_note', els.timeNote.value.trim());
  form.append('chunk_tokens', els.chunkTokens.value || '');
  form.append('auto_ingest', els.autoIngest.checked ? 'true' : 'false');
  els.uploadButton.disabled = true;
  try {
    const result = await api.form('/api/documents', form);
    for (const error of result.errors) toast(`${error.filename}：${error.error}`, 'error', 8000);
    if (result.documents.length) toast(`已导入 ${result.documents.length} 个文件${result.job ? '，正在写入记忆' : '，请预览后写入'}`, 'success');
    if (result.job) ctx.app.trackJob(result.job);
    state.files = [];
    renderPills();
    await load();
    if (!result.job && result.documents.length === 1) showDetail(result.documents[0].id);
  } catch (error) {
    toast(error.message, 'error');
  } finally {
    els.uploadButton.disabled = !state.files.length;
  }
}

// ------------------------------------------------------------------ list
async function load() {
  try {
    state.documents = await api.get(`/api/documents${state.showSuperseded ? '?include_superseded=true' : ''}`);
  } catch (error) {
    toast(error.message, 'error');
    return;
  }
  for (const id of [...state.selected]) {
    const document = state.documents.find((d) => d.id === id);
    if (!document || document.status !== 'parsed') state.selected.delete(id);
  }
  renderTable();
}

function renderTable() {
  clear(els.table);
  const inMemory = state.documents.filter((d) => d.in_memory).length;
  els.counts.textContent = `共 ${state.documents.length} 个，已写入记忆 ${inMemory} 个`;
  els.bulk.disabled = !state.selected.size;
  els.bulk.lastChild.textContent = state.selected.size ? `写入选中资料（${state.selected.size}）` : '写入选中资料';
  if (!state.documents.length) {
    els.table.append(emptyState('files', '还没有资料', '在上方导入 TXT、Markdown、PDF 或 DOCX 文件。'));
    return;
  }
  const rows = state.documents.map((document) => {
    const selectable = document.status === 'parsed';
    const checkbox = h('input', {
      type: 'checkbox', disabled: !selectable, checked: state.selected.has(document.id),
      onclick: (event) => event.stopPropagation(),
      onchange: (event) => { if (event.target.checked) state.selected.add(document.id); else state.selected.delete(document.id); renderTable(); },
    });
    return h('tr', { class: 'clickable', onclick: () => showDetail(document.id) },
      h('td', { style: { width: '34px' } }, checkbox),
      h('td', {},
        h('div', { class: 'row', style: { gap: '6px' } },
          h('span', { class: 'doc-title' }, document.title),
          badge(FILE_TYPE[document.file_type] || document.file_type, 'outline'),
          document.version > 1 ? badge(`v${document.version}`, 'violet') : null,
          (document.warnings || []).length ? h('span', { title: document.warnings.join('\n'), style: { color: 'var(--warning)' } }, icon('alert', 14)) : null),
        h('div', { class: 'doc-sub' }, `${document.filename} · ${fmtBytes(document.size_bytes)}${document.page_count ? ` · ${document.page_count} 页` : ''}`)),
      h('td', {}, statusBadge(DOC_STATUS, document.status), document.error ? h('div', { class: 'small', style: { color: 'var(--danger)', maxWidth: '220px' }, title: document.error }, document.error.slice(0, 60)) : null),
      h('td', { class: 'num' }, document.stage ?? '—'),
      h('td', { class: 'num' }, document.failed_chunks ? h('span', {}, `${document.chunk_count} `, h('span', { style: { color: 'var(--danger)' } }, `（失败 ${document.failed_chunks}）`)) : document.chunk_count),
      h('td', { class: 'small' }, document.time_note || h('span', { class: 'muted' }, '—')),
      h('td', { class: 'small nowrap' }, fmtTime(document.uploaded_at)),
      h('td', { class: 'nowrap', onclick: (event) => event.stopPropagation() }, rowActions(document)));
  });
  els.table.append(h('div', { style: { overflowX: 'auto' } }, h('table', { class: 'table' },
    h('thead', {}, h('tr', {}, h('th', {}), h('th', {}, '资料'), h('th', {}, '状态'), h('th', { class: 'num' }, '写入阶段'), h('th', { class: 'num' }, '片段'), h('th', {}, '资料时间说明'), h('th', {}, '上传时间'), h('th', {}, '操作'))),
    h('tbody', {}, rows))));
}

function rowActions(document) {
  const busy = TRANSIENT.has(document.status);
  const actions = [button('', { icon: 'eye', tone: 'ghost icon-only sm', title: '详情与预览', onClick: () => showDetail(document.id) })];
  if (document.status === 'parsed') actions.push(button('写入', { icon: 'play', size: 'sm', tone: 'ghost', onClick: () => ingest([document.id]) }));
  if (document.in_memory && ['partial', 'failed'].includes(document.status)) actions.push(button('重试失败片段', { icon: 'refresh', size: 'sm', tone: 'ghost', onClick: () => retry(document) }));
  if (document.in_memory && !busy && document.status !== 'superseded') actions.push(button('替换', { icon: 'upload', size: 'sm', tone: 'ghost', title: '上传新版本替换', onClick: () => replaceDialog(document) }));
  if (!busy && document.status !== 'superseded') actions.push(button('', { icon: 'trash', tone: 'ghost icon-only sm', title: document.in_memory ? '从记忆中撤回并删除' : '删除', onClick: () => removeDocument(document) }));
  return h('div', { class: 'row', style: { gap: '2px', flexWrap: 'nowrap' } }, actions);
}

// ------------------------------------------------------------------ actions
async function ingest(ids, stageOverride) {
  if (!ids.length) return;
  let stage = stageOverride;
  if (stage === undefined) {
    const mode = h('select', { class: 'select' }, h('option', { value: 'auto' }, '自动：最新阶段 + 1'), h('option', { value: 'fixed' }, '指定阶段编号'));
    const number = h('input', { class: 'input', type: 'number', min: 1, placeholder: '阶段编号', hidden: true, style: { marginTop: '6px' } });
    mode.onchange = () => { number.hidden = mode.value !== 'fixed'; };
    const confirmed = await modal({
      title: `写入 ${ids.length} 份资料`,
      body: h('div', { class: 'stack' }, h('div', {}, '这些资料会作为同一个写入阶段进入记忆。抽取情景记忆痕迹需要调用远程模型，原文片段会发送给配置的服务。'), field('写入阶段', h('div', {}, mode, number))),
      confirmText: '开始写入',
      onConfirm: () => {
        stage = stageValue(mode, number);
        if (mode.value === 'fixed' && !(stage >= 1)) {
          toast('请填写有效的阶段编号。', 'error');
          return false;
        }
        return true;
      },
    });
    if (!confirmed) return;
  }
  try {
    const result = await api.post('/api/documents/ingest', { document_ids: ids, stage });
    ctx.app.trackJob(result.job);
    state.selected.clear();
    await load();
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function retry(document) {
  try {
    ctx.app.trackJob((await api.post(`/api/documents/${document.id}/retry`)).job);
    await load();
  } catch (error) {
    toast(error.message, 'error');
  }
}

async function removeDocument(document) {
  const text = document.in_memory
    ? '撤回后，只属于这份资料的原文片段及由它们支持的记忆痕迹会从记忆中删除；与其他资料共享的片段和记忆痕迹会保留。撤回会生成新的记忆版本。'
    : '这份资料尚未写入记忆，将直接删除文件和切分记录。';
  await modal({
    title: `${document.in_memory ? '撤回并删除' : '删除'}「${document.title}」`,
    body: text,
    confirmText: document.in_memory ? '撤回' : '删除',
    tone: 'danger',
    onConfirm: async () => {
      const result = await api.del(`/api/documents/${document.id}`);
      if (result.job) ctx.app.trackJob(result.job);
      if (openDrawer && openDrawer.id === document.id) openDrawer.close();
      await load();
    },
  });
}

async function replaceDialog(document) {
  const file = h('input', { type: 'file', accept: ACCEPT, class: 'input', style: { paddingTop: '4px' } });
  const mode = h('select', { class: 'select' }, h('option', { value: 'auto' }, '自动：最新阶段 + 1'), h('option', { value: 'fixed' }, '指定阶段编号'));
  const number = h('input', { class: 'input', type: 'number', min: 1, hidden: true, style: { marginTop: '6px' } });
  mode.onchange = () => { number.hidden = mode.value !== 'fixed'; };
  const note = h('input', { class: 'input', value: document.time_note || '' });
  await modal({
    title: `替换「${document.title}」为新版本`,
    body: h('div', { class: 'stack' },
      h('div', { class: 'small' }, `新版本会成为 v${document.version + 1}。与旧版本相同的片段直接复用（不再调用模型抽取）；只属于旧版本的片段会被撤回，旧版本保留为历史记录。`),
      field('新版本文件', file), field('写入阶段', h('div', {}, mode, number)), field('资料时间说明', note)),
    confirmText: '上传并替换',
    onConfirm: async () => {
      if (!file.files.length) {
        toast('请选择新版本文件。', 'error');
        return false;
      }
      const stage = stageValue(mode, number);
      const form = new FormData();
      form.append('file', file.files[0], file.files[0].name);
      form.append('stage', stage ? String(stage) : 'auto');
      form.append('time_note', note.value.trim());
      const result = await api.form(`/api/documents/${document.id}/replace`, form);
      ctx.app.trackJob(result.job);
      await load();
      return true;
    },
  });
}

// ------------------------------------------------------------------ detail drawer
async function showDetail(id) {
  if (openDrawer) openDrawer.close();
  let tab = 'chunks';
  const panel = drawer({ title: '资料详情', body: h('div', { class: 'row muted' }, icon('clock', 16), '加载中…'), onClose: () => { openDrawer = null; if (ctx.param) window.history.replaceState(null, '', '#/documents'); } });
  openDrawer = { id, close: panel.close, refresh: () => render() };

  async function render() {
    let document;
    try {
      document = await api.get(`/api/documents/${id}`);
    } catch (error) {
      clear(panel.body).append(alertBox('danger', error.message));
      return;
    }
    panel.panel.querySelector('.drawer-head h2').textContent = document.title;
    const body = clear(panel.body);
    const noteInput = h('input', { class: 'input sm', value: document.time_note || '', placeholder: '未填写', style: { maxWidth: '280px' } });
    append(body,
      h('div', { class: 'row', style: { marginBottom: '12px' } },
        statusBadge(DOC_STATUS, document.status),
        badge(FILE_TYPE[document.file_type] || document.file_type, 'outline'),
        badge(`v${document.version}`, 'violet'),
        h('span', { style: { flex: 1 } }),
        h('a', { class: 'btn sm', href: `/api/documents/${id}/file`, download: document.filename }, icon('download', 14), '下载原文件'),
        document.status === 'parsed' ? button('写入记忆', { icon: 'play', size: 'sm', tone: 'primary', onClick: () => ingest([id]) }) : null),
      document.error ? alertBox('danger', document.error) : null,
      (document.warnings || []).length ? h('div', { style: { marginTop: '8px' } }, alertBox('warning', document.warnings.join('\n'))) : null,
      h('dl', { class: 'kv', style: { margin: '14px 0' } },
        h('dt', {}, '文件'), h('dd', {}, `${document.filename}（${fmtBytes(document.size_bytes)}${document.page_count ? `，${document.page_count} 页` : ''}，${fmtNumber(document.char_count)} 字符）`),
        h('dt', {}, '写入阶段'), h('dd', {}, document.stage ?? '尚未写入'),
        h('dt', {}, '资料时间说明'), h('dd', {}, h('div', { class: 'row', style: { gap: '6px' } }, noteInput, button('保存', { size: 'sm', onClick: async () => { await api.patch(`/api/documents/${id}`, { time_note: noteInput.value }); toast('已保存', 'success'); load(); } }), h('span', { class: 'muted small' }, '仅作记录，不作为场景条件'))),
        h('dt', {}, '上传时间'), h('dd', {}, fmtTime(document.uploaded_at)),
        h('dt', {}, '写入时间'), h('dd', {}, fmtTime(document.ingested_at)),
        h('dt', {}, '切分长度'), h('dd', {}, `约 ${document.chunk_tokens} token，共 ${document.chunks.length} 个片段`)),
      document.report ? reportBlock(document.report) : null,
      tabs([['chunks', `原文片段（${document.chunks.length}）`], ['preview', '提取的文本'], ['versions', `版本（${document.versions.length}）`]], tab, (key) => { tab = key; render(); }),
      h('div', { style: { paddingTop: '14px' } }, await tabContent(document, tab)));
  }

  await render();
}

function reportBlock(report) {
  const batch = report.batch || {};
  const items = [
    ['写入片段', report.chunks_written], ['抽取失败', report.chunks_failed], ['新原文片段', batch.new_passages],
    ['新记忆痕迹', batch.new_engrams], ['新证据链接', batch.new_evidence_links], ['重复写入', batch.repeated_associations],
    ['未覆盖（空激活）', batch.coverage_failures], ['丢弃的无依据场景条件', batch.dropped_scene_conditions], ['耗时（秒）', batch.seconds !== undefined ? batch.seconds.toFixed(1) : undefined],
  ];
  return h('div', { class: 'card', style: { marginBottom: '14px', boxShadow: 'none' } },
    h('div', { class: 'card-head' }, h('h3', {}, '写入报告'), h('span', { class: 'hint' }, `阶段 ${batch.stage ?? '—'}；同批次统计`)),
    h('div', { class: 'card-body' }, h('div', { class: 'stat-grid', style: { gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' } },
      items.map(([label, value]) => h('div', { class: 'stat', style: { boxShadow: 'none', padding: '9px 12px' } }, h('div', { class: 'label' }, label), h('div', { class: 'value', style: { fontSize: '18px' } }, value ?? '—'))))));
}

async function tabContent(document, tab) {
  if (tab === 'preview') {
    try {
      const preview = await api.get(`/api/documents/${document.id}/preview`);
      return h('div', {}, preview.truncated ? alertBox('info', '仅显示前 20000 个字符。') : null, h('div', { class: 'pre small', style: { background: 'var(--surface-2)', border: '1px solid var(--border)', borderRadius: '8px', padding: '12px', marginTop: '8px' } }, preview.text));
    } catch (error) {
      return alertBox('danger', error.message);
    }
  }
  if (tab === 'versions') {
    return h('table', { class: 'table' }, h('thead', {}, h('tr', {}, h('th', {}, '版本'), h('th', {}, '文件'), h('th', {}, '状态'), h('th', {}, '写入阶段'), h('th', {}, '上传时间'))),
      h('tbody', {}, document.versions.map((version) => h('tr', { class: version.id === document.id ? 'selected' : '' },
        h('td', {}, `v${version.version}`), h('td', {}, version.filename), h('td', {}, statusBadge(DOC_STATUS, version.status)), h('td', { class: 'num' }, version.stage ?? '—'), h('td', { class: 'small' }, fmtTime(version.uploaded_at))))));
  }
  const tokens = h('input', { class: 'input sm', type: 'number', min: 64, max: 2000, value: document.chunk_tokens, style: { width: '110px' } });
  const rechunk = document.status === 'parsed'
    ? h('div', { class: 'row', style: { marginBottom: '12px' } }, h('span', { class: 'small muted' }, '调整切分长度：'), tokens, button('重新切分', { size: 'sm', icon: 'split', onClick: async () => {
      try {
        await api.post(`/api/documents/${document.id}/rechunk`, { chunk_tokens: Number(tokens.value) });
        toast('已重新切分', 'success');
        openDrawer && openDrawer.refresh();
        load();
      } catch (error) {
        toast(error.message, 'error');
      }
    } }))
    : null;
  const title = `${document.title}\n`;
  return h('div', {}, rechunk, document.chunks.map((chunk) => {
    const body = h('div', { class: 'source-body clamped' }, chunk.content.startsWith(title) ? chunk.content.slice(title.length) : chunk.content);
    body.addEventListener('click', () => body.classList.toggle('clamped'));
    const tone = { ok: ['已写入', 'success'], failed: ['抽取失败', 'danger'], pending: ['待写入', ''] }[chunk.status] || [chunk.status, ''];
    return h('div', { class: `chunk ${chunk.status === 'failed' ? 'failed' : ''}` },
      h('div', { class: 'row small', style: { gap: '8px' } },
        h('span', { class: 'mono', style: { color: 'var(--primary)' } }, `#${chunk.idx + 1}`),
        chunk.page ? h('span', { class: 'muted' }, `第 ${chunk.page} 页`) : null,
        h('span', { class: 'muted' }, `字符 ${chunk.char_start}–${chunk.char_end}`),
        h('span', { class: 'muted' }, `约 ${chunk.tokens} token`),
        h('span', { style: { flex: 1 } }),
        badge(tone[0], tone[1])),
      body);
  }));
}
