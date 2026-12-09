// 資料管理: upload -> extract text -> preview -> split -> ingest -> report.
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
  title: '資料管理',
  subtitle: 'アップロード → テキスト抽出 → プレビュー → 分割 → メモリに登録 → 結果を確認',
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
  h('div', { class: 'title' }, 'ファイルをドロップするか、クリックして選択'),
  h('div', { class: 'muted small' }, 'TXT・Markdown・テキストを含む PDF・DOCX に対応。複数ファイルをまとめて選択できます'),
  els.pills);

  els.stageMode = h('select', { class: 'select', onchange: () => { els.stageNumber.hidden = els.stageMode.value !== 'fixed'; } },
    h('option', { value: 'auto' }, '自動：最新ステージ + 1'), h('option', { value: 'fixed' }, 'ステージ番号を指定'));
  els.stageNumber = h('input', { class: 'input', type: 'number', min: 1, placeholder: 'ステージ番号', hidden: true, style: { marginTop: '6px' } });
  els.timeNote = h('input', { class: 'input', placeholder: '例：2024年度の報告書' });
  els.chunkTokens = h('input', { class: 'input', type: 'number', min: 64, max: 2000, value: state.defaults.chunk_tokens });
  els.autoIngest = h('input', { type: 'checkbox', checked: true });
  els.uploadButton = button('アップロード', { icon: 'upload', tone: 'primary', onClick: upload });

  const uploadCard = h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('upload', 18), h('h2', {}, '資料を取り込む')),
    h('div', { class: 'card-body' },
      h('div', { class: 'grid two' },
        dropzone,
        h('div', { class: 'stack' },
          h('div', { class: 'form-grid', style: { gridTemplateColumns: 'repeat(2, minmax(0, 1fr))' } },
            field('登録ステージ', h('div', {}, els.stageMode, els.stageNumber), 'まとめてアップロードしたファイルは、同じステージに登録されます。'),
            field('分割サイズ（トークン数の目安）', els.chunkTokens, '原文チャンクの長さの上限です。1文が上限を超える場合は、文の途中で分割します。'),
            h('div', { style: { gridColumn: '1 / -1' } }, field('資料の時期に関するメモ（任意）', els.timeNote, '資料の補足情報として記録します。アップロード日時と登録ステージは取り込んだ順序を表すもので、出来事の発生日時としては扱いません。日時の条件は原文からのみ抽出します。'))),
          h('div', { class: 'row' }, h('label', { class: 'check' }, els.autoIngest, 'アップロード後すぐにメモリに登録する'), h('span', { style: { flex: 1 } }), els.uploadButton)))));

  els.bulk = button('選択した資料を登録', { icon: 'play', tone: 'primary', size: 'sm', onClick: () => ingest([...state.selected]) });
  els.showOld = h('input', { type: 'checkbox', onchange: (event) => { state.showSuperseded = event.target.checked; load(); } });
  els.table = h('div', { class: 'card-body tight' });
  const listCard = h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('files', 18), h('h2', {}, '資料一覧'), els.counts = h('span', { class: 'hint' }), h('span', { class: 'spacer' }),
      els.bulk, h('label', { class: 'check small' }, els.showOld, '差し替え済みの旧バージョンを表示'),
      button('', { icon: 'refresh', tone: 'ghost icon-only sm', title: '更新', onClick: load })),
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
      h('button', { class: 'btn ghost icon-only sm', style: { height: '18px', width: '18px' }, title: '取り除く', onclick: (event) => { event.stopPropagation(); state.files = state.files.filter((f) => f !== file); renderPills(); } }, icon('x', 12))));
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
    toast('ステージ番号は1以上の整数で入力してください。', 'error');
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
    if (result.documents.length) toast(`${result.documents.length} 件のファイルを取り込みました${result.job ? '。メモリに登録しています' : '。プレビューで内容を確認してから登録してください'}`, 'success');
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
  els.counts.textContent = `全 ${state.documents.length} 件、メモリ登録済み ${inMemory} 件`;
  els.bulk.disabled = !state.selected.size;
  els.bulk.lastChild.textContent = state.selected.size ? `選択した資料を登録（${state.selected.size}）` : '選択した資料を登録';
  if (!state.documents.length) {
    els.table.append(emptyState('files', '資料はまだありません', '上のエリアから TXT・Markdown・PDF・DOCX ファイルを取り込んでください。'));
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
        h('div', { class: 'doc-sub' }, `${document.filename} · ${fmtBytes(document.size_bytes)}${document.page_count ? ` · ${document.page_count} ページ` : ''}`)),
      h('td', {}, statusBadge(DOC_STATUS, document.status), document.error ? h('div', { class: 'small', style: { color: 'var(--danger)', maxWidth: '220px' }, title: document.error }, document.error.slice(0, 60)) : null),
      h('td', { class: 'num' }, document.stage ?? '—'),
      h('td', { class: 'num' }, document.failed_chunks ? h('span', {}, `${document.chunk_count} `, h('span', { style: { color: 'var(--danger)' } }, `（失敗 ${document.failed_chunks}）`)) : document.chunk_count),
      h('td', { class: 'small' }, document.time_note || h('span', { class: 'muted' }, '—')),
      h('td', { class: 'small nowrap' }, fmtTime(document.uploaded_at)),
      h('td', { class: 'nowrap', onclick: (event) => event.stopPropagation() }, rowActions(document)));
  });
  els.table.append(h('div', { style: { overflowX: 'auto' } }, h('table', { class: 'table' },
    h('thead', {}, h('tr', {}, h('th', {}), h('th', {}, '資料'), h('th', {}, '状態'), h('th', { class: 'num' }, '登録ステージ'), h('th', { class: 'num' }, 'チャンク'), h('th', {}, '資料の時期に関するメモ'), h('th', {}, 'アップロード日時'), h('th', {}, '操作'))),
    h('tbody', {}, rows))));
}

function rowActions(document) {
  const busy = TRANSIENT.has(document.status);
  const actions = [button('', { icon: 'eye', tone: 'ghost icon-only sm', title: '詳細・プレビュー', onClick: () => showDetail(document.id) })];
  if (document.status === 'parsed') actions.push(button('登録', { icon: 'play', size: 'sm', tone: 'ghost', onClick: () => ingest([document.id]) }));
  if (document.in_memory && ['partial', 'failed'].includes(document.status)) actions.push(button('失敗したチャンクを再試行', { icon: 'refresh', size: 'sm', tone: 'ghost', onClick: () => retry(document) }));
  if (document.in_memory && !busy && document.status !== 'superseded') actions.push(button('差し替え', { icon: 'upload', size: 'sm', tone: 'ghost', title: '新しいバージョンをアップロードして差し替え', onClick: () => replaceDialog(document) }));
  if (!busy && document.status !== 'superseded') actions.push(button('', { icon: 'trash', tone: 'ghost icon-only sm', title: document.in_memory ? 'メモリから取り除いて削除' : '削除', onClick: () => removeDocument(document) }));
  return h('div', { class: 'row', style: { gap: '2px', flexWrap: 'nowrap' } }, actions);
}

// ------------------------------------------------------------------ actions
async function ingest(ids, stageOverride) {
  if (!ids.length) return;
  let stage = stageOverride;
  if (stage === undefined) {
    const mode = h('select', { class: 'select' }, h('option', { value: 'auto' }, '自動：最新ステージ + 1'), h('option', { value: 'fixed' }, 'ステージ番号を指定'));
    const number = h('input', { class: 'input', type: 'number', min: 1, placeholder: 'ステージ番号', hidden: true, style: { marginTop: '6px' } });
    mode.onchange = () => { number.hidden = mode.value !== 'fixed'; };
    const confirmed = await modal({
      title: `${ids.length} 件の資料を登録`,
      body: h('div', { class: 'stack' }, h('div', {}, 'これらの資料は同じステージとしてメモリに登録されます。文脈を含む記憶痕跡の抽出にはリモートモデルを使用し、設定したサービスに原文チャンクを送信します。'), field('登録ステージ', h('div', {}, mode, number))),
      confirmText: '登録を開始',
      onConfirm: () => {
        stage = stageValue(mode, number);
        if (mode.value === 'fixed' && !(stage >= 1)) {
          toast('有効なステージ番号を入力してください。', 'error');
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
    ? 'この資料だけに含まれる原文チャンクと、それらを根拠とする記憶痕跡をメモリから削除します。他の資料と共有しているチャンクと記憶痕跡は残ります。削除時にメモリの新しいバージョンが作成されます。'
    : 'この資料はまだメモリに登録されていません。ファイルと分割データを削除します。';
  await modal({
    title: `「${document.title}」${document.in_memory ? 'をメモリから取り除いて削除' : 'を削除'}`,
    body: text,
    confirmText: document.in_memory ? 'メモリから削除' : '削除',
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
  const mode = h('select', { class: 'select' }, h('option', { value: 'auto' }, '自動：最新ステージ + 1'), h('option', { value: 'fixed' }, 'ステージ番号を指定'));
  const number = h('input', { class: 'input', type: 'number', min: 1, hidden: true, style: { marginTop: '6px' } });
  mode.onchange = () => { number.hidden = mode.value !== 'fixed'; };
  const note = h('input', { class: 'input', value: document.time_note || '' });
  await modal({
    title: `「${document.title}」を新しいバージョンに差し替え`,
    body: h('div', { class: 'stack' },
      h('div', { class: 'small' }, `新しいバージョンは v${document.version + 1} になります。旧バージョンと同じチャンクは再利用し、モデルによる再抽出は行いません。旧バージョンにしかないチャンクはメモリから削除し、旧バージョン自体は履歴に残します。`),
      field('新しいバージョンのファイル', file), field('登録ステージ', h('div', {}, mode, number)), field('資料の時期に関するメモ', note)),
    confirmText: 'アップロードして差し替え',
    onConfirm: async () => {
      if (!file.files.length) {
        toast('新しいバージョンのファイルを選択してください。', 'error');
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
  const panel = drawer({ title: '資料の詳細', body: h('div', { class: 'row muted' }, icon('clock', 16), '読み込み中…'), onClose: () => { openDrawer = null; if (ctx.param) window.history.replaceState(null, '', '#/documents'); } });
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
    const noteInput = h('input', { class: 'input sm', value: document.time_note || '', placeholder: '未入力', style: { maxWidth: '280px' } });
    append(body,
      h('div', { class: 'row', style: { marginBottom: '12px' } },
        statusBadge(DOC_STATUS, document.status),
        badge(FILE_TYPE[document.file_type] || document.file_type, 'outline'),
        badge(`v${document.version}`, 'violet'),
        h('span', { style: { flex: 1 } }),
        h('a', { class: 'btn sm', href: `/api/documents/${id}/file`, download: document.filename }, icon('download', 14), '元のファイルをダウンロード'),
        document.status === 'parsed' ? button('メモリに登録', { icon: 'play', size: 'sm', tone: 'primary', onClick: () => ingest([id]) }) : null),
      document.error ? alertBox('danger', document.error) : null,
      (document.warnings || []).length ? h('div', { style: { marginTop: '8px' } }, alertBox('warning', document.warnings.join('\n'))) : null,
      h('dl', { class: 'kv', style: { margin: '14px 0' } },
        h('dt', {}, 'ファイル'), h('dd', {}, `${document.filename}（${fmtBytes(document.size_bytes)}${document.page_count ? `、${document.page_count} ページ` : ''}、${fmtNumber(document.char_count)} 文字）`),
        h('dt', {}, '登録ステージ'), h('dd', {}, document.stage ?? '未登録'),
        h('dt', {}, '資料の時期に関するメモ'), h('dd', {}, h('div', { class: 'row', style: { gap: '6px' } }, noteInput, button('保存', { size: 'sm', onClick: async () => { await api.patch(`/api/documents/${id}`, { time_note: noteInput.value }); toast('保存しました', 'success'); load(); } }), h('span', { class: 'muted small' }, '記録用です。文脈条件には使用しません'))),
        h('dt', {}, 'アップロード日時'), h('dd', {}, fmtTime(document.uploaded_at)),
        h('dt', {}, '登録日時'), h('dd', {}, fmtTime(document.ingested_at)),
        h('dt', {}, '分割サイズ'), h('dd', {}, `約 ${document.chunk_tokens} トークン、全 ${document.chunks.length} チャンク`)),
      document.report ? reportBlock(document.report) : null,
      tabs([['chunks', `原文チャンク（${document.chunks.length} 件）`], ['preview', '抽出したテキスト'], ['versions', `バージョン（${document.versions.length}）`]], tab, (key) => { tab = key; render(); }),
      h('div', { style: { paddingTop: '14px' } }, await tabContent(document, tab)));
  }

  await render();
}

function reportBlock(report) {
  const batch = report.batch || {};
  const items = [
    ['登録チャンク数', report.chunks_written], ['抽出失敗', report.chunks_failed], ['新規原文チャンク', batch.new_passages],
    ['新規記憶痕跡', batch.new_engrams], ['新規根拠リンク', batch.new_evidence_links], ['重複登録', batch.repeated_associations],
    ['未カバー（活性化なし）', batch.coverage_failures], ['根拠がなく除外した文脈条件', batch.dropped_scene_conditions], ['所要時間（秒）', batch.seconds !== undefined ? batch.seconds.toFixed(1) : undefined],
  ];
  return h('div', { class: 'card', style: { marginBottom: '14px', boxShadow: 'none' } },
    h('div', { class: 'card-head' }, h('h3', {}, '登録結果'), h('span', { class: 'hint' }, `ステージ ${batch.stage ?? '—'}／同じバッチ内の集計`)),
    h('div', { class: 'card-body' }, h('div', { class: 'stat-grid', style: { gridTemplateColumns: 'repeat(3, minmax(0, 1fr))' } },
      items.map(([label, value]) => h('div', { class: 'stat', style: { boxShadow: 'none', padding: '9px 12px' } }, h('div', { class: 'label' }, label), h('div', { class: 'value', style: { fontSize: '18px' } }, value ?? '—'))))));
}

async function tabContent(document, tab) {
  if (tab === 'preview') {
    try {
      const preview = await api.get(`/api/documents/${document.id}/preview`);
      return h('div', {}, preview.truncated ? alertBox('info', '先頭の20,000文字のみ表示しています。') : null, h('div', { class: 'pre small', style: { background: 'var(--surface-2)', border: '1px solid var(--border)', borderRadius: '8px', padding: '12px', marginTop: '8px' } }, preview.text));
    } catch (error) {
      return alertBox('danger', error.message);
    }
  }
  if (tab === 'versions') {
    return h('table', { class: 'table' }, h('thead', {}, h('tr', {}, h('th', {}, 'バージョン'), h('th', {}, 'ファイル'), h('th', {}, '状態'), h('th', {}, '登録ステージ'), h('th', {}, 'アップロード日時'))),
      h('tbody', {}, document.versions.map((version) => h('tr', { class: version.id === document.id ? 'selected' : '' },
        h('td', {}, `v${version.version}`), h('td', {}, version.filename), h('td', {}, statusBadge(DOC_STATUS, version.status)), h('td', { class: 'num' }, version.stage ?? '—'), h('td', { class: 'small' }, fmtTime(version.uploaded_at))))));
  }
  const tokens = h('input', { class: 'input sm', type: 'number', min: 64, max: 2000, value: document.chunk_tokens, style: { width: '110px' } });
  const rechunk = document.status === 'parsed'
    ? h('div', { class: 'row', style: { marginBottom: '12px' } }, h('span', { class: 'small muted' }, '分割サイズを変更：'), tokens, button('再分割', { size: 'sm', icon: 'split', onClick: async () => {
      try {
        await api.post(`/api/documents/${document.id}/rechunk`, { chunk_tokens: Number(tokens.value) });
        toast('再分割しました', 'success');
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
    const tone = { ok: ['登録済み', 'success'], failed: ['抽出失敗', 'danger'], pending: ['登録待ち', ''] }[chunk.status] || [chunk.status, ''];
    return h('div', { class: `chunk ${chunk.status === 'failed' ? 'failed' : ''}` },
      h('div', { class: 'row small', style: { gap: '8px' } },
        h('span', { class: 'mono', style: { color: 'var(--primary)' } }, `#${chunk.idx + 1}`),
        chunk.page ? h('span', { class: 'muted' }, `${chunk.page} ページ`) : null,
        h('span', { class: 'muted' }, `文字位置 ${chunk.char_start}–${chunk.char_end}`),
        h('span', { class: 'muted' }, `約 ${chunk.tokens} トークン`),
        h('span', { style: { flex: 1 } }),
        badge(tone[0], tone[1])),
      body);
  }));
}
