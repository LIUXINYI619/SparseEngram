// メモリを探す: four-field scene engrams, their supporting passages, conflicts, versions and address diagnostics.
import { api, query } from '../api.js';
import {
  SCENE_FIELD, alertBox, append, badge, button, clear, emptyState, fmtNumber, fmtTime, h, icon, sceneChips, spinner, tabs, toast, triple,
} from '../dom.js';

const state = { tab: 'engrams', q: '', scene: 'any', flag: 'all', offset: 0, limit: 40, selected: null, report: null };
let ctx = null;
let els = {};
let unsubscribe = null;

export default {
  title: 'メモリを探す',
  subtitle: '主体・関係・対象・文脈条件と、その根拠となる原文や疎アドレスを確認できます',
  async render(root, context) {
    ctx = context;
    state.selected = context.param || null;
    els.stats = h('div', { class: 'stat-grid four' });
    els.tabs = h('div');
    els.content = h('div', { style: { paddingTop: '16px' } });
    root.append(els.stats, h('div', { class: 'card', style: { marginTop: '16px' } }, els.tabs, h('div', { class: 'card-body' }, els.content)));
    context.actions.append(button('更新', { icon: 'refresh', onClick: refresh }));
    unsubscribe = ctx.app.on('job-finished', refresh);
    await refresh();
  },
  async update(param) {
    state.selected = param;
    state.tab = 'engrams';
    renderTabs();
    await renderContent();
  },
  destroy() {
    if (unsubscribe) unsubscribe();
  },
};

async function refresh() {
  try {
    state.report = await api.get('/api/memory/report');
  } catch (error) {
    clear(els.stats).append(alertBox('danger', error.message));
    return;
  }
  renderStats();
  renderTabs();
  await renderContent();
}

function stat(label, value, foot, iconName) {
  return h('div', { class: 'stat' }, h('div', { class: 'label' }, iconName ? icon(iconName, 14) : null, label), h('div', { class: 'value' }, value), foot ? h('div', { class: 'foot' }, foot) : null);
}

function renderStats() {
  const r = state.report;
  const load = r.location_load || {};
  clear(els.stats).append(
    stat('記憶痕跡', fmtNumber(r.engrams), `出典数 平均 ${fmtNumber(r.mean_sources_per_engram, 2)} 件`, 'nodes'),
    stat('原文チャンク', fmtNumber(r.passages), `根拠リンク ${fmtNumber(r.evidence_links)}`, 'files'),
    stat('記憶の関連付け', fmtNumber(r.stored_associations), `使用中の記憶位置 ${fmtNumber(load.used_locations)} / ${fmtNumber(load.locations)} 件`, 'database'),
    stat('平均活性化位置数', fmtNumber(r.mean_activation, 1), `ランダムアドレスでの期待値 ${fmtNumber(r.expected_random_activation, 1)}／半径 ρ=${r.settings ? r.settings.radius : '—'}`, 'target'),
    stat('記憶位置の負荷', `${fmtNumber(load.p50_load, 0)} / ${fmtNumber(load.p90_load, 0)} / ${fmtNumber(load.max_load)}`, '中央値 / P90 / 最大値', 'layers'),
    stat('カバーされていない記憶痕跡', fmtNumber(r.uncovered_engrams), '活性化する記憶位置がないため、意味検索のみ可能', 'alert'),
    stat('文脈上の矛盾', fmtNumber(r.conflict_groups), '同じ文脈で肯定・否定が相反する記述', 'scale'),
    stat('現在のバージョン', r.version ? r.version.name : '—', r.version ? `${r.version.label || ''} · ${fmtTime(r.version.committed_at)}` : '', 'branch'));
}

function renderTabs() {
  replaceTabs();
}

function replaceTabs() {
  clear(els.tabs).append(tabs([['engrams', '記憶痕跡'], ['conflicts', '文脈上の矛盾'], ['versions', 'バージョン履歴'], ['diagnostic', 'アドレス診断']], state.tab, async (key) => {
    state.tab = key;
    replaceTabs();
    await renderContent();
  }));
}

async function renderContent() {
  clear(els.content);
  if (state.tab === 'conflicts') return renderConflicts();
  if (state.tab === 'versions') return renderVersions();
  if (state.tab === 'diagnostic') return renderDiagnostic();
  return renderEngrams();
}

// ------------------------------------------------------------------ engrams
async function renderEngrams() {
  const search = h('input', { class: 'input', placeholder: '主体・関係・対象・文脈条件を検索', value: state.q, style: { maxWidth: '320px' } });
  const sceneFilter = h('select', { class: 'select', style: { width: '140px' } }, [['any', 'すべての文脈'], ['with', '文脈条件あり'], ['without', '文脈の指定なし']].map(([value, label]) => h('option', { value, selected: value === state.scene }, label)));
  const flagFilter = h('select', { class: 'select', style: { width: '150px' } }, [['all', 'すべて'], ['conflict', '文脈に矛盾あり'], ['uncovered', '未カバー（活性化なし）']].map(([value, label]) => h('option', { value, selected: value === state.flag }, label)));
  const apply = () => { state.q = search.value.trim(); state.scene = sceneFilter.value; state.flag = flagFilter.value; state.offset = 0; loadList(); };
  search.addEventListener('keydown', (event) => { if (event.key === 'Enter') apply(); });
  sceneFilter.addEventListener('change', apply);
  flagFilter.addEventListener('change', apply);
  els.list = h('div');
  els.detail = h('div');
  els.content.append(
    h('div', { class: 'row', style: { marginBottom: '12px' } }, icon('search', 16), search, sceneFilter, flagFilter, button('検索', { onClick: apply })),
    h('div', { class: 'split' }, h('div', {}, els.list), h('div', { class: 'card', style: { boxShadow: 'none', position: 'sticky', top: '0' } }, els.detail)));
  await loadList();
  await renderDetail();
}

async function loadList() {
  clear(els.list).append(h('div', { class: 'row muted' }, spinner(), '読み込み中…'));
  let page;
  try {
    page = await api.get(`/api/memory/engrams${query({ q: state.q, scene: state.scene, flag: state.flag, offset: state.offset, limit: state.limit })}`);
  } catch (error) {
    clear(els.list).append(alertBox('danger', error.message));
    return;
  }
  clear(els.list);
  if (!page.total) {
    els.list.append(emptyState('nodes', '一致する記憶痕跡はありません', state.report && state.report.engrams ? 'キーワードや絞り込み条件を変えてみてください。' : '資料を登録すると、抽出された4項目からなる記憶痕跡がここに表示されます。'));
    return;
  }
  const rows = page.items.map((item) => h('tr', { class: `clickable ${item.id === state.selected ? 'selected' : ''}`, onclick: () => ctx.app.navigate(`#/memory/${item.id}`) },
    h('td', {}, triple(item)),
    h('td', {}, sceneChips(item.scene)),
    h('td', { class: 'num' }, item.sources),
    h('td', { class: 'num' }, item.coverage_failure ? badge('なし', 'danger', '活性化する記憶位置がありません') : item.activated),
    h('td', { class: 'num' }, item.first_stage ?? '—')));
  els.list.append(
    h('div', { class: 'scroll-panel', style: { border: '1px solid var(--border)', borderRadius: '8px' } }, h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, h('th', {}, '主体 · 関係 · 対象'), h('th', {}, '文脈'), h('th', { class: 'num' }, '出典'), h('th', { class: 'num' }, '活性化位置'), h('th', { class: 'num' }, 'ステージ'))),
      h('tbody', {}, rows))),
    h('div', { class: 'row', style: { marginTop: '10px' } },
      h('span', { class: 'muted small' }, `全 ${page.total} 件中 ${page.offset + 1}～${page.offset + page.items.length} 件を表示`),
      h('span', { style: { flex: 1 } }),
      button('前へ', { size: 'sm', disabled: page.offset === 0, onClick: () => { state.offset = Math.max(0, state.offset - state.limit); loadList(); } }),
      button('次へ', { size: 'sm', disabled: page.offset + page.items.length >= page.total, onClick: () => { state.offset += state.limit; loadList(); } })));
}

async function renderDetail() {
  clear(els.detail);
  if (!state.selected) {
    els.detail.append(h('div', { class: 'card-body' }, emptyState('eye', '記憶痕跡を選択してください', '4つの項目、根拠となる原文、活性化した記憶位置、記憶位置の共有が多い近傍の記憶痕跡を確認できます。')));
    return;
  }
  els.detail.append(h('div', { class: 'card-body row muted' }, spinner(), '読み込み中…'));
  let detail;
  try {
    detail = await api.get(`/api/memory/engrams/${state.selected}`);
  } catch (error) {
    clear(els.detail).append(h('div', { class: 'card-body' }, alertBox('warning', error.message)));
    return;
  }
  const scene = Object.entries(detail.scene || {}).filter(([, value]) => value);
  append(clear(els.detail),
    h('div', { class: 'card-head' }, h('h3', {}, '記憶痕跡の詳細'), h('span', { class: 'spacer' }), h('span', { class: 'mono muted', title: detail.engram_id }, detail.engram_id.slice(0, 18) + '…')),
    h('div', { class: 'card-body stack' },
      h('div', { class: 'engram-fields' },
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '主体 u'), h('div', { class: 'v' }, detail.subject)),
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '関係 r'), h('div', { class: 'v', style: { color: 'var(--violet)' } }, detail.relation)),
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '対象 v'), h('div', { class: 'v' }, detail.target)),
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '文脈 c'), scene.length ? h('div', { class: 'row', style: { gap: '4px', marginTop: '3px' } }, scene.map(([key, value]) => h('span', { class: 'chip scene' }, `${SCENE_FIELD[key] || key}：${value}`))) : h('div', { class: 'muted small' }, '原文に適用条件の記載はありません'))),
      h('dl', { class: 'kv' },
        h('dt', {}, '初回登録ステージ'), h('dd', {}, detail.first_stage ?? '—'),
        h('dt', {}, '活性化した記憶位置'), h('dd', {}, detail.coverage_failure ? badge('活性化する記憶位置がありません（カバー失敗）。意味検索でのみ取得できます', 'danger') : `${detail.activated_count} 件`)),
      detail.activated_locations.length ? h('div', { class: 'location-chips', title: '記憶位置の番号 j ∈ A(x)' }, detail.activated_locations.slice(0, 60).map((j) => h('span', {}, j)), detail.activated_count > 60 ? h('span', {}, `+${detail.activated_count - 60}`) : null) : null,
      h('div', { class: 'divider' }),
      h('div', { class: 'strong' }, `根拠となる原文（${detail.evidence.length}）`),
      detail.evidence.map((link) => {
        const doc = link.documents[0];
        const prefix = doc ? `${doc.title}\n` : null;
        const text = prefix && link.content.startsWith(prefix) ? link.content.slice(prefix.length) : link.content;
        const body = h('div', { class: 'source-body clamped' }, text);
        body.addEventListener('click', () => body.classList.toggle('clamped'));
        return h('div', { class: 'source' },
          h('div', { class: 'source-head' },
            doc ? h('a', { href: `#/documents/${doc.document_id}`, class: 'strong' }, doc.title, doc.version > 1 ? ` v${doc.version}` : '') : h('span', { class: 'muted' }, '（出典資料の記録を参照できません）'),
            doc && doc.page ? h('span', { class: 'muted' }, `${doc.page} ページ`) : null,
            h('span', { class: 'muted' }, `登録ステージ ${link.stage}`),
            link.documents.length > 1 ? h('span', { class: 'muted' }, `出典 ${link.documents.length} 件`) : null,
            h('span', { style: { flex: 1 } }),
            h('span', { class: 'mono muted', title: '文脈ID：事実の背景と、出典内の記述を関連付けます' }, link.scene_id.slice(0, 14))),
          body);
      }),
      h('div', { class: 'divider' }),
      h('div', { class: 'strong' }, '記憶位置を共有する近傍の記憶痕跡'),
      h('div', { class: 'muted small' }, 'この記憶痕跡の活性化位置を U(q) として、式7で支持度を計算します。値はアドレスの近さを表し、事実の正しさを示すものではありません。'),
      detail.neighbours.length
        ? detail.neighbours.map((item) => {
          const max = detail.neighbours[0].support || 1;
          return h('div', { class: 'support-row', style: { cursor: 'pointer' }, onclick: () => ctx.app.navigate(`#/memory/${item.id}`) },
            h('div', { class: 'ellipsis' }, triple(item)),
            h('div', { class: 'bar violet' }, h('span', { style: { width: `${Math.max(4, (item.support / max) * 100)}%` } })),
            h('span', { class: 'mono small' }, item.support.toFixed(4)));
        })
        : h('div', { class: 'muted small' }, '記憶位置を共有する他の記憶痕跡はありません。')));
}

// ------------------------------------------------------------------ conflicts
async function renderConflicts() {
  let groups;
  try {
    groups = await api.get('/api/memory/conflicts');
  } catch (error) {
    els.content.append(alertBox('danger', error.message));
    return;
  }
  els.content.append(alertBox('info', '同じ文脈に肯定と否定の記述がある場合は、それぞれの根拠とともに両方を保存します。自動的に上書きすることはありません。日時や場所が異なる記述は別の文脈として扱い、矛盾とはみなしません。'));
  if (!groups.length) {
    els.content.append(emptyState('check', '文脈上の矛盾はありません', '現在のメモリには、同じ文脈で互いに矛盾する記述はありません。'));
    return;
  }
  for (const group of groups) {
    const list = (ids, label, tone) => h('div', { class: 'stack' }, h('div', {}, badge(label, tone)), ids.map((id) => h('a', { href: `#/memory/${id}`, class: 'source', style: { display: 'block' } }, triple(group.labels[id]), ' ', sceneChips(group.labels[id] && group.labels[id].scene))));
    els.content.append(h('div', { class: 'card', style: { boxShadow: 'none', marginTop: '12px' } },
      h('div', { class: 'card-body grid two' }, list(group.affirmed, '肯定の記述', 'success'), list(group.negated, '否定の記述', 'danger'))));
  }
}

// ------------------------------------------------------------------ versions
async function renderVersions() {
  let versions;
  try {
    versions = await api.get('/api/memory/versions');
  } catch (error) {
    els.content.append(alertBox('danger', error.message));
    return;
  }
  els.content.append(
    alertBox('info', '登録・削除・差し替え・再構築のたびに、メモリ全体の新しいバージョンを作成します。書き込みと検証が完了してから、現在のバージョンを切り替えます。タスクの失敗・キャンセル・アプリの中断時には、直前の完全なバージョンを維持します。標準では最新の3バージョンを保存します。'),
    h('table', { class: 'table', style: { marginTop: '12px' } },
      h('thead', {}, h('tr', {}, h('th', {}, 'バージョン'), h('th', {}, '操作'), h('th', {}, '確定日時'), h('th', { class: 'num' }, '記憶痕跡'), h('th', { class: 'num' }, '原文チャンク'), h('th', { class: 'num' }, '記憶の関連付け'), h('th', { class: 'num' }, '最新ステージ'))),
      h('tbody', {}, versions.map((version) => {
        const counts = (version.details && version.details.counts) || {};
        return h('tr', { class: version.current ? 'selected' : '' },
          h('td', {}, h('span', { class: 'mono' }, version.name), version.current ? badge('現在', 'primary') : null),
          h('td', {}, version.label || '—'),
          h('td', { class: 'small' }, fmtTime(version.committed_at)),
          h('td', { class: 'num' }, counts.engrams ?? '—'),
          h('td', { class: 'num' }, counts.passages ?? '—'),
          h('td', { class: 'num' }, counts.stored_associations ?? '—'),
          h('td', { class: 'num' }, counts.latest_stage ?? '—'));
      }))));
}

// ------------------------------------------------------------------ address diagnostic
async function renderDiagnostic() {
  const pairs = h('input', { class: 'input', type: 'number', min: 10, max: 5000, value: 1000, style: { width: '120px' } });
  const result = h('div', { style: { marginTop: '14px' } });
  const run = async () => {
    clear(result).append(h('div', { class: 'row muted' }, spinner(), '計算中…'));
    try {
      const data = await api.post('/api/memory/diagnostic', { max_pairs: Number(pairs.value) || 1000 });
      clear(result).append(diagnosticResult(data));
    } catch (error) {
      clear(result).append(alertBox('danger', error.message));
    }
  };
  els.content.append(
    alertBox('info', '記憶痕跡間の意味類似度と、二値アドレスの重なりを比較します（4.3節）。疎分散メモリによる連想想起が機能するには、意味が近い記憶痕跡が十分な頻度で記憶位置を共有する必要があります。この前提を満たさない場合、最終的な正答率だけでは問題の所在を特定できません。'),
    h('div', { class: 'row', style: { marginTop: '12px' } }, h('span', { class: 'small' }, '各グループの最大サンプル数'), pairs, h('span', { class: 'small' }, 'ペア'), button('アドレス診断を実行', { icon: 'play', tone: 'primary', onClick: run })),
    result);
}

function diagnosticResult(data) {
  if (!data.groups) return alertBox('warning', '診断には、アドレスが登録された記憶痕跡が2件以上必要です。');
  const names = { scene_variant: '文脈のみ異なる', related: '関連あり（出典またはエンティティを共有）', unrelated: '関連なし（ランダム抽出）' };
  const value = (number, digits = 3) => (number === undefined || number === null || Number.isNaN(number) ? '—' : Number(number).toFixed(digits));
  return h('div', { class: 'stack' },
    h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, h('th', {}, '記憶痕跡のペア'), h('th', { class: 'num' }, '件数'), h('th', { class: 'num' }, '平均意味類似度'), h('th', { class: 'num' }, '平均アドレス重複度'), h('th', { class: 'num' }, '記憶位置の平均 Jaccard 係数'), h('th', { class: 'num' }, '記憶位置を1つ以上共有する割合'))),
      h('tbody', {}, Object.entries(data.groups).map(([key, group]) => h('tr', {},
        h('td', {}, names[key] || key), h('td', { class: 'num' }, group.pairs), h('td', { class: 'num' }, value(group.mean_cosine)),
        h('td', { class: 'num' }, value(group.mean_address_overlap)), h('td', { class: 'num' }, value(group.mean_location_jaccard)), h('td', { class: 'num' }, value(group.share_any_location)))))),
    h('dl', { class: 'kv' },
      h('dt', {}, '意味類似度とアドレス重複度の相関（Spearman）'), h('dd', {}, value(data.spearman_cosine_vs_address_overlap)),
      h('dt', {}, '意味類似度と記憶位置の Jaccard 係数の相関（Spearman）'), h('dd', {}, value(data.spearman_cosine_vs_location_jaccard)),
      h('dt', {}, '診断対象の記憶痕跡数'), h('dd', {}, data.engrams)));
}
