// 记忆探索: four-field scene engrams, their supporting passages, conflicts, versions and address diagnostics.
import { api, query } from '../api.js';
import {
  SCENE_FIELD, alertBox, append, badge, button, clear, emptyState, fmtNumber, fmtTime, h, icon, sceneChips, spinner, tabs, toast, triple,
} from '../dom.js';

const state = { tab: 'engrams', q: '', scene: 'any', flag: 'all', offset: 0, limit: 40, selected: null, report: null };
let ctx = null;
let els = {};
let unsubscribe = null;

export default {
  title: '记忆探索',
  subtitle: '主体、关系、目标、场景条件，以及支持它们的原文和稀疏地址',
  async render(root, context) {
    ctx = context;
    state.selected = context.param || null;
    els.stats = h('div', { class: 'stat-grid four' });
    els.tabs = h('div');
    els.content = h('div', { style: { paddingTop: '16px' } });
    root.append(els.stats, h('div', { class: 'card', style: { marginTop: '16px' } }, els.tabs, h('div', { class: 'card-body' }, els.content)));
    context.actions.append(button('刷新', { icon: 'refresh', onClick: refresh }));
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
    stat('记忆痕迹', fmtNumber(r.engrams), `平均 ${fmtNumber(r.mean_sources_per_engram, 2)} 个来源`, 'nodes'),
    stat('原文片段', fmtNumber(r.passages), `证据链接 ${fmtNumber(r.evidence_links)}`, 'files'),
    stat('存储关联', fmtNumber(r.stored_associations), `${fmtNumber(load.used_locations)} / ${fmtNumber(load.locations)} 个位置被使用`, 'database'),
    stat('平均激活位置', fmtNumber(r.mean_activation, 1), `随机地址期望 ${fmtNumber(r.expected_random_activation, 1)}；半径 ρ=${r.settings ? r.settings.radius : '—'}`, 'target'),
    stat('位置负载', `${fmtNumber(load.p50_load, 0)} / ${fmtNumber(load.p90_load, 0)} / ${fmtNumber(load.max_load)}`, '中位数 / P90 / 最大', 'layers'),
    stat('未覆盖记忆痕迹', fmtNumber(r.uncovered_engrams), '激活集合为空，仅可语义检索', 'alert'),
    stat('情境冲突', fmtNumber(r.conflict_groups), '同一场景下极性相反的陈述', 'scale'),
    stat('当前版本', r.version ? r.version.name : '—', r.version ? `${r.version.label || ''} · ${fmtTime(r.version.committed_at)}` : '', 'branch'));
}

function renderTabs() {
  replaceTabs();
}

function replaceTabs() {
  clear(els.tabs).append(tabs([['engrams', '记忆痕迹'], ['conflicts', '情境冲突'], ['versions', '版本历史'], ['diagnostic', '地址诊断']], state.tab, async (key) => {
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
  const search = h('input', { class: 'input', placeholder: '搜索主体、关系、目标或场景条件', value: state.q, style: { maxWidth: '320px' } });
  const sceneFilter = h('select', { class: 'select', style: { width: '140px' } }, [['any', '全部场景'], ['with', '有场景条件'], ['without', '场景未说明']].map(([value, label]) => h('option', { value, selected: value === state.scene }, label)));
  const flagFilter = h('select', { class: 'select', style: { width: '150px' } }, [['all', '全部'], ['conflict', '处于情境冲突'], ['uncovered', '未覆盖（空激活）']].map(([value, label]) => h('option', { value, selected: value === state.flag }, label)));
  const apply = () => { state.q = search.value.trim(); state.scene = sceneFilter.value; state.flag = flagFilter.value; state.offset = 0; loadList(); };
  search.addEventListener('keydown', (event) => { if (event.key === 'Enter') apply(); });
  sceneFilter.addEventListener('change', apply);
  flagFilter.addEventListener('change', apply);
  els.list = h('div');
  els.detail = h('div');
  els.content.append(
    h('div', { class: 'row', style: { marginBottom: '12px' } }, icon('search', 16), search, sceneFilter, flagFilter, button('搜索', { onClick: apply })),
    h('div', { class: 'split' }, h('div', {}, els.list), h('div', { class: 'card', style: { boxShadow: 'none', position: 'sticky', top: '0' } }, els.detail)));
  await loadList();
  await renderDetail();
}

async function loadList() {
  clear(els.list).append(h('div', { class: 'row muted' }, spinner(), '加载中…'));
  let page;
  try {
    page = await api.get(`/api/memory/engrams${query({ q: state.q, scene: state.scene, flag: state.flag, offset: state.offset, limit: state.limit })}`);
  } catch (error) {
    clear(els.list).append(alertBox('danger', error.message));
    return;
  }
  clear(els.list);
  if (!page.total) {
    els.list.append(emptyState('nodes', '没有匹配的记忆痕迹', state.report && state.report.engrams ? '换个关键词或筛选条件试试。' : '写入资料后，抽取出的四字段情景记忆痕迹会出现在这里。'));
    return;
  }
  const rows = page.items.map((item) => h('tr', { class: `clickable ${item.id === state.selected ? 'selected' : ''}`, onclick: () => ctx.app.navigate(`#/memory/${item.id}`) },
    h('td', {}, triple(item)),
    h('td', {}, sceneChips(item.scene)),
    h('td', { class: 'num' }, item.sources),
    h('td', { class: 'num' }, item.coverage_failure ? badge('空', 'danger', '激活集合为空') : item.activated),
    h('td', { class: 'num' }, item.first_stage ?? '—')));
  els.list.append(
    h('div', { class: 'scroll-panel', style: { border: '1px solid var(--border)', borderRadius: '8px' } }, h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, h('th', {}, '主体 · 关系 · 目标'), h('th', {}, '场景项'), h('th', { class: 'num' }, '来源'), h('th', { class: 'num' }, '激活位置'), h('th', { class: 'num' }, '阶段'))),
      h('tbody', {}, rows))),
    h('div', { class: 'row', style: { marginTop: '10px' } },
      h('span', { class: 'muted small' }, `共 ${page.total} 条，显示 ${page.offset + 1}–${page.offset + page.items.length}`),
      h('span', { style: { flex: 1 } }),
      button('上一页', { size: 'sm', disabled: page.offset === 0, onClick: () => { state.offset = Math.max(0, state.offset - state.limit); loadList(); } }),
      button('下一页', { size: 'sm', disabled: page.offset + page.items.length >= page.total, onClick: () => { state.offset += state.limit; loadList(); } })));
}

async function renderDetail() {
  clear(els.detail);
  if (!state.selected) {
    els.detail.append(h('div', { class: 'card-body' }, emptyState('eye', '选择一条记忆痕迹', '查看它的四个字段、支持它的原文、激活的存储位置，以及共享位置最多的相邻记忆痕迹。')));
    return;
  }
  els.detail.append(h('div', { class: 'card-body row muted' }, spinner(), '加载中…'));
  let detail;
  try {
    detail = await api.get(`/api/memory/engrams/${state.selected}`);
  } catch (error) {
    clear(els.detail).append(h('div', { class: 'card-body' }, alertBox('warning', error.message)));
    return;
  }
  const scene = Object.entries(detail.scene || {}).filter(([, value]) => value);
  append(clear(els.detail),
    h('div', { class: 'card-head' }, h('h3', {}, '记忆痕迹详情'), h('span', { class: 'spacer' }), h('span', { class: 'mono muted', title: detail.engram_id }, detail.engram_id.slice(0, 18) + '…')),
    h('div', { class: 'card-body stack' },
      h('div', { class: 'engram-fields' },
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '主体项 u'), h('div', { class: 'v' }, detail.subject)),
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '关系项 r'), h('div', { class: 'v', style: { color: 'var(--violet)' } }, detail.relation)),
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '目标项 v'), h('div', { class: 'v' }, detail.target)),
        h('div', { class: 'engram-field' }, h('div', { class: 'k' }, '场景项 c'), scene.length ? h('div', { class: 'row', style: { gap: '4px', marginTop: '3px' } }, scene.map(([key, value]) => h('span', { class: 'chip scene' }, `${SCENE_FIELD[key] || key}：${value}`))) : h('div', { class: 'muted small' }, '原文没有说明适用条件'))),
      h('dl', { class: 'kv' },
        h('dt', {}, '首次写入阶段'), h('dd', {}, detail.first_stage ?? '—'),
        h('dt', {}, '激活存储位置'), h('dd', {}, detail.coverage_failure ? badge('激活集合为空（覆盖失败），只能通过语义检索找到', 'danger') : `${detail.activated_count} 个`)),
      detail.activated_locations.length ? h('div', { class: 'location-chips', title: '存储位置编号 j ∈ A(x)' }, detail.activated_locations.slice(0, 60).map((j) => h('span', {}, j)), detail.activated_count > 60 ? h('span', {}, `+${detail.activated_count - 60}`) : null) : null,
      h('div', { class: 'divider' }),
      h('div', { class: 'strong' }, `支持原文（${detail.evidence.length}）`),
      detail.evidence.map((link) => {
        const doc = link.documents[0];
        const prefix = doc ? `${doc.title}\n` : null;
        const text = prefix && link.content.startsWith(prefix) ? link.content.slice(prefix.length) : link.content;
        const body = h('div', { class: 'source-body clamped' }, text);
        body.addEventListener('click', () => body.classList.toggle('clamped'));
        return h('div', { class: 'source' },
          h('div', { class: 'source-head' },
            doc ? h('a', { href: `#/documents/${doc.document_id}`, class: 'strong' }, doc.title, doc.version > 1 ? ` v${doc.version}` : '') : h('span', { class: 'muted' }, '（来源资料记录不可用）'),
            doc && doc.page ? h('span', { class: 'muted' }, `第 ${doc.page} 页`) : null,
            h('span', { class: 'muted' }, `写入阶段 ${link.stage}`),
            link.documents.length > 1 ? h('span', { class: 'muted' }, `共 ${link.documents.length} 个来源`) : null,
            h('span', { style: { flex: 1 } }),
            h('span', { class: 'mono muted', title: '场景标识：把这条事实的背景与它在该来源中的表述关联起来' }, link.scene_id.slice(0, 14))),
          body);
      }),
      h('div', { class: 'divider' }),
      h('div', { class: 'strong' }, '共享存储位置的相邻记忆痕迹'),
      h('div', { class: 'muted small' }, '以这条记忆痕迹的激活位置作为 U(q)，按公式 7 计算支持度。数值反映地址邻近，不代表事实为真。'),
      detail.neighbours.length
        ? detail.neighbours.map((item) => {
          const max = detail.neighbours[0].support || 1;
          return h('div', { class: 'support-row', style: { cursor: 'pointer' }, onclick: () => ctx.app.navigate(`#/memory/${item.id}`) },
            h('div', { class: 'ellipsis' }, triple(item)),
            h('div', { class: 'bar violet' }, h('span', { style: { width: `${Math.max(4, (item.support / max) * 100)}%` } })),
            h('span', { class: 'mono small' }, item.support.toFixed(4)));
        })
        : h('div', { class: 'muted small' }, '没有共享存储位置的其他记忆痕迹。')));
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
  els.content.append(alertBox('info', '同一场景下肯定与否定的陈述会同时保留，并附带各自的证据，不会静默覆盖。不同时间、地点的陈述属于不同场景，不算冲突。'));
  if (!groups.length) {
    els.content.append(emptyState('check', '没有情境冲突', '当前记忆中没有同一场景下互相矛盾的陈述。'));
    return;
  }
  for (const group of groups) {
    const list = (ids, label, tone) => h('div', { class: 'stack' }, h('div', {}, badge(label, tone)), ids.map((id) => h('a', { href: `#/memory/${id}`, class: 'source', style: { display: 'block' } }, triple(group.labels[id]), ' ', sceneChips(group.labels[id] && group.labels[id].scene))));
    els.content.append(h('div', { class: 'card', style: { boxShadow: 'none', marginTop: '12px' } },
      h('div', { class: 'card-body grid two' }, list(group.affirmed, '肯定陈述', 'success'), list(group.negated, '否定陈述', 'danger'))));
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
    alertBox('info', '每次写入、撤回、替换或重建都会生成一个完整的新版本：先写入并校验，再切换为当前版本。任务失败、被取消或程序中断时，记忆保持在上一个完整版本。默认保留最近 3 个版本。'),
    h('table', { class: 'table', style: { marginTop: '12px' } },
      h('thead', {}, h('tr', {}, h('th', {}, '版本'), h('th', {}, '操作'), h('th', {}, '提交时间'), h('th', { class: 'num' }, '记忆痕迹'), h('th', { class: 'num' }, '原文片段'), h('th', { class: 'num' }, '存储关联'), h('th', { class: 'num' }, '最新阶段'))),
      h('tbody', {}, versions.map((version) => {
        const counts = (version.details && version.details.counts) || {};
        return h('tr', { class: version.current ? 'selected' : '' },
          h('td', {}, h('span', { class: 'mono' }, version.name), version.current ? badge('当前', 'primary') : null),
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
    clear(result).append(h('div', { class: 'row muted' }, spinner(), '计算中…'));
    try {
      const data = await api.post('/api/memory/diagnostic', { max_pairs: Number(pairs.value) || 1000 });
      clear(result).append(diagnosticResult(data));
    } catch (error) {
      clear(result).append(alertBox('danger', error.message));
    }
  };
  els.content.append(
    alertBox('info', '比较记忆痕迹之间的语义相似度与二值地址重叠（4.3 节）。语义相近的记忆痕迹需要足够频繁地共享存储位置，稀疏联想回忆才有效；如果这一前提不成立，端到端准确率无法说明问题出在哪里。'),
    h('div', { class: 'row', style: { marginTop: '12px' } }, h('span', { class: 'small' }, '每组最多抽样'), pairs, h('span', { class: 'small' }, '对'), button('运行地址诊断', { icon: 'play', tone: 'primary', onClick: run })),
    result);
}

function diagnosticResult(data) {
  if (!data.groups) return alertBox('warning', data.note || '记忆痕迹太少，无法诊断。');
  const names = { scene_variant: '仅场景不同', related: '相关（共享来源或实体）', unrelated: '无关（随机抽样）' };
  const value = (number, digits = 3) => (number === undefined || number === null || Number.isNaN(number) ? '—' : Number(number).toFixed(digits));
  return h('div', { class: 'stack' },
    h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, h('th', {}, '记忆痕迹对'), h('th', { class: 'num' }, '数量'), h('th', { class: 'num' }, '平均语义相似度'), h('th', { class: 'num' }, '平均地址重叠'), h('th', { class: 'num' }, '平均位置 Jaccard'), h('th', { class: 'num' }, '共享任一位置的比例'))),
      h('tbody', {}, Object.entries(data.groups).map(([key, group]) => h('tr', {},
        h('td', {}, names[key] || key), h('td', { class: 'num' }, group.pairs), h('td', { class: 'num' }, value(group.mean_cosine)),
        h('td', { class: 'num' }, value(group.mean_address_overlap)), h('td', { class: 'num' }, value(group.mean_location_jaccard)), h('td', { class: 'num' }, value(group.share_any_location)))))),
    h('dl', { class: 'kv' },
      h('dt', {}, '语义相似度 vs 地址重叠（Spearman）'), h('dd', {}, value(data.spearman_cosine_vs_address_overlap)),
      h('dt', {}, '语义相似度 vs 位置 Jaccard（Spearman）'), h('dd', {}, value(data.spearman_cosine_vs_location_jaccard)),
      h('dt', {}, '参与诊断的记忆痕迹'), h('dd', {}, data.engrams)));
}
