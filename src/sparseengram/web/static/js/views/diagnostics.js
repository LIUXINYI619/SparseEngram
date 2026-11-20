// 运行诊断: the retrieval record of a question (Appendix B) and variant comparisons.
import { api } from '../api.js';
import {
  ORIGIN, PURPOSE, STOP_REASON, VARIANTS, alertBox, badge, button, clear, emptyState, fmtRelative, h, icon, sceneChips,
  spinner, toast, triple, usageSummary,
} from '../dom.js';
import { sourceCard } from './chat.js';

const state = { recent: [], messageId: null, payload: null };
let ctx = null;
let els = {};

export default {
  title: '运行诊断',
  subtitle: '情境线索、候选排序、识别结果、激活位置与各轮召回；可对比不同检索变体',
  flush: true,
  async render(root, context) {
    ctx = context;
    state.messageId = context.param;
    els.items = h('div', { class: 'items' });
    els.compare = h('div');
    els.trace = h('div');
    root.append(h('div', { class: 'diag' },
      h('div', { class: 'diag-side' },
        h('div', { class: 'tray-head', style: { position: 'static' } }, icon('clock', 15), '最近的问答', h('span', { style: { flex: 1 } }), button('', { icon: 'refresh', tone: 'ghost icon-only sm', onClick: loadRecent })),
        els.items),
      h('div', { class: 'diag-main' }, els.compare, els.trace)));
    renderCompareForm();
    await loadRecent();
    await loadMessage();
  },
  async update(param) {
    state.messageId = param;
    renderRecent();
    await loadMessage();
  },
};

// ------------------------------------------------------------------ recent questions
async function loadRecent() {
  try {
    state.recent = await api.get('/api/diagnostics/recent?limit=50');
  } catch (error) {
    toast(error.message, 'error');
  }
  renderRecent();
}

function renderRecent() {
  clear(els.items);
  if (!state.recent.length) {
    els.items.append(h('div', { class: 'muted small', style: { padding: '12px' } }, '还没有问答记录。在“知识问答”中提问后，这里会列出每次检索的完整记录。'));
    return;
  }
  for (const item of state.recent) {
    els.items.append(h('div', { class: `conv-item ${item.id === state.messageId ? 'active' : ''}`, onclick: () => ctx.app.navigate(`#/diagnostics/${item.id}`) },
      h('div', { style: { flex: 1, minWidth: 0 } },
        h('div', { class: 'title ellipsis', title: item.question }, item.question || '（无问题文本）'),
        h('div', { class: 'meta' }, `${item.mode === 'recall' ? '仅检索' : '回答'} · ${VARIANTS[item.variant] || item.variant || ''} · ${fmtRelative(item.created_at)}`))));
  }
}

async function loadMessage() {
  clear(els.trace);
  if (!state.messageId) {
    els.trace.append(h('div', { class: 'card', style: { marginTop: '16px' } }, h('div', { class: 'card-body' }, emptyState('activity', '选择一次问答', '左侧列出最近的问答。选中后显示这次检索的完整记录：情境线索、每一轮的候选排序与识别、激活的存储位置、支持度，以及实际的模型调用。'))));
    return;
  }
  els.trace.append(h('div', { class: 'row muted', style: { marginTop: '16px' } }, spinner(), '加载中…'));
  try {
    const message = await api.get(`/api/messages/${state.messageId}`);
    state.payload = message.payload;
    els.question.value = state.payload.question || '';
    clear(els.trace).append(renderTrace(state.payload));
  } catch (error) {
    clear(els.trace).append(alertBox('danger', error.message));
  }
}

// ------------------------------------------------------------------ trace
function labelOf(payload, id) {
  return (payload.engram_labels || {})[id];
}

function renderTrace(payload) {
  const trace = payload.trace || {};
  const settings = payload.retrieval_settings || {};
  return h('div', { class: 'stack', style: { marginTop: '16px', gap: '16px' } },
    h('div', { class: 'card' },
      h('div', { class: 'card-head' }, icon('activity', 18), h('h2', { class: 'ellipsis' }, payload.question)),
      h('div', { class: 'card-body stack' },
        h('div', { class: 'row' },
          badge(payload.mode === 'recall' ? '仅检索' : '检索并回答', 'primary'),
          badge(VARIANTS[payload.variant] || payload.variant, payload.variant === 'full' ? '' : 'violet'),
          badge(`${(trace.rounds || []).length} 轮`, ''),
          badge(`结束：${STOP_REASON[trace.stop_reason] || trace.stop_reason || '—'}`, ''),
          badge(`${(payload.latency_seconds || 0).toFixed(2)} 秒`, ''),
          payload.memory_version ? badge(`记忆 ${payload.memory_version}`, 'outline') : null,
          payload.llm_model ? badge(`远程模型 ${payload.llm_model}`, 'outline') : null),
        h('div', { class: 'muted small' }, `候选预算 K=${settings.candidate_budget ?? '—'}，启动权重 λ=${settings.priming_weight ?? '—'}，轮数上限 ${settings.max_recall_rounds ?? '—'}，证据预算 ${settings.evidence_token_budget ?? '—'} token，线索准备：${settings.cue_preparation === 'rule' ? '规则' : '远程模型 + 问题原文校验'}`),
        payload.mode === 'answer' ? h('div', {}, h('span', { class: 'muted' }, '答案：'), h('span', { class: 'strong' }, payload.answer || '（无）')) : null,
        payload.error ? alertBox('danger', payload.error) : null)),
    h('div', { class: 'grid two' }, usageCard(payload.usage), cuesCard(trace.cues || {})),
    (trace.rounds || []).map((round) => roundCard(payload, round)),
    h('div', { class: 'card' },
      h('div', { class: 'card-head' }, icon('files', 18), h('h3', {}, `最终证据（${(payload.sources || []).length} 段）`), h('span', { class: 'hint' }, '在统一 token 预算内从各轮去重后的证据池中选出')),
      h('div', { class: 'card-body' }, (payload.sources || []).length ? payload.sources.map(sourceCard) : h('div', { class: 'muted' }, '没有选出证据。'))));
}

function usageCard(usage) {
  const summary = usageSummary(usage);
  const rows = Object.entries((usage && usage.by_purpose) || {});
  return h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('cloud', 18), h('h3', {}, '远程模型调用'), h('span', { class: 'hint' }, summary.text)),
    h('div', { class: 'card-body tight' }, rows.length
      ? h('table', { class: 'table' },
        h('thead', {}, h('tr', {}, h('th', {}, '用途'), h('th', { class: 'num' }, '次数'), h('th', { class: 'num' }, '缓存命中'), h('th', { class: 'num' }, '输入 token'), h('th', { class: 'num' }, '输出 token'))),
        h('tbody', {}, rows.map(([purpose, values]) => h('tr', {}, h('td', {}, PURPOSE[purpose] || purpose), h('td', { class: 'num' }, values.calls), h('td', { class: 'num' }, values.cache_hits), h('td', { class: 'num' }, values.prompt_tokens), h('td', { class: 'num' }, values.completion_tokens)))))
      : h('div', { class: 'card-body muted' }, '这次检索没有调用远程模型。')));
}

function cuesCard(cues) {
  const conditions = Object.entries(cues.conditions || {});
  const rejected = Object.entries(cues.rejected || {}).filter(([key]) => !key.startsWith('_'));
  return h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('target', 18), h('h3', {}, '情境线索 γ(q)'), h('span', { class: 'hint' }, `g(q) = ${cues.confidence ?? 0}；来源：${cues.method === 'rule' ? '规则' : cues.method === 'rule-fallback' ? '模型失败，改用规则' : '远程模型 + 问题原文校验'}`)),
    h('div', { class: 'card-body stack small' },
      h('div', {}, h('div', { class: 'muted' }, '可靠的场景条件（参与启动打分）'), conditions.length ? sceneChips(cues.conditions) : h('span', { class: 'muted' }, '无：问题没有明确写出场景条件，排序不做调整')),
      rejected.length ? h('div', {}, h('div', { class: 'muted' }, '未采用（问题原文中没有依据或有歧义）'), h('div', { class: 'row', style: { gap: '4px' } }, rejected.map(([key, value]) => h('span', { class: 'chip struck' }, `${key}：${value}`)))) : null,
      (cues.objects || []).length ? h('div', {}, h('span', { class: 'muted' }, '对象：'), cues.objects.join('、')) : null,
      cues.relation ? h('div', {}, h('span', { class: 'muted' }, '关系：'), cues.relation) : null,
      cues.rejected && cues.rejected._error ? alertBox('warning', `线索准备失败：${cues.rejected._error}`) : null));
}

function roundCard(payload, round) {
  const pool = new Set(round.candidate_pool || []);
  const recognized = new Set(round.recognized || []);
  const conflicts = new Set(round.conflicts || []);
  const semanticIndex = new Map((round.semantic_rank || []).map((id, index) => [id, index]));
  const limit = Math.min(12, (round.primed_rank || []).length);
  const rows = [];
  for (let index = 0; index < limit; index += 1) {
    const primedId = round.primed_rank[index];
    const semanticId = round.semantic_rank[index];
    const previous = semanticIndex.get(primedId);
    const move = previous === undefined ? h('span', { class: 'move-up' }, '新进') : previous > index ? h('span', { class: 'move-up' }, `↑${previous - index}`) : previous < index ? h('span', { class: 'move-down' }, `↓${index - previous}`) : h('span', { class: 'muted small' }, '—');
    const decision = conflicts.has(primedId) ? badge('场景冲突', 'danger') : recognized.has(primedId) ? badge('识别为线索', 'success') : pool.has(primedId) ? badge('进入候选池', '') : null;
    rows.push(h('tr', {},
      h('td', { class: 'num muted' }, index + 1),
      h('td', { class: 'small' }, triple(labelOf(payload, semanticId))),
      h('td', { class: 'small' }, triple(labelOf(payload, primedId)), ' ', sceneChips(labelOf(payload, primedId) && labelOf(payload, primedId).scene)),
      h('td', {}, move),
      h('td', {}, decision)));
  }
  const supports = Object.entries(round.support_scores || {}).slice(0, 10);
  const maxSupport = supports.length ? supports[0][1] : 1;
  const extraRecognized = [...recognized].filter((id) => !(round.primed_rank || []).slice(0, limit).includes(id));
  return h('div', { class: 'round' },
    h('div', { class: 'card-head' }, h('h3', {}, `第 ${round.index} 轮`),
      badge(`候选 ${(round.candidate_pool || []).length}`, ''),
      badge(`识别 ${recognized.size}`, recognized.size ? 'success' : ''),
      conflicts.size ? badge(`场景冲突 ${conflicts.size}`, 'danger') : null,
      round.sparse_recall_available ? badge(`激活位置 ${(round.activated_locations || []).length}`, 'violet') : badge('未进行稀疏联想回忆', 'warning'),
      round.used_fallback ? badge('使用语义兜底', 'warning') : null,
      badge(`新增原文 ${(round.new_passages || []).length}`, 'primary'),
      round.recognition_error ? badge('识别失败', 'danger', round.recognition_error) : null),
    h('div', { class: 'card-body stack' },
      round.index > 1 || (round.clues || []).length ? h('div', { class: 'small' }, h('span', { class: 'muted' }, '本轮线索（来自已检索的原文；原问题与其场景条件保持不变）：'), (round.clues || []).map((clue) => h('span', { class: 'chip', style: { marginLeft: '4px' } }, clue))) : null,
      h('div', { class: 'small muted' }, '语义排序为 sim(Enc(q), z_i)；启动后排序加上 λ·g(q)·b(γ(q), c_i)。候选池由前 ⌈K/2⌉ 个启动候选和前 ⌊K/2⌋ 个语义候选合并而成。'),
      h('div', { style: { overflowX: 'auto' } }, h('table', { class: 'table rank-table' },
        h('thead', {}, h('tr', {}, h('th', { class: 'num' }, '#'), h('th', {}, '语义排序'), h('th', {}, '启动后排序'), h('th', {}, '变化'), h('th', {}, '识别结果'))),
        h('tbody', {}, rows))),
      extraRecognized.length ? h('div', { class: 'small' }, h('span', { class: 'muted' }, '排名靠后但被识别为线索的候选：'), extraRecognized.map((id) => h('div', {}, triple(labelOf(payload, id))))) : null,
      supports.length ? h('div', {},
        h('div', { class: 'strong small', style: { marginBottom: '4px' } }, '支持度最高的记忆痕迹（公式 7，负载归一化）'),
        supports.map(([id, score]) => h('div', { class: 'support-row' },
          h('div', { class: 'ellipsis' }, triple(labelOf(payload, id)), recognized.has(id) ? badge('线索', 'success') : badge('联想', 'violet', '由共享存储位置带出，未直接被识别')),
          h('div', { class: 'bar violet' }, h('span', { style: { width: `${Math.max(3, (score / maxSupport) * 100)}%` } })),
          h('span', { class: 'mono small' }, Number(score).toFixed(4))))) : null,
      (round.activated_locations || []).length ? h('details', { class: 'small' }, h('summary', {}, `激活的存储位置 U(q)：${round.activated_locations.length} 个`), h('div', { class: 'location-chips', style: { marginTop: '6px' } }, round.activated_locations.slice(0, 300).map((j) => h('span', {}, j)))) : null));
}

// ------------------------------------------------------------------ comparison
function renderCompareForm() {
  els.question = h('input', { class: 'input', placeholder: '输入一个问题，比较不同检索变体选出的证据' });
  const checks = Object.entries(VARIANTS).map(([key, label]) => {
    const input = h('input', { type: 'checkbox', value: key, checked: ['full', 'no_priming', 'no_sdm', 'neither'].includes(key) });
    return { input, node: h('label', { class: 'check small' }, input, label) };
  });
  const output = h('div');
  const run = button('运行对比', { icon: 'columns', tone: 'primary', onClick: async () => {
    const question = els.question.value.trim();
    const variants = checks.filter((check) => check.input.checked).map((check) => check.input.value);
    if (!question || !variants.length) {
      toast('请输入问题并至少选择一个变体。', 'error');
      return;
    }
    run.disabled = true;
    clear(output).append(h('div', { class: 'row muted', style: { marginTop: '12px' } }, spinner(), `依次运行 ${variants.length} 个变体（仅检索，每个变体都会调用远程模型）…`));
    try {
      const result = await api.post('/api/diagnostics/compare', { question, variants });
      clear(output).append(compareView(result));
    } catch (error) {
      clear(output).append(alertBox('danger', error.message));
    } finally {
      run.disabled = false;
    }
  } });
  els.compare.append(h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('columns', 18), h('h2', {}, '检索变体对比'), h('span', { class: 'hint' }, '2×2 主比较与其他消融；所有变体使用同一份记忆和相同的证据预算')),
    h('div', { class: 'card-body stack' },
      h('div', { class: 'row', style: { flexWrap: 'nowrap' } }, els.question, run),
      h('div', { class: 'row' }, checks.map((check) => check.node)),
      output)));
}

function compareView(result) {
  const sets = result.results.map((item) => new Set(item.sources.map((source) => source.passage_id)));
  const common = sets.length ? [...sets[0]].filter((id) => sets.every((set) => set.has(id))) : [];
  const commonSet = new Set(common);
  const base = sets[0] || new Set();
  return h('div', { class: 'stack', style: { marginTop: '6px' } },
    h('div', { class: 'small muted' }, `所有变体共同选出 ${common.length} 段原文（绿色底色）。重合度以第一个变体为基准计算 Jaccard。`),
    h('div', { class: 'compare' }, result.results.map((item, index) => {
      const set = sets[index];
      const union = new Set([...base, ...set]);
      const jaccard = union.size ? [...set].filter((id) => base.has(id)).length / union.size : 1;
      const usage = usageSummary(item.usage);
      return h('div', { class: 'col' },
        h('div', { class: 'col-head' },
          h('div', { class: 'strong' }, VARIANTS[item.variant] || item.variant),
          h('div', { class: 'row', style: { gap: '4px', marginTop: '6px' } },
            badge(`${item.trace.rounds.length} 轮`, ''),
            badge(usage.text, 'warning', usage.detail),
            badge(`${item.latency_seconds.toFixed(2)} 秒`, ''),
            index ? badge(`重合 ${(jaccard * 100).toFixed(0)}%`, 'primary') : badge('基准', 'primary'))),
        item.sources.length ? item.sources.map((source) => {
          const doc = source.documents[0];
          const [originText, originTone] = ORIGIN[source.origin] || [source.origin, ''];
          return h('div', { class: `item ${commonSet.has(source.passage_id) ? 'common' : ''}` },
            h('div', { class: 'row', style: { gap: '6px' } }, h('span', { class: 'mono', style: { color: 'var(--primary)' } }, `P${source.rank}`), h('span', { class: 'strong ellipsis', style: { flex: 1 } }, doc ? doc.title : '（已撤回）'), badge(originText, originTone)),
            h('div', { class: 'muted ellipsis' }, source.content.split('\n').slice(-1)[0]));
        }) : h('div', { class: 'item muted' }, '没有选出证据'));
    })));
}
