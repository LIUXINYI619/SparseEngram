// 実行ログ: the retrieval record of a question (Appendix B) and variant comparisons.
import { api } from '../api.js';
import {
  ORIGIN, PURPOSE, SCENE_FIELD, STOP_REASON, VARIANTS, alertBox, badge, button, clear, emptyState, fmtRelative, h, icon, sceneChips,
  spinner, toast, triple, usageSummary,
} from '../dom.js';
import { sourceCard } from './chat.js';

const state = { recent: [], messageId: null, payload: null };
let ctx = null;
let els = {};

export default {
  title: '実行ログ',
  subtitle: '文脈手がかり・候補の順位・判定結果・活性化位置・各回の想起結果を確認し、検索方式を比較できます',
  flush: true,
  async render(root, context) {
    ctx = context;
    state.messageId = context.param;
    els.items = h('div', { class: 'items' });
    els.compare = h('div');
    els.trace = h('div');
    root.append(h('div', { class: 'diag' },
      h('div', { class: 'diag-side' },
        h('div', { class: 'tray-head', style: { position: 'static' } }, icon('clock', 15), '最近のやり取り', h('span', { style: { flex: 1 } }), button('', { icon: 'refresh', tone: 'ghost icon-only sm', onClick: loadRecent })),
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
    els.items.append(h('div', { class: 'muted small', style: { padding: '12px' } }, 'やり取りはまだありません。「資料に質問」で質問すると、検索ごとの詳しい記録がここに表示されます。'));
    return;
  }
  for (const item of state.recent) {
    els.items.append(h('div', { class: `conv-item ${item.id === state.messageId ? 'active' : ''}`, onclick: () => ctx.app.navigate(`#/diagnostics/${item.id}`) },
      h('div', { style: { flex: 1, minWidth: 0 } },
        h('div', { class: 'title ellipsis', title: item.question }, item.question || '（質問文なし）'),
        h('div', { class: 'meta' }, `${item.mode === 'recall' ? '検索のみ' : '回答'} · ${VARIANTS[item.variant] || item.variant || ''} · ${fmtRelative(item.created_at)}`))));
  }
}

async function loadMessage() {
  clear(els.trace);
  if (!state.messageId) {
    els.trace.append(h('div', { class: 'card', style: { marginTop: '16px' } }, h('div', { class: 'card-body' }, emptyState('activity', 'やり取りを選択してください', '左側からやり取りを選ぶと、検索の詳しい記録を表示します。文脈手がかり、各回の候補順位と判定、活性化した記憶位置、支持度、モデルの呼び出し実績を確認できます。'))));
    return;
  }
  els.trace.append(h('div', { class: 'row muted', style: { marginTop: '16px' } }, spinner(), '読み込み中…'));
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
          badge(payload.mode === 'recall' ? '検索のみ' : '検索して回答', 'primary'),
          badge(VARIANTS[payload.variant] || payload.variant, payload.variant === 'full' ? '' : 'violet'),
          badge(`検索 ${(trace.rounds || []).length} 回`, ''),
          badge(`終了理由：${STOP_REASON[trace.stop_reason] || trace.stop_reason || '—'}`, ''),
          badge(`${(payload.latency_seconds || 0).toFixed(2)} 秒`, ''),
          payload.memory_version ? badge(`メモリ ${payload.memory_version}`, 'outline') : null,
          payload.llm_model ? badge(`リモートモデル ${payload.llm_model}`, 'outline') : null),
        h('div', { class: 'muted small' }, `候補数の上限 K=${settings.candidate_budget ?? '—'}、プライミングの重み λ=${settings.priming_weight ?? '—'}、検索回数の上限 ${settings.max_recall_rounds ?? '—'}、根拠の上限 ${settings.evidence_token_budget ?? '—'} トークン、手がかりの準備：${settings.cue_preparation === 'rule' ? 'ルール' : 'リモートモデル＋質問文との照合'}`),
        payload.mode === 'answer' ? h('div', {}, h('span', { class: 'muted' }, '回答：'), h('span', { class: 'strong' }, payload.answer || '（なし）')) : null,
        payload.error ? alertBox('danger', payload.error) : null)),
    h('div', { class: 'grid two' }, usageCard(payload.usage), cuesCard(trace.cues || {})),
    (trace.rounds || []).map((round) => roundCard(payload, round)),
    h('div', { class: 'card' },
      h('div', { class: 'card-head' }, icon('files', 18), h('h3', {}, `最終的な根拠（${(payload.sources || []).length} 件）`), h('span', { class: 'hint' }, '各回の根拠候補を重複除去し、共通のトークン数上限内で選択')),
      h('div', { class: 'card-body' }, (payload.sources || []).length ? payload.sources.map(sourceCard) : h('div', { class: 'muted' }, '根拠は選択されませんでした。'))));
}

function usageCard(usage) {
  const summary = usageSummary(usage);
  const rows = Object.entries((usage && usage.by_purpose) || {});
  return h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('cloud', 18), h('h3', {}, 'リモートモデルの呼び出し'), h('span', { class: 'hint' }, summary.text)),
    h('div', { class: 'card-body tight' }, rows.length
      ? h('table', { class: 'table' },
        h('thead', {}, h('tr', {}, h('th', {}, '用途'), h('th', { class: 'num' }, '回数'), h('th', { class: 'num' }, 'キャッシュヒット'), h('th', { class: 'num' }, '入力トークン数'), h('th', { class: 'num' }, '出力トークン数'))),
        h('tbody', {}, rows.map(([purpose, values]) => h('tr', {}, h('td', {}, PURPOSE[purpose] || purpose), h('td', { class: 'num' }, values.calls), h('td', { class: 'num' }, values.cache_hits), h('td', { class: 'num' }, values.prompt_tokens), h('td', { class: 'num' }, values.completion_tokens)))))
      : h('div', { class: 'card-body muted' }, '今回の検索ではリモートモデルを呼び出していません。')));
}

function cuesCard(cues) {
  const conditions = Object.entries(cues.conditions || {});
  const rejected = Object.entries(cues.rejected || {}).filter(([key]) => !key.startsWith('_'));
  return h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon('target', 18), h('h3', {}, '文脈手がかり γ(q)'), h('span', { class: 'hint' }, `g(q) = ${cues.confidence ?? 0}／取得方法：${cues.method === 'rule' ? 'ルール' : cues.method === 'rule-fallback' ? 'モデルの処理失敗によりルール方式に切り替え' : 'リモートモデル＋質問文との照合'}`)),
    h('div', { class: 'card-body stack small' },
      h('div', {}, h('div', { class: 'muted' }, '根拠のある文脈条件（プライミングのスコア計算に使用）'), conditions.length ? sceneChips(cues.conditions) : h('span', { class: 'muted' }, 'なし：質問に文脈条件の明記がないため、順位は調整していません')),
      rejected.length ? h('div', {}, h('div', { class: 'muted' }, '不採用（質問文に根拠がない、または解釈が曖昧）'), h('div', { class: 'row', style: { gap: '4px' } }, rejected.map(([key, value]) => h('span', { class: 'chip struck' }, `${SCENE_FIELD[key] || key}：${value}`)))) : null,
      (cues.objects || []).length ? h('div', {}, h('span', { class: 'muted' }, '対象：'), cues.objects.join('、')) : null,
      cues.relation ? h('div', {}, h('span', { class: 'muted' }, '関係：'), cues.relation) : null,
      cues.rejected && cues.rejected._error ? alertBox('warning', `手がかりの準備に失敗しました：${cues.rejected._error}`) : null));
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
    const move = previous === undefined ? h('span', { class: 'move-up' }, '新規') : previous > index ? h('span', { class: 'move-up' }, `↑${previous - index}`) : previous < index ? h('span', { class: 'move-down' }, `↓${index - previous}`) : h('span', { class: 'muted small' }, '—');
    const decision = conflicts.has(primedId) ? badge('文脈が矛盾', 'danger') : recognized.has(primedId) ? badge('手がかりと判定', 'success') : pool.has(primedId) ? badge('候補に追加', '') : null;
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
    h('div', { class: 'card-head' }, h('h3', {}, `${round.index} 回目`),
      badge(`候補 ${(round.candidate_pool || []).length} 件`, ''),
      badge(`手がかり ${recognized.size} 件`, recognized.size ? 'success' : ''),
      conflicts.size ? badge(`文脈の矛盾 ${conflicts.size} 件`, 'danger') : null,
      round.sparse_recall_available ? badge(`活性化位置 ${(round.activated_locations || []).length} 件`, 'violet') : badge('疎分散メモリによる連想想起なし', 'warning'),
      round.used_fallback ? badge('意味検索で補完', 'warning') : null,
      badge(`追加された原文 ${(round.new_passages || []).length} 件`, 'primary'),
      round.recognition_error ? badge('判定に失敗', 'danger', round.recognition_error) : null),
    h('div', { class: 'card-body stack' },
      round.index > 1 || (round.clues || []).length ? h('div', { class: 'small' }, h('span', { class: 'muted' }, '今回の手がかり（取得済みの原文から抽出。元の質問と文脈条件は維持）：'), (round.clues || []).map((clue) => h('span', { class: 'chip', style: { marginLeft: '4px' } }, clue))) : null,
      h('div', { class: 'small muted' }, '意味検索の順位は sim(Enc(q), z_i) で決まり、プライミング後は λ·g(q)·b(γ(q), c_i) を加算します。候補集合は、プライミング後の上位 ⌈K/2⌉ 件と意味検索の上位 ⌊K/2⌋ 件を統合して作成します。'),
      h('div', { style: { overflowX: 'auto' } }, h('table', { class: 'table rank-table' },
        h('thead', {}, h('tr', {}, h('th', { class: 'num' }, '#'), h('th', {}, '意味検索の順位'), h('th', {}, 'プライミング後の順位'), h('th', {}, '変動'), h('th', {}, '判定結果'))),
        h('tbody', {}, rows))),
      extraRecognized.length ? h('div', { class: 'small' }, h('span', { class: 'muted' }, '順位は低くても手がかりと判定された候補：'), extraRecognized.map((id) => h('div', {}, triple(labelOf(payload, id))))) : null,
      supports.length ? h('div', {},
        h('div', { class: 'strong small', style: { marginBottom: '4px' } }, '支持度の高い記憶痕跡（式7、負荷で正規化）'),
        supports.map(([id, score]) => h('div', { class: 'support-row' },
          h('div', { class: 'ellipsis' }, triple(labelOf(payload, id)), recognized.has(id) ? badge('手がかり', 'success') : badge('連想', 'violet', '直接の候補判定ではなく、共有する記憶位置を介して取得')),
          h('div', { class: 'bar violet' }, h('span', { style: { width: `${Math.max(3, (score / maxSupport) * 100)}%` } })),
          h('span', { class: 'mono small' }, Number(score).toFixed(4))))) : null,
      (round.activated_locations || []).length ? h('details', { class: 'small' }, h('summary', {}, `活性化した記憶位置 U(q)：${round.activated_locations.length} 件`), h('div', { class: 'location-chips', style: { marginTop: '6px' } }, round.activated_locations.slice(0, 300).map((j) => h('span', {}, j)))) : null));
}

// ------------------------------------------------------------------ comparison
function renderCompareForm() {
  els.question = h('input', { class: 'input', placeholder: '質問を入力して、検索方式ごとに選ばれる根拠を比較' });
  const checks = Object.entries(VARIANTS).map(([key, label]) => {
    const input = h('input', { type: 'checkbox', value: key, checked: ['full', 'no_priming', 'no_sdm', 'neither'].includes(key) });
    return { input, node: h('label', { class: 'check small' }, input, label) };
  });
  const output = h('div');
  const run = button('比較を実行', { icon: 'columns', tone: 'primary', onClick: async () => {
    const question = els.question.value.trim();
    const variants = checks.filter((check) => check.input.checked).map((check) => check.input.value);
    if (!question || !variants.length) {
      toast('質問を入力し、検索方式を1つ以上選択してください。', 'error');
      return;
    }
    run.disabled = true;
    clear(output).append(h('div', { class: 'row muted', style: { marginTop: '12px' } }, spinner(), `${variants.length} 種類の検索方式を順番に実行しています（原文検索のみ。各方式でリモートモデルを使用します）…`));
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
    h('div', { class: 'card-head' }, icon('columns', 18), h('h2', {}, '検索方式の比較'), h('span', { class: 'hint' }, '2×2の主比較と追加のアブレーション実験。すべて同じメモリと根拠のトークン数上限を使用します')),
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
    h('div', { class: 'small muted' }, `すべての検索方式で共通して選ばれた原文は ${common.length} 件です（緑色の背景）。重複率は最初の方式を基準とした Jaccard 係数で計算します。`),
    h('div', { class: 'compare' }, result.results.map((item, index) => {
      const set = sets[index];
      const union = new Set([...base, ...set]);
      const jaccard = union.size ? [...set].filter((id) => base.has(id)).length / union.size : 1;
      const usage = usageSummary(item.usage);
      return h('div', { class: 'col' },
        h('div', { class: 'col-head' },
          h('div', { class: 'strong' }, VARIANTS[item.variant] || item.variant),
          h('div', { class: 'row', style: { gap: '4px', marginTop: '6px' } },
            badge(`検索 ${item.trace.rounds.length} 回`, ''),
            badge(usage.text, 'warning', usage.detail),
            badge(`${item.latency_seconds.toFixed(2)} 秒`, ''),
            index ? badge(`重複率 ${(jaccard * 100).toFixed(0)}%`, 'primary') : badge('基準', 'primary'))),
        item.sources.length ? item.sources.map((source) => {
          const doc = source.documents[0];
          const [originText, originTone] = ORIGIN[source.origin] || [source.origin, ''];
          return h('div', { class: `item ${commonSet.has(source.passage_id) ? 'common' : ''}` },
            h('div', { class: 'row', style: { gap: '6px' } }, h('span', { class: 'mono', style: { color: 'var(--primary)' } }, `P${source.rank}`), h('span', { class: 'strong ellipsis', style: { flex: 1 } }, doc ? doc.title : '（削除済み）'), badge(originText, originTone)),
            h('div', { class: 'muted ellipsis' }, source.content.split('\n').slice(-1)[0]));
        }) : h('div', { class: 'item muted' }, '根拠は選択されませんでした'));
    })));
}
