// 資料に質問: questions, answers, reference passages and chat history.
import { api } from '../api.js';
import {
  ORIGIN, SCENE_FIELD, SCENE_LABEL, STOP_REASON, VARIANTS, alertBox, badge, button, clear, emptyState, fmtRelative, fmtTime,
  h, icon, modal, segmented, spinner, statusBadge, toast, truncate, usageSummary,
} from '../dom.js';

const state = { conversations: [], conversationId: null, mode: 'answer', variant: 'full', busy: false };
let ctx = null;
let els = {};
let unsubscribe = null;

export default {
  title: '資料に質問',
  subtitle: 'ローカルメモリの資料をもとに回答し、根拠となる原文を表示します',
  flush: true,
  async render(root, context) {
    ctx = context;
    state.conversationId = context.param;
    build(root);
    unsubscribe = ctx.app.on('status', renderBanner);
    renderBanner(ctx.app.status);
    await Promise.all([loadConversations(), loadMessages()]);
  },
  async update(param) {
    state.conversationId = param;
    renderConversations();
    await loadMessages();
  },
  destroy() {
    if (unsubscribe) unsubscribe();
  },
};

// ------------------------------------------------------------------ layout
function build(root) {
  els.convItems = h('div', { class: 'conv-items' });
  els.banner = h('div', { class: 'stack', style: { padding: '0 28px', maxWidth: '976px', margin: '14px auto 0', width: '100%' } });
  els.messages = h('div', { class: 'messages-inner' });
  els.scroller = h('div', { class: 'messages' }, els.messages);
  els.input = h('textarea', {
    class: 'textarea',
    rows: 2,
    placeholder: '質問を入力してください。Enter で送信、Shift+Enter で改行できます。日時や場所などの条件も指定できます。例：「2024年の Atlas プロジェクトの担当者は誰ですか？」',
    onkeydown: (event) => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        send();
      }
    },
  });
  els.modeHint = h('span', { class: 'muted small' });
  els.send = button('送信', { icon: 'send', tone: 'primary', onClick: send });
  const variantSelect = h('select', { class: 'select sm', style: { width: '170px' }, title: '検索方式（比較実験用）', onchange: (event) => { state.variant = event.target.value; } },
    Object.entries(VARIANTS).map(([key, label]) => h('option', { value: key, selected: key === state.variant }, label)));
  const composer = h('div', { class: 'composer' }, h('div', { class: 'composer-inner' },
    els.input,
    h('div', { class: 'bar-row' },
      segmented([['answer', '検索して回答'], ['recall', '原文検索のみ']], state.mode, (mode) => { state.mode = mode; renderModeHint(); }),
      variantSelect,
      els.modeHint,
      h('span', { style: { flex: 1 } }),
      els.send)));
  renderModeHint();

  root.append(h('div', { class: 'chat' },
    h('div', { class: 'conv-list' },
      h('div', { class: 'head' }, button('新しいチャット', { icon: 'plus', tone: 'primary', onClick: () => ctx.app.navigate('#/chat') })),
      els.convItems),
    h('div', { class: 'chat-main' }, els.banner, els.scroller, composer)));
}

function renderModeHint() {
  els.modeHint.textContent = state.mode === 'recall'
    ? '原文検索のみの場合も、文脈手がかりの準備・候補の判定・手がかりの拡張にリモートモデルを使用します'
    : '';
}

function renderBanner(status) {
  if (!els.banner) return;
  clear(els.banner);
  if (!status) return;
  if (status.memory.error) els.banner.append(alertBox('danger', status.memory.error));
  if (status.encoder.state === 'loading' || status.encoder.state === 'not_loaded') els.banner.append(alertBox('info', '意味エンコーダーを読み込んでいます。読み込みが完了すると検索できます。'));
  if (status.encoder.state === 'error') els.banner.append(alertBox('danger', h('span', {}, `意味エンコーダーを読み込めませんでした：${status.encoder.error}。`, h('a', { href: '#/settings' }, 'モデル設定を開く'))));
  if (!status.llm.available) els.banner.append(alertBox('warning', h('span', {}, `リモートの大規模言語モデルを利用できません（${status.llm.reason}）。原文は検索できますが、回答の生成や候補の判定はできません。`, h('a', { href: '#/settings' }, 'リモートモデルを設定'))));
  if (!status.memory.error && status.memory.passages === 0) els.banner.append(alertBox('info', h('span', {}, 'メモリに資料が登録されていません。', h('a', { href: '#/documents' }, '資料をアップロード'), 'して、登録が完了したら質問してください。')));
}

// ------------------------------------------------------------------ conversations
async function loadConversations() {
  try {
    state.conversations = await api.get('/api/conversations');
  } catch (error) {
    toast(error.message, 'error');
  }
  renderConversations();
}

function renderConversations() {
  clear(els.convItems);
  if (!state.conversations.length) {
    els.convItems.append(h('div', { class: 'muted small', style: { padding: '14px' } }, 'チャット履歴はありません。'));
    return;
  }
  for (const conversation of state.conversations) {
    els.convItems.append(h('div', {
      class: `conv-item ${conversation.id === state.conversationId ? 'active' : ''}`,
      onclick: () => ctx.app.navigate(`#/chat/${conversation.id}`),
    },
    icon('chat', 15),
    h('div', { style: { flex: 1, minWidth: 0 } },
      h('div', { class: 'title ellipsis', title: conversation.title }, conversation.title),
      h('div', { class: 'meta' }, `質問 ${conversation.questions} 件 · ${fmtRelative(conversation.updated_at)}`)),
    button('', { icon: 'edit', tone: 'ghost icon-only sm del', title: '名前を変更', onClick: (event) => { event.stopPropagation(); rename(conversation); } }),
    button('', { icon: 'trash', tone: 'ghost icon-only sm del', title: 'チャットを削除', onClick: (event) => { event.stopPropagation(); remove(conversation); } })));
  }
}

async function rename(conversation) {
  const input = h('input', { class: 'input', value: conversation.title });
  await modal({
    title: 'チャット名を変更',
    body: input,
    confirmText: '保存',
    onConfirm: async () => {
      await api.patch(`/api/conversations/${conversation.id}`, { title: input.value.trim() || conversation.title });
      await loadConversations();
    },
  });
}

async function remove(conversation) {
  await modal({
    title: 'チャットを削除',
    body: `「${conversation.title}」とすべてのやり取りを削除しますか？メモリ内の資料はそのまま残ります。`,
    confirmText: '削除',
    tone: 'danger',
    onConfirm: async () => {
      await api.del(`/api/conversations/${conversation.id}`);
      if (state.conversationId === conversation.id) ctx.app.navigate('#/chat');
      await loadConversations();
    },
  });
}

// ------------------------------------------------------------------ messages
async function loadMessages() {
  clear(els.messages);
  if (!state.conversationId) {
    els.messages.append(welcome());
    return;
  }
  let messages = [];
  try {
    messages = await api.get(`/api/conversations/${state.conversationId}/messages`);
  } catch (error) {
    toast(error.message, 'error');
  }
  for (const message of messages) els.messages.append(message.role === 'user' ? userBubble(message.content) : assistantCard(message));
  scrollToEnd();
}

function welcome() {
  return h('div', { class: 'card', style: { marginTop: '24px' } }, h('div', { class: 'card-body' },
    emptyState('chat', 'ローカルメモリの資料に質問してみましょう',
      h('div', { class: 'stack', style: { maxWidth: '560px', margin: '0 auto', textAlign: 'left' } },
        h('div', {}, '質問すると、文脈手がかりの準備 → 意味検索と候補の判定 → 疎分散メモリによる連想想起の順に処理します。必要に応じて検索を繰り返し、原文をもとに回答します。'),
        h('div', {}, '回答の下に、参照した原文（出典資料・ページ・登録ステージ）とリモートモデルの呼び出し回数を表示します。「検索の流れ」を開くと、各回の処理を確認できます。'),
        h('div', { class: 'muted small' }, '質問に日時・場所・段階を明記すると、文脈手がかりとして使われ、条件に合う記録が優先されます。明記されていない条件は推測しません。')))));
}

function userBubble(text) {
  return h('div', { class: 'msg-user' }, text);
}

function scrollToEnd() {
  requestAnimationFrame(() => { els.scroller.scrollTop = els.scroller.scrollHeight; });
}

function stripTitle(content, documents) {
  const title = documents && documents[0] && documents[0].title;
  return title && content.startsWith(`${title}\n`) ? content.slice(title.length + 1) : content;
}

export function sourceCard(source) {
  const documents = source.documents || [];
  const first = documents[0];
  const body = h('div', { class: 'source-body clamped' }, stripTitle(source.content, documents));
  body.addEventListener('click', () => body.classList.toggle('clamped'));
  const [originText, originTone] = ORIGIN[source.origin] || [source.origin, ''];
  return h('div', { class: 'source' },
    h('div', { class: 'source-head' },
      h('span', { class: 'tag' }, `P${source.rank}`),
      first
        ? h('span', { class: 'strong' }, icon('files', 13), ` ${first.title}`, first.version > 1 ? ` v${first.version}` : '')
        : h('span', { class: 'muted' }, '（出典資料は削除済みです）'),
      first && first.page ? h('span', { class: 'muted' }, `${first.page} ページ`) : null,
      source.stage ? h('span', { class: 'muted' }, `登録ステージ ${source.stage}`) : null,
      documents.length > 1 ? h('span', { class: 'muted', title: documents.slice(1).map((d) => d.title).join('、') }, `ほか ${documents.length - 1} 件の出典`) : null,
      first && first.time_note ? h('span', { class: 'chip', title: '資料の時期に関するメモ（記録用。文脈条件には使用しません）' }, `資料の時期：${first.time_note}`) : null,
      h('span', { style: { flex: 1 } }),
      source.scene_label ? statusBadge(SCENE_LABEL, source.scene_label) : null,
      badge(originText, originTone, 'この原文が根拠候補に追加された経路'),
      h('span', { class: 'mono muted', title: '支持度（分散メモリからの想起）または意味類似度スコア（補完検索）' }, source.score.toFixed(4))),
    body);
}

function processSummary(payload) {
  const trace = payload.trace || {};
  const cues = trace.cues || {};
  const conditions = Object.entries(cues.conditions || {});
  const rejected = Object.entries(cues.rejected || {}).filter(([key]) => !key.startsWith('_'));
  const rows = (trace.rounds || []).map((round) => h('li', {},
    `${round.index} 回目：候補 ${round.candidate_pool.length} 件、手がかりと判定 ${round.recognized.length} 件`,
    round.conflicts.length ? `、文脈の矛盾 ${round.conflicts.length} 件` : '',
    round.sparse_recall_available ? `、活性化した記憶位置 ${round.activated_locations.length} 件` : '、疎分散メモリによる連想想起なし',
    round.used_fallback ? '（意味検索で補完）' : '',
    `、追加された原文 ${round.new_passages.length} 件`,
    round.clues.length ? `／手がかり：${round.clues.join('、')}` : ''));
  const usage = usageSummary(payload.usage);
  return h('div', { class: 'stack small' },
    h('div', { class: 'row' }, h('span', { class: 'muted' }, '文脈手がかり：'),
      conditions.length ? conditions.map(([key, value]) => h('span', { class: 'chip scene' }, `${SCENE_FIELD[key] || key}：${value}`)) : h('span', { class: 'muted' }, '質問に文脈条件の明記がないため、順位は調整していません'),
      rejected.map(([key, value]) => h('span', { class: 'chip struck', title: '質問中に根拠がないため不採用' }, `${SCENE_FIELD[key] || key}：${value}`))),
    h('ul', { style: { margin: 0, paddingLeft: '18px' } }, rows),
    h('div', {}, h('span', { class: 'muted' }, '終了理由：'), STOP_REASON[trace.stop_reason] || trace.stop_reason || '—'),
    h('div', { class: 'pre muted' }, usage.detail),
    h('div', {}, h('a', { href: `#/diagnostics/${payload.message_id || ''}` }, '実行ログですべての記録を確認 →')));
}

function assistantCard(message) {
  const payload = { ...(message.payload || {}), message_id: message.id };
  const sources = payload.sources || [];
  const usage = usageSummary(payload.usage);
  const sections = h('div');
  const show = { sources: payload.mode === 'recall' || sources.length <= 4, process: false, response: false };

  const answerNode = payload.mode === 'answer'
    ? h('div', { class: `answer ${payload.answer ? '' : 'none'}` }, payload.answer || '回答は生成されませんでした。')
    : h('div', { class: 'answer none' }, `原文検索のみ：参考となる原文が ${sources.length} 件見つかりました。`);

  const renderSections = () => {
    clear(sections);
    if (show.sources) {
      sections.append(h('div', { class: 'msg-section' },
        sources.length ? sources.map(sourceCard) : h('div', { class: 'muted small' }, '関連する原文は見つかりませんでした。')));
    }
    if (show.process) sections.append(h('div', { class: 'msg-section' }, processSummary(payload)));
    if (show.response && payload.response) sections.append(h('div', { class: 'msg-section' }, h('div', { class: 'muted small', style: { marginBottom: '6px' } }, 'モデルの応答全文（引用した資料番号を含む）'), h('div', { class: 'pre small' }, payload.response)));
  };
  const toggle = (key, label, iconName) => button(label, {
    size: 'sm', tone: 'ghost', icon: iconName,
    onClick: () => { show[key] = !show[key]; renderSections(); },
  });
  renderSections();
  return h('div', { class: 'msg-assistant' },
    answerNode,
    payload.error ? h('div', { style: { padding: '0 18px 10px' } }, alertBox('danger', payload.error)) : null,
    h('div', { class: 'msg-meta' },
      badge(payload.mode === 'answer' ? '検索して回答' : '検索のみ', 'primary'),
      payload.variant && payload.variant !== 'full' ? badge(VARIANTS[payload.variant] || payload.variant, 'violet') : null,
      badge(`参照原文 ${sources.length} 件`, ''),
      badge(`検索 ${(payload.trace && payload.trace.rounds || []).length} 回`, ''),
      badge(usage.text, (payload.usage && payload.usage.total.calls) ? 'warning' : '', usage.detail),
      badge(`${(payload.latency_seconds || 0).toFixed(1)} 秒`, ''),
      payload.memory_version ? badge(`メモリ ${payload.memory_version}`, 'outline') : null,
      h('span', { class: 'muted small', style: { marginLeft: 'auto' } }, fmtTime(message.created_at))),
    h('div', { class: 'msg-actions' },
      toggle('sources', '参照原文', 'files'),
      toggle('process', '検索の流れ', 'activity'),
      payload.mode === 'answer' && payload.response ? toggle('response', 'モデルの応答全文', 'eye') : null,
      h('span', { style: { flex: 1 } }),
      button('実行ログ', { size: 'sm', tone: 'ghost', icon: 'chevronRight', onClick: () => ctx.app.navigate(`#/diagnostics/${message.id}`) })),
    sections);
}

// ------------------------------------------------------------------ sending
async function send() {
  const question = els.input.value.trim();
  if (!question || state.busy) return;
  state.busy = true;
  els.send.disabled = true;
  if (!state.conversationId) clear(els.messages);
  const pendingUser = userBubble(question);
  const pending = h('div', { class: 'msg-assistant' }, h('div', { class: 'typing' }, spinner(), state.mode === 'answer' ? 'メモリを検索して回答を生成しています…' : 'メモリを検索しています…'));
  els.messages.append(pendingUser, pending);
  els.input.value = '';
  scrollToEnd();
  try {
    const result = await api.post('/api/chat', { question, conversation_id: state.conversationId, mode: state.mode, variant: state.variant });
    if (!state.conversationId) {
      state.conversationId = result.conversation_id;
      window.history.replaceState(null, '', `#/chat/${result.conversation_id}`);
    }
    pending.replaceWith(assistantCard(result.message));
    scrollToEnd();
    loadConversations();
  } catch (error) {
    pending.remove();
    pendingUser.remove();
    els.input.value = question;
    toast(error.message, 'error');
  } finally {
    state.busy = false;
    els.send.disabled = false;
    els.input.focus();
  }
}
