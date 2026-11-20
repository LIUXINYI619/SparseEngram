// 知识问答: questions, answers, reference passages and chat history.
import { api } from '../api.js';
import {
  ORIGIN, SCENE_LABEL, STOP_REASON, VARIANTS, alertBox, badge, button, clear, emptyState, fmtRelative, fmtTime,
  h, icon, modal, segmented, spinner, statusBadge, toast, truncate, usageSummary,
} from '../dom.js';

const state = { conversations: [], conversationId: null, mode: 'answer', variant: 'full', busy: false };
let ctx = null;
let els = {};
let unsubscribe = null;

export default {
  title: '知识问答',
  subtitle: '根据本地记忆中的资料作答，并附上可以核对的原文',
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
    placeholder: '输入问题，Enter 发送，Shift+Enter 换行。可以在问题里写明时间、地点等条件，例如“2024 年谁负责 Atlas 项目？”',
    onkeydown: (event) => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        send();
      }
    },
  });
  els.modeHint = h('span', { class: 'muted small' });
  els.send = button('发送', { icon: 'send', tone: 'primary', onClick: send });
  const variantSelect = h('select', { class: 'select sm', style: { width: '170px' }, title: '检索变体（用于对比实验）', onchange: (event) => { state.variant = event.target.value; } },
    Object.entries(VARIANTS).map(([key, label]) => h('option', { value: key, selected: key === state.variant }, label)));
  const composer = h('div', { class: 'composer' }, h('div', { class: 'composer-inner' },
    els.input,
    h('div', { class: 'bar-row' },
      segmented([['answer', '检索并回答'], ['recall', '仅检索原文']], state.mode, (mode) => { state.mode = mode; renderModeHint(); }),
      variantSelect,
      els.modeHint,
      h('span', { style: { flex: 1 } }),
      els.send)));
  renderModeHint();

  root.append(h('div', { class: 'chat' },
    h('div', { class: 'conv-list' },
      h('div', { class: 'head' }, button('新的对话', { icon: 'plus', tone: 'primary', onClick: () => ctx.app.navigate('#/chat') })),
      els.convItems),
    h('div', { class: 'chat-main' }, els.banner, els.scroller, composer)));
}

function renderModeHint() {
  els.modeHint.textContent = state.mode === 'recall'
    ? '仅检索也会调用远程模型准备情境线索、识别候选和扩展线索'
    : '';
}

function renderBanner(status) {
  if (!els.banner) return;
  clear(els.banner);
  if (!status) return;
  if (status.memory.error) els.banner.append(alertBox('danger', status.memory.error));
  if (status.encoder.state === 'loading' || status.encoder.state === 'not_loaded') els.banner.append(alertBox('info', '语义编码器正在加载，加载完成后才能检索。'));
  if (status.encoder.state === 'error') els.banner.append(alertBox('danger', h('span', {}, `语义编码器加载失败：${status.encoder.error}。`, h('a', { href: '#/settings' }, '前往模型设置'))));
  if (!status.llm.available) els.banner.append(alertBox('warning', h('span', {}, `远程大语言模型不可用（${status.llm.reason}）。仍可检索原文，但无法生成答案、识别候选。`, h('a', { href: '#/settings' }, '配置远程模型'))));
  if (!status.memory.error && status.memory.passages === 0) els.banner.append(alertBox('info', h('span', {}, '记忆中还没有资料。', h('a', { href: '#/documents' }, '先去上传资料'), '，写入完成后即可提问。')));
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
    els.convItems.append(h('div', { class: 'muted small', style: { padding: '14px' } }, '还没有对话记录。'));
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
      h('div', { class: 'meta' }, `${conversation.questions} 个问题 · ${fmtRelative(conversation.updated_at)}`)),
    button('', { icon: 'edit', tone: 'ghost icon-only sm del', title: '重命名', onClick: (event) => { event.stopPropagation(); rename(conversation); } }),
    button('', { icon: 'trash', tone: 'ghost icon-only sm del', title: '删除对话', onClick: (event) => { event.stopPropagation(); remove(conversation); } })));
  }
}

async function rename(conversation) {
  const input = h('input', { class: 'input', value: conversation.title });
  await modal({
    title: '重命名对话',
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
    title: '删除对话',
    body: `删除「${conversation.title}」及其全部问答记录？记忆中的资料不受影响。`,
    confirmText: '删除',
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
    emptyState('chat', '向你的本地记忆提问',
      h('div', { class: 'stack', style: { maxWidth: '560px', margin: '0 auto', textAlign: 'left' } },
        h('div', {}, '每次提问会依次进行：情境线索准备 → 语义选择与候选识别 → 稀疏联想回忆 → 必要时追加一轮 → 根据原文作答。'),
        h('div', {}, '答案下方列出参考原文（来源资料、页码、写入阶段）和本次实际调用远程模型的次数；“检索过程”可以展开每一轮的细节。'),
        h('div', { class: 'muted small' }, '提示：问题中明确写出的时间、地点、阶段会作为情境线索，用来优先选择场景相符的记录；没写出的条件不会被猜测。')))));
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
        : h('span', { class: 'muted' }, '（来源资料已撤回）'),
      first && first.page ? h('span', { class: 'muted' }, `第 ${first.page} 页`) : null,
      source.stage ? h('span', { class: 'muted' }, `写入阶段 ${source.stage}`) : null,
      documents.length > 1 ? h('span', { class: 'muted', title: documents.slice(1).map((d) => d.title).join('、') }, `另有 ${documents.length - 1} 个来源`) : null,
      first && first.time_note ? h('span', { class: 'chip', title: '资料时间说明（仅作记录，不作为场景条件）' }, `资料时间：${first.time_note}`) : null,
      h('span', { style: { flex: 1 } }),
      source.scene_label ? statusBadge(SCENE_LABEL, source.scene_label) : null,
      badge(originText, originTone, '这段原文进入证据池的途径'),
      h('span', { class: 'mono muted', title: '支持度（分布式回忆）或语义得分（兜底）' }, source.score.toFixed(4))),
    body);
}

function processSummary(payload) {
  const trace = payload.trace || {};
  const cues = trace.cues || {};
  const conditions = Object.entries(cues.conditions || {});
  const rejected = Object.entries(cues.rejected || {}).filter(([key]) => !key.startsWith('_'));
  const rows = (trace.rounds || []).map((round) => h('li', {},
    `第 ${round.index} 轮：候选 ${round.candidate_pool.length} 条，识别 ${round.recognized.length} 条`,
    round.conflicts.length ? `，场景冲突 ${round.conflicts.length} 条` : '',
    round.sparse_recall_available ? `，激活 ${round.activated_locations.length} 个存储位置` : '，未进行稀疏联想回忆',
    round.used_fallback ? '（使用语义兜底）' : '',
    `，新增原文 ${round.new_passages.length} 段`,
    round.clues.length ? `；线索：${round.clues.join('、')}` : ''));
  const usage = usageSummary(payload.usage);
  return h('div', { class: 'stack small' },
    h('div', { class: 'row' }, h('span', { class: 'muted' }, '情境线索：'),
      conditions.length ? conditions.map(([key, value]) => h('span', { class: 'chip scene' }, `${key}：${value}`)) : h('span', { class: 'muted' }, '问题中没有明确的场景条件（不调整排序）'),
      rejected.map(([key, value]) => h('span', { class: 'chip struck', title: '问题中没有依据，未采用' }, `${key}：${value}`))),
    h('ul', { style: { margin: 0, paddingLeft: '18px' } }, rows),
    h('div', {}, h('span', { class: 'muted' }, '结束原因：'), STOP_REASON[trace.stop_reason] || trace.stop_reason || '—'),
    h('div', { class: 'pre muted' }, usage.detail),
    h('div', {}, h('a', { href: `#/diagnostics/${payload.message_id || ''}` }, '在运行诊断中查看完整记录 →')));
}

function assistantCard(message) {
  const payload = { ...(message.payload || {}), message_id: message.id };
  const sources = payload.sources || [];
  const usage = usageSummary(payload.usage);
  const sections = h('div');
  const show = { sources: payload.mode === 'recall' || sources.length <= 4, process: false, response: false };

  const answerNode = payload.mode === 'answer'
    ? h('div', { class: `answer ${payload.answer ? '' : 'none'}` }, payload.answer || '没有生成答案。')
    : h('div', { class: 'answer none' }, `仅检索：找到 ${sources.length} 段参考原文。`);

  const renderSections = () => {
    clear(sections);
    if (show.sources) {
      sections.append(h('div', { class: 'msg-section' },
        sources.length ? sources.map(sourceCard) : h('div', { class: 'muted small' }, '没有检索到相关原文。')));
    }
    if (show.process) sections.append(h('div', { class: 'msg-section' }, processSummary(payload)));
    if (show.response && payload.response) sections.append(h('div', { class: 'msg-section' }, h('div', { class: 'muted small', style: { marginBottom: '6px' } }, '模型回复全文（含其引用的材料编号）'), h('div', { class: 'pre small' }, payload.response)));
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
      badge(payload.mode === 'answer' ? '检索并回答' : '仅检索', 'primary'),
      payload.variant && payload.variant !== 'full' ? badge(VARIANTS[payload.variant] || payload.variant, 'violet') : null,
      badge(`参考原文 ${sources.length} 段`, ''),
      badge(`${(payload.trace && payload.trace.rounds || []).length} 轮检索`, ''),
      badge(usage.text, (payload.usage && payload.usage.total.calls) ? 'warning' : '', usage.detail),
      badge(`${(payload.latency_seconds || 0).toFixed(1)} 秒`, ''),
      payload.memory_version ? badge(`记忆 ${payload.memory_version}`, 'outline') : null,
      h('span', { class: 'muted small', style: { marginLeft: 'auto' } }, fmtTime(message.created_at))),
    h('div', { class: 'msg-actions' },
      toggle('sources', '参考原文', 'files'),
      toggle('process', '检索过程', 'activity'),
      payload.mode === 'answer' && payload.response ? toggle('response', '模型回复全文', 'eye') : null,
      h('span', { style: { flex: 1 } }),
      button('运行诊断', { size: 'sm', tone: 'ghost', icon: 'chevronRight', onClick: () => ctx.app.navigate(`#/diagnostics/${message.id}`) })),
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
  const pending = h('div', { class: 'msg-assistant' }, h('div', { class: 'typing' }, spinner(), state.mode === 'answer' ? '正在检索记忆并生成答案…' : '正在检索记忆…'));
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
