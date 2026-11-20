// 模型设置: remote chat model, local encoder, retrieval, ingestion and sparse addresses.
import { api } from '../api.js';
import {
  alertBox, badge, button, clear, field, fmtNumber, h, icon, modal, numberOrNull, sceneChips, spinner, toast,
} from '../dom.js';

let ctx = null;
let rootElement = null;
let settings = null;
let unsubscribe = null;
const els = {};

const PROVIDERS = {
  'sentence-transformers': 'Sentence Transformers（本地）',
  nvembed: 'NV-Embed-v2（本地，专用适配）',
  hashing: '哈希编码器（离线测试用）',
  openai: 'OpenAI 兼容接口（远程）',
};
const ENCODER_STATE = { ready: ['已加载', 'success'], loading: ['加载中', 'info'], error: ['加载失败', 'danger'], not_loaded: ['未加载', ''] };

const module = {
  title: '模型设置',
  subtitle: '网页、向量模型和记忆存储在本机；大语言模型通过远程 API 调用',
  async render(root, context) {
    ctx = context;
    rootElement = root;
    if (unsubscribe) unsubscribe();
    clear(root);
    try {
      settings = await api.get('/api/settings');
    } catch (error) {
      root.append(alertBox('danger', error.message));
      return;
    }
    root.append(
      alertBox('info', '资料片段（抽取记忆痕迹时）、问题、候选记忆痕迹和检索到的原文会发送到配置的远程模型服务；原文件、向量、稀疏地址索引、聊天记录都只保存在本机数据目录。'),
      h('div', { style: { height: '16px' } }),
      llmCard(), encoderCard(), retrievalCard(), ingestionCard(), addressCard(), dataCard());
    unsubscribe = ctx.app.on('status', renderEncoderStatus);
    renderEncoderStatus(ctx.app.status);
    loadSystem();
  },
  destroy() {
    if (unsubscribe) unsubscribe();
  },
};

export default module;

// ------------------------------------------------------------------ form builder
function control(spec, value) {
  if (spec.type === 'checkbox') return h('input', { type: 'checkbox', checked: Boolean(value) });
  if (spec.type === 'select') {
    return h('select', { class: 'select' }, spec.options.map(([optionValue, label]) => h('option', { value: optionValue ?? '', selected: (value ?? '') === (optionValue ?? '') }, label)));
  }
  return h('input', { class: 'input', type: spec.type || 'text', value: value ?? '', placeholder: spec.placeholder || '', step: spec.step || null, min: spec.min ?? null });
}

function buildForm(specs, values) {
  const controls = {};
  const wrappers = {};
  const grid = h('div', { class: 'form-grid' });
  for (const spec of specs) {
    const input = control(spec, values[spec.key]);
    controls[spec.key] = input;
    wrappers[spec.key] = spec.type === 'checkbox'
      ? h('div', { class: 'field', style: { justifyContent: 'flex-end' } }, h('label', { class: 'check' }, input, spec.label), spec.hint ? h('div', { class: 'hint' }, spec.hint) : null)
      : field(spec.label, input, spec.hint);
    if (spec.wide) wrappers[spec.key].style.gridColumn = '1 / -1';
    grid.append(wrappers[spec.key]);
  }
  const read = () => {
    const result = {};
    for (const spec of specs) {
      const input = controls[spec.key];
      if (spec.type === 'checkbox') result[spec.key] = input.checked;
      else if (spec.type === 'number') result[spec.key] = numberOrNull(input.value);
      else if (spec.type === 'select') result[spec.key] = input.value === '' ? null : input.value;
      else result[spec.key] = input.value.trim() === '' ? (spec.nullable ? null : '') : input.value.trim();
    }
    return result;
  };
  const refreshVisibility = () => {
    const current = read();
    for (const spec of specs) if (spec.showIf) wrappers[spec.key].hidden = !spec.showIf(current);
  };
  grid.addEventListener('change', refreshVisibility);
  refreshVisibility();
  return { node: grid, read, controls };
}

function card(iconName, title, hint, body, actions) {
  return h('div', { class: 'card' },
    h('div', { class: 'card-head' }, icon(iconName, 18), h('h2', {}, title), hint ? h('span', { class: 'hint' }, hint) : null, h('span', { class: 'spacer' }), actions || null),
    h('div', { class: 'card-body stack' }, body));
}

function rerender() {
  if (rootElement && ctx) module.render(rootElement, ctx);
}

async function save(section, values, extra = {}) {
  settings = await api.put(`/api/settings/${section}`, { values, ...extra });
  toast('设置已保存', 'success');
  ctx.app.refreshStatus();
  return settings;
}

// ------------------------------------------------------------------ remote LLM
function llmCard() {
  const llm = settings.llm;
  const form = buildForm([
    { key: 'base_url', label: '接口地址', nullable: true, placeholder: '留空 = OpenAI 官方接口', hint: '任何 OpenAI 兼容接口，例如 https://api.deepseek.com/v1、https://dashscope.aliyuncs.com/compatible-mode/v1' },
    { key: 'name', label: '模型名称', placeholder: 'gpt-4o-mini' },
    { key: 'api_key_env', label: '密钥环境变量名', placeholder: 'OPENAI_API_KEY', hint: '没有在下方填写密钥时，从这个环境变量读取。' },
    { key: 'temperature', label: '温度', type: 'number', step: '0.1', hint: '留空则不发送该参数（部分推理模型不接受）。' },
    { key: 'token_param', label: '输出长度参数', type: 'select', options: [[null, '自动判断'], ['max_tokens', 'max_tokens'], ['max_completion_tokens', 'max_completion_tokens']] },
    { key: 'timeout', label: '超时（秒）', type: 'number' },
    { key: 'max_retries', label: '失败重试次数', type: 'number' },
    { key: 'json_mode', label: '请求 JSON 输出模式', type: 'checkbox', hint: '接口支持 response_format=json_object 时建议开启。' },
  ], llm);
  const keyInput = h('input', { class: 'input', type: 'password', autocomplete: 'off', placeholder: llm.api_key_set ? `已设置（${llm.api_key_source === 'browser' ? '保存在本机' : `来自环境变量 ${String(llm.api_key_source).replace('env:', '')}`}），留空保持不变` : '未设置' });
  const result = h('div', { class: 'test-result' });
  const test = button('测试连接与结构化抽取', { icon: 'zap', onClick: async () => {
    test.disabled = true;
    clear(result).append(h('div', { class: 'row muted' }, spinner(), '正在调用远程模型…'));
    try {
      clear(result).append(llmTestResult(await api.post('/api/settings/test-llm', { values: form.read(), api_key: keyInput.value || null })));
    } catch (error) {
      clear(result).append(alertBox('danger', error.message));
    } finally {
      test.disabled = false;
    }
  } });
  const actions = h('div', { class: 'row' },
    test,
    llm.api_key_source === 'browser' ? button('清除已保存的密钥', { tone: 'danger', onClick: async () => { await save('llm', form.read(), { clear_api_key: true }); rerender(); } }) : null,
    h('span', { style: { flex: 1 } }),
    button('保存', { icon: 'check', tone: 'primary', onClick: async () => {
      try {
        await save('llm', form.read(), { api_key: keyInput.value || null });
        keyInput.value = '';
      } catch (error) {
        toast(error.message, 'error');
      }
    } }));
  return card('cloud', '远程大语言模型', '负责记忆痕迹抽取、情境线索准备、候选识别、线索扩展和答案生成', [
    form.node,
    field('API 密钥', keyInput, '在这里填写的密钥保存在本机数据目录的 secrets.json 中，不会再发送回浏览器。'),
    actions,
    result,
  ]);
}

function llmTestResult(data) {
  if (data.stage === 'client' || data.stage === 'request') return alertBox('danger', `${data.stage === 'client' ? '无法创建客户端' : '请求失败'}：${data.error}`);
  const extraction = data.extraction || {};
  return h('div', { class: 'stack' },
    data.ok ? alertBox('success', `连接正常，响应 ${data.latency_ms} ms；结构化抽取可用。`) : alertBox('warning', `模型可以访问（${data.latency_ms} ms），但${data.json_ok ? '' : ' JSON 回显不完全符合要求；'}${extraction.ok ? '' : ' 抽取测试没有得到有效记忆痕迹'}。可以尝试开启 JSON 输出模式或换用更强的模型。`),
    h('dl', { class: 'kv' },
      h('dt', {}, '模型回复'), h('dd', { class: 'mono' }, data.reply || '—'),
      h('dt', {}, 'JSON 回显'), h('dd', {}, data.json_ok ? badge('正确', 'success') : badge('不符合', 'warning')),
      h('dt', {}, '抽取耗时'), h('dd', {}, extraction.latency_ms !== undefined ? `${extraction.latency_ms} ms` : '—')),
    extraction.error ? alertBox('danger', `抽取失败：${extraction.error}`) : null,
    (extraction.engrams || []).length ? h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, h('th', {}, '主体'), h('th', {}, '关系'), h('th', {}, '目标'), h('th', {}, '场景'))),
      h('tbody', {}, extraction.engrams.map((engram) => h('tr', {}, h('td', {}, engram.subject), h('td', {}, engram.relation), h('td', {}, engram.target), h('td', {}, sceneChips(engram.scene)))))) : null,
    (extraction.dropped_conditions || []).length ? h('div', { class: 'small muted' }, `丢弃了 ${extraction.dropped_conditions.length} 个原文中没有依据的场景条件。`) : null);
}

// ------------------------------------------------------------------ local encoder
function encoderCard() {
  const encoder = settings.encoder;
  const local = (values) => ['sentence-transformers', 'nvembed'].includes(values.provider);
  const form = buildForm([
    { key: 'provider', label: '编码器类型', type: 'select', options: Object.entries(PROVIDERS) },
    { key: 'name', label: '模型名称或本地目录', wide: true, placeholder: 'BAAI/bge-m3', hint: '可以填写 Hugging Face 模型名（如 BAAI/bge-m3、nvidia/NV-Embed-v2），或本地模型目录（如 D:\\models\\bge-m3）。', showIf: (v) => v.provider !== 'hashing' },
    { key: 'revision', label: '模型版本（revision）', nullable: true, placeholder: '留空 = 默认分支', showIf: local },
    { key: 'device', label: '设备', type: 'select', options: [['auto', '自动（有 GPU 时用 GPU）'], ['cuda', 'GPU（CUDA）'], ['cpu', 'CPU']], showIf: local },
    { key: 'precision', label: '计算精度', type: 'select', options: [['auto', '自动'], ['float16', 'float16'], ['bfloat16', 'bfloat16'], ['float32', 'float32']], showIf: local },
    { key: 'batch_size', label: '批量大小', type: 'number', min: 1, hint: 'NV-Embed-v2 建议从 2–4 开始实测显存。' },
    { key: 'max_length', label: '最大输入长度（token）', type: 'number', hint: '留空使用模型默认值。', showIf: local },
    { key: 'cache_dir', label: '模型缓存目录', nullable: true, placeholder: '留空 = Hugging Face 默认缓存', showIf: local },
    { key: 'query_instruction', label: '查询指令', nullable: true, wide: true, placeholder: '只加在问题和线索前面，资料不加', hint: '例如 bge 系列可留空；NV-Embed-v2 留空时使用内置的检索指令。', showIf: local },
    { key: 'hashing_dim', label: '哈希维度', type: 'number', showIf: (v) => v.provider === 'hashing' },
    { key: 'base_url', label: '嵌入接口地址', nullable: true, showIf: (v) => v.provider === 'openai' },
    { key: 'gpu_memory_gb', label: 'GPU 权重显存上限（GiB）', type: 'number', step: '0.5', hint: '留空 = 当前空闲显存减去 2 GiB。其余层留在内存，每批传到 GPU。', showIf: (v) => v.provider === 'nvembed' && v.device === 'auto' },
    { key: 'local_files_only', label: '仅从本地文件加载（不联网下载）', type: 'checkbox', showIf: local },
    { key: 'trust_remote_code', label: '允许模型仓库中的自定义代码', type: 'checkbox', hint: '只对 Sentence Transformers 生效；NV-Embed-v2 适配器总是需要。', showIf: (v) => v.provider === 'sentence-transformers' },
  ], encoder);
  els.encoderStatus = h('div');
  els.encoderTest = h('div');
  els.system = h('div', { class: 'small muted' }, spinner(), ' 正在读取 GPU 信息…');
  const saveButton = button('保存并重新加载', { icon: 'check', tone: 'primary', onClick: async () => {
    const values = form.read();
    try {
      await save('encoder', values);
    } catch (error) {
      if (error.status !== 409) {
        toast(error.message, 'error');
        return;
      }
      await modal({
        title: '需要用新编码器重建记忆',
        body: h('div', { class: 'stack' },
          h('div', {}, '更换编码器模型（或版本、查询指令、最大长度）会改变向量空间，已有的原文片段和记忆痕迹都必须重新编码。'),
          h('div', {}, '重建会在后台生成新的记忆版本：已有资料的抽取结果直接复用，不会重新调用远程模型（之前抽取失败的片段会再尝试一次）。完成并校验后才会切换；失败时保留当前记忆。'),
          h('div', { class: 'muted small' }, '新模型加载和重新编码可能需要较长时间。')),
        confirmText: '开始重建',
        onConfirm: async () => {
          const result = await api.post('/api/memory/reencode', { encoder: values });
          ctx.app.trackJob(result.job);
        },
      });
    }
  } });
  return card('cpu', '本地语义编码器', '向量模型在本机运行', [
    els.encoderStatus,
    form.node,
    h('div', { class: 'row' },
      button('重新加载', { icon: 'refresh', onClick: async () => { const result = await api.post('/api/settings/load-encoder'); if (result.job) ctx.app.trackJob(result.job); else toast('编码器已加载', 'info'); } }),
      button('测试编码器', { icon: 'zap', onClick: testEncoder }),
      h('span', { style: { flex: 1 } }), saveButton),
    els.encoderTest,
    h('div', { class: 'divider' }),
    h('div', { class: 'strong small' }, '本机 GPU'),
    els.system,
    alertBox('info', 'NV-Embed-v2 约 7.9B 参数，float16 权重约 15.7 GB。16 GB 显卡建议：设备选“自动”（安装 accelerate 后按显存自动分层放置，余下部分放在内存），批量 2–4，最大长度 512–1024；需要 transformers 4.42–4.45。显存更宽裕的替代方案是 BAAI/bge-m3（约 2.3 GB，中英文均可）。'),
  ]);
}

function renderEncoderStatus(status) {
  if (!els.encoderStatus || !status) return;
  const encoder = status.encoder;
  const info = encoder.info || {};
  const [text, tone] = ENCODER_STATE[encoder.state] || [encoder.state, ''];
  clear(els.encoderStatus).append(h('div', { class: 'status-card' },
    icon('cpu', 20),
    h('div', { style: { flex: 1, minWidth: 0 } },
      h('div', { class: 'row', style: { gap: '6px' } }, badge(text, tone), h('span', { class: 'strong' }, (encoder.identity && encoder.identity.model) || PROVIDERS[encoder.provider] || encoder.provider)),
      h('div', { class: 'small muted' }, [
        info.device ? `设备 ${info.device}` : null,
        info.dtype ? `精度 ${info.dtype}` : null,
        info.dim ? `维度 ${info.dim}` : null,
        info.max_length ? `最大长度 ${info.max_length}` : null,
        info.load_seconds !== undefined ? `加载 ${info.load_seconds} 秒` : null,
      ].filter(Boolean).join(' · ') || '—'),
      encoder.error ? h('div', { class: 'small', style: { color: 'var(--danger)' } }, encoder.error) : null)));
}

async function testEncoder() {
  clear(els.encoderTest).append(h('div', { class: 'row muted' }, spinner(), '编码测试中…'));
  try {
    const result = await api.post('/api/settings/test-encoder');
    clear(els.encoderTest).append(alertBox(result.ok ? 'success' : 'warning',
      `维度 ${result.dim}，耗时 ${result.latency_ms} ms；相关句得分 ${result.relevant_score}，无关句得分 ${result.unrelated_score}${result.ok ? '（排序正确）' : '（排序异常，请检查模型）'}。`));
  } catch (error) {
    clear(els.encoderTest).append(alertBox('danger', error.message));
  }
}

async function loadSystem() {
  try {
    const system = await api.get('/api/system');
    const gpu = system.gpu;
    clear(els.system);
    if (!gpu.torch) {
      els.system.append('未安装 torch：本地 Sentence Transformers / NV-Embed-v2 编码器不可用（哈希编码器和远程嵌入接口不受影响）。');
    } else if (!gpu.cuda) {
      els.system.append(`torch ${gpu.torch}，未检测到 CUDA GPU，本地模型将在 CPU 上运行。`);
    } else {
      els.system.append(h('div', {}, `torch ${gpu.torch}`), gpu.devices.map((device) => h('div', {}, `GPU ${device.index}：${device.name}，显存 ${device.total_gb} GB（可用 ${device.free_gb} GB，本程序已占用 ${device.allocated_gb} GB）`)));
    }
  } catch (error) {
    clear(els.system).append(error.message);
  }
}

// ------------------------------------------------------------------ retrieval and ingestion
function retrievalCard() {
  const form = buildForm([
    { key: 'max_recall_rounds', label: '检索轮数上限', type: 'number', min: 1, hint: '1 = 单轮；多轮用于连续关系推理。' },
    { key: 'candidate_budget', label: '候选预算 K', type: 'number', min: 1 },
    { key: 'priming_weight', label: '启动权重 λ', type: 'number', step: '0.05', min: 0 },
    { key: 'cue_preparation', label: '情境线索准备', type: 'select', options: [['llm', '远程模型 + 问题原文校验'], ['rule', '仅规则（只识别年份，不调用模型）']] },
    { key: 'recall_top_engrams', label: '提供原文的记忆痕迹数', type: 'number', min: 1 },
    { key: 'recognition_fallback_top_k', label: '无识别时的线索数', type: 'number', min: 1, hint: '只在“无候选识别”消融变体中使用。' },
    { key: 'evidence_token_budget', label: '证据 token 预算', type: 'number', min: 1 },
    { key: 'max_evidence_passages', label: '最多参考原文段数', type: 'number', min: 1 },
    { key: 'present_in_source_order', label: '按写入顺序呈现证据', type: 'checkbox' },
  ], settings.retrieval);
  return card('target', '检索设置', '修改后立即生效，不改动记忆', [form.node, h('div', { class: 'row end' }, button('保存', { icon: 'check', tone: 'primary', onClick: async () => { try { await save('retrieval', form.read()); } catch (error) { toast(error.message, 'error'); } } }))]);
}

function ingestionCard() {
  const form = buildForm([
    { key: 'chunk_tokens', label: '默认切分长度（约 token）', type: 'number', min: 64 },
    { key: 'extraction_workers', label: '并发抽取请求数', type: 'number', min: 1, hint: '受远程接口速率限制影响。' },
    { key: 'include_title', label: '每个片段开头加上资料标题', type: 'checkbox', hint: '帮助模型理解片段上下文；同一资料的新版本中未改动的片段仍能复用。' },
  ], settings.ingestion);
  return card('files', '资料导入', '对之后上传的资料生效', [form.node, h('div', { class: 'row end' }, button('保存', { icon: 'check', tone: 'primary', onClick: async () => { try { await save('ingestion', form.read()); } catch (error) { toast(error.message, 'error'); } } }))]);
}

function addressCard() {
  const form = buildForm([
    { key: 'address_dim', label: '地址维度 D', type: 'number', min: 8 },
    { key: 'address_sparsity', label: '激活坐标数 s', type: 'number', min: 1 },
    { key: 'num_locations', label: '存储位置数 M', type: 'number', min: 1 },
    { key: 'activation_radius', label: '激活半径 ρ', type: 'number', min: 0, hint: '留空 = 按期望激活数自动校准。' },
    { key: 'target_activations', label: '期望激活位置数', type: 'number', min: 1 },
    { key: 'address_seed', label: '地址初始化种子', type: 'number' },
  ], settings.address);
  const rebuild = button('重建地址索引', { icon: 'refresh', tone: 'primary', onClick: async () => {
    const address = form.read();
    await modal({
      title: '重建稀疏地址索引',
      body: '会按新配置重新生成存储位置和全部记忆痕迹的地址，并在后台生成新的记忆版本（不调用远程模型）。完成并校验后才会切换，期间可以继续提问。',
      confirmText: '开始重建',
      onConfirm: async () => ctx.app.trackJob((await api.post('/api/memory/rebuild-index', { address })).job),
    });
  } });
  return card('database', '稀疏地址（需要重建索引）', '论文 3.4 节：地址维度、稀疏度、位置数和半径共同决定覆盖与干扰', [form.node, h('div', { class: 'row end' }, rebuild)]);
}

function dataCard() {
  const status = ctx.app.status || {};
  return card('layers', '本机数据', null, [h('dl', { class: 'kv' },
    h('dt', {}, '数据目录'), h('dd', { class: 'mono' }, status.data_dir || '—'),
    h('dt', {}, '内容'), h('dd', {}, 'settings.json（设置）、secrets.json（密钥）、studio.db（资料、任务、聊天）、files/（原文件）、memory/versions/（记忆版本）、llm_cache/（模型响应缓存）'),
    h('dt', {}, '当前记忆版本'), h('dd', {}, status.memory ? `${status.memory.version}（${fmtNumber(status.memory.engrams)} 条记忆痕迹）` : '—'))]);
}
