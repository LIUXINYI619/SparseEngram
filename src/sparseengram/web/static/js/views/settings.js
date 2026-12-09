// モデル設定: remote chat model, local encoder, retrieval, ingestion and sparse addresses.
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
  'sentence-transformers': 'Sentence Transformers（ローカル）',
  nvembed: 'NV-Embed-v2（ローカル、専用アダプター）',
  hashing: 'ハッシュエンコーダー（オフラインテスト用）',
  openai: 'OpenAI 互換API（リモート）',
};
const ENCODER_STATE = { ready: ['読み込み済み', 'success'], loading: ['読み込み中', 'info'], error: ['読み込み失敗', 'danger'], not_loaded: ['未読み込み', ''] };

const module = {
  title: 'モデル設定',
  subtitle: 'Web画面・埋め込みモデル・メモリはローカルで動作し、大規模言語モデルはリモートAPI経由で利用します',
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
      alertBox('info', '資料のチャンク（記憶痕跡の抽出時）、質問、候補となる記憶痕跡、検索で取得した原文は、設定したリモートモデルのサービスに送信します。元のファイル・ベクトル・疎アドレスのインデックス・チャット履歴は、このPCのデータフォルダーにのみ保存します。'),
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
  toast('設定を保存しました', 'success');
  ctx.app.refreshStatus();
  return settings;
}

// ------------------------------------------------------------------ remote LLM
function llmCard() {
  const llm = settings.llm;
  const form = buildForm([
    { key: 'base_url', label: 'APIエンドポイント', nullable: true, placeholder: '空欄：OpenAI 公式API', hint: 'OpenAI 互換APIを指定できます。例：https://api.deepseek.com/v1、https://dashscope.aliyuncs.com/compatible-mode/v1' },
    { key: 'name', label: 'モデル名', placeholder: 'gpt-4o-mini' },
    { key: 'api_key_env', label: 'APIキーを読み込む環境変数名', placeholder: 'OPENAI_API_KEY', hint: '下の欄にAPIキーを入力しない場合、この環境変数から読み込みます。' },
    { key: 'temperature', label: '温度', type: 'number', step: '0.1', hint: '空欄の場合、このパラメーターは送信しません（一部の推論モデルは非対応です）。' },
    { key: 'token_param', label: '出力長のパラメーター', type: 'select', options: [[null, '自動判定'], ['max_tokens', 'max_tokens'], ['max_completion_tokens', 'max_completion_tokens']] },
    { key: 'timeout', label: 'タイムアウト（秒）', type: 'number' },
    { key: 'max_retries', label: '失敗時の再試行回数', type: 'number' },
    { key: 'json_mode', label: 'JSON出力モードを使用する', type: 'checkbox', hint: 'APIが response_format=json_object に対応している場合は有効にすることをおすすめします。' },
  ], llm);
  const keyInput = h('input', { class: 'input', type: 'password', autocomplete: 'off', placeholder: llm.api_key_set ? `設定済み（${llm.api_key_source === 'browser' ? 'このPCに保存' : `環境変数 ${String(llm.api_key_source).replace('env:', '')} から取得`}）。変更しない場合は空欄のままにしてください` : '未設定' });
  const result = h('div', { class: 'test-result' });
  const test = button('接続・構造化抽出をテスト', { icon: 'zap', onClick: async () => {
    test.disabled = true;
    clear(result).append(h('div', { class: 'row muted' }, spinner(), 'リモートモデルを呼び出しています…'));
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
    llm.api_key_source === 'browser' ? button('保存したAPIキーを削除', { tone: 'danger', onClick: async () => { await save('llm', form.read(), { clear_api_key: true }); rerender(); } }) : null,
    h('span', { style: { flex: 1 } }),
    button('保存', { icon: 'check', tone: 'primary', onClick: async () => {
      try {
        await save('llm', form.read(), { api_key: keyInput.value || null });
        keyInput.value = '';
      } catch (error) {
        toast(error.message, 'error');
      }
    } }));
  return card('cloud', 'リモートの大規模言語モデル', '記憶痕跡の抽出、文脈手がかりの準備、候補の判定、手がかりの拡張、回答の生成に使用します', [
    form.node,
    field('APIキー', keyInput, '入力したAPIキーは、このPCのデータフォルダー内にある secrets.json に保存します。保存したキーをブラウザーに返すことはありません。'),
    actions,
    result,
  ]);
}

function llmTestResult(data) {
  if (data.stage === 'client' || data.stage === 'request') return alertBox('danger', `${data.stage === 'client' ? 'クライアントを作成できませんでした' : 'リクエストに失敗しました'}：${data.error}`);
  const extraction = data.extraction || {};
  return h('div', { class: 'stack' },
    data.ok ? alertBox('success', `接続できました。応答時間：${data.latency_ms} ms。構造化抽出も利用できます。`) : alertBox('warning', `モデルに接続できました（${data.latency_ms} ms）が、テストで問題が見つかりました。${data.json_ok ? '' : 'JSON応答が指定の形式と一致していません。'}${extraction.ok ? '' : '抽出テストで有効な記憶痕跡を取得できませんでした。'}JSON出力モードを有効にするか、より高性能なモデルを試してください。`),
    h('dl', { class: 'kv' },
      h('dt', {}, 'モデルの応答'), h('dd', { class: 'mono' }, data.reply || '—'),
      h('dt', {}, 'JSON応答'), h('dd', {}, data.json_ok ? badge('正常', 'success') : badge('形式不一致', 'warning')),
      h('dt', {}, '抽出所要時間'), h('dd', {}, extraction.latency_ms !== undefined ? `${extraction.latency_ms} ms` : '—')),
    extraction.error ? alertBox('danger', `抽出失敗：${extraction.error}`) : null,
    (extraction.engrams || []).length ? h('table', { class: 'table' },
      h('thead', {}, h('tr', {}, h('th', {}, '主体'), h('th', {}, '関係'), h('th', {}, '対象'), h('th', {}, '文脈'))),
      h('tbody', {}, extraction.engrams.map((engram) => h('tr', {}, h('td', {}, engram.subject), h('td', {}, engram.relation), h('td', {}, engram.target), h('td', {}, sceneChips(engram.scene)))))) : null,
    (extraction.dropped_conditions || []).length ? h('div', { class: 'small muted' }, `原文に根拠のない文脈条件を ${extraction.dropped_conditions.length} 件除外しました。`) : null);
}

// ------------------------------------------------------------------ local encoder
function encoderCard() {
  const encoder = settings.encoder;
  const local = (values) => ['sentence-transformers', 'nvembed'].includes(values.provider);
  const form = buildForm([
    { key: 'provider', label: 'エンコーダーの種類', type: 'select', options: Object.entries(PROVIDERS) },
    { key: 'name', label: 'モデル名またはローカルフォルダー', wide: true, placeholder: 'BAAI/bge-m3', hint: 'Hugging Face のモデル名（例：BAAI/bge-m3、nvidia/NV-Embed-v2）またはローカルのモデルフォルダー（例：D:\\models\\bge-m3）を指定できます。', showIf: (v) => v.provider !== 'hashing' },
    { key: 'revision', label: 'モデルのリビジョン（revision）', nullable: true, placeholder: '空欄：デフォルトブランチ', showIf: local },
    { key: 'device', label: 'デバイス', type: 'select', options: [['auto', '自動（GPUがあれば使用）'], ['cuda', 'GPU（CUDA）'], ['cpu', 'CPU']], showIf: local },
    { key: 'precision', label: '計算精度', type: 'select', options: [['auto', '自動'], ['float16', 'float16'], ['bfloat16', 'bfloat16'], ['float32', 'float32']], showIf: local },
    { key: 'batch_size', label: 'バッチサイズ', type: 'number', min: 1, hint: 'NV-Embed-v2 は2～4から始め、GPUメモリの使用量を確認してください。' },
    { key: 'max_length', label: '最大入力長（トークン数）', type: 'number', hint: '空欄の場合はモデルの既定値を使用します。', showIf: local },
    { key: 'cache_dir', label: 'モデルのキャッシュフォルダー', nullable: true, placeholder: '空欄：Hugging Face の既定のキャッシュ', showIf: local },
    { key: 'query_instruction', label: '検索用の指示文', nullable: true, wide: true, placeholder: '質問と手がかりの先頭にのみ付加（資料には付加しません）', hint: '例：bge シリーズでは空欄でも構いません。NV-Embed-v2 では空欄の場合、組み込みの検索指示文を使用します。', showIf: local },
    { key: 'hashing_dim', label: 'ハッシュの次元数', type: 'number', showIf: (v) => v.provider === 'hashing' },
    { key: 'base_url', label: '埋め込みAPIのエンドポイント', nullable: true, showIf: (v) => v.provider === 'openai' },
    { key: 'gpu_memory_gb', label: 'モデルの重みに使用するGPUメモリの上限（GiB）', type: 'number', step: '0.5', hint: '空欄：現在の空きGPUメモリから2 GiBを差し引いた量。残りの層はメインメモリに置き、バッチごとにGPUへ転送します。', showIf: (v) => v.provider === 'nvembed' && v.device === 'auto' },
    { key: 'local_files_only', label: 'ローカルファイルのみから読み込む（ダウンロードしない）', type: 'checkbox', showIf: local },
    { key: 'trust_remote_code', label: 'モデルリポジトリのカスタムコードを許可する', type: 'checkbox', hint: 'Sentence Transformers にのみ適用されます。NV-Embed-v2 アダプターでは常に必要です。', showIf: (v) => v.provider === 'sentence-transformers' },
  ], encoder);
  els.encoderStatus = h('div');
  els.encoderTest = h('div');
  els.system = h('div', { class: 'small muted' }, spinner(), ' GPU情報を取得しています…');
  const saveButton = button('保存して再読み込み', { icon: 'check', tone: 'primary', onClick: async () => {
    const values = form.read();
    try {
      await save('encoder', values);
    } catch (error) {
      if (error.status !== 409) {
        toast(error.message, 'error');
        return;
      }
      await modal({
        title: '新しいエンコーダーでメモリを再構築する必要があります',
        body: h('div', { class: 'stack' },
          h('div', {}, 'エンコーダーのモデル（またはリビジョン・検索指示文・最大長）を変更するとベクトル空間が変わるため、既存の原文チャンクと記憶痕跡をすべて再エンコードする必要があります。'),
          h('div', {}, 'バックグラウンドでメモリの新しいバージョンを作成します。既存資料の抽出結果を再利用するため、リモートモデルの再呼び出しは行いません（前回抽出に失敗したチャンクは再試行します）。処理と検証が完了してから切り替え、失敗した場合は現在のメモリを維持します。'),
          h('div', { class: 'muted small' }, '新しいモデルの読み込みと再エンコードには時間がかかる場合があります。')),
        confirmText: '再構築を開始',
        onConfirm: async () => {
          const result = await api.post('/api/memory/reencode', { encoder: values });
          ctx.app.trackJob(result.job);
        },
      });
    }
  } });
  return card('cpu', 'ローカル意味エンコーダー', '埋め込みモデルはこのPCで動作します', [
    els.encoderStatus,
    form.node,
    h('div', { class: 'row' },
      button('再読み込み', { icon: 'refresh', onClick: async () => { const result = await api.post('/api/settings/load-encoder'); if (result.job) ctx.app.trackJob(result.job); else toast('エンコーダーを読み込みました', 'info'); } }),
      button('エンコーダーをテスト', { icon: 'zap', onClick: testEncoder }),
      h('span', { style: { flex: 1 } }), saveButton),
    els.encoderTest,
    h('div', { class: 'divider' }),
    h('div', { class: 'strong small' }, 'このPCのGPU'),
    els.system,
    alertBox('info', 'NV-Embed-v2 は約79億パラメーターで、float16の重みは約15.7 GBです。GPUメモリが16 GBの場合は、デバイスを「自動」、バッチサイズを2～4、最大長を512～1024に設定することをおすすめします。accelerate をインストールすると、GPUメモリに合わせて層を自動配置し、残りはメインメモリに配置します。transformers 4.42～4.45が必要です。GPUメモリの使用量を抑えたい場合は BAAI/bge-m3（約2.3 GB、中国語・英語に対応）も選択肢です。'),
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
        info.device ? `デバイス ${info.device}` : null,
        info.dtype ? `精度 ${info.dtype}` : null,
        info.dim ? `次元数 ${info.dim}` : null,
        info.max_length ? `最大長 ${info.max_length}` : null,
        info.load_seconds !== undefined ? `読み込み ${info.load_seconds} 秒` : null,
      ].filter(Boolean).join(' · ') || '—'),
      encoder.error ? h('div', { class: 'small', style: { color: 'var(--danger)' } }, encoder.error) : null)));
}

async function testEncoder() {
  clear(els.encoderTest).append(h('div', { class: 'row muted' }, spinner(), 'エンコードをテストしています…'));
  try {
    const result = await api.post('/api/settings/test-encoder');
    clear(els.encoderTest).append(alertBox(result.ok ? 'success' : 'warning',
      `次元数 ${result.dim}、所要時間 ${result.latency_ms} ms。関連する文のスコア ${result.relevant_score}、無関係な文のスコア ${result.unrelated_score}${result.ok ? '（順位は正常です）' : '（順位が不適切です。モデルを確認してください）'}。`));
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
      els.system.append('Torch がインストールされていないため、ローカルの Sentence Transformers / NV-Embed-v2 エンコーダーは利用できません（ハッシュエンコーダーとリモート埋め込みAPIは利用できます）。');
    } else if (!gpu.cuda) {
      els.system.append(`torch ${gpu.torch}。CUDA対応GPUが見つからないため、ローカルモデルはCPUで動作します。`);
    } else {
      els.system.append(h('div', {}, `torch ${gpu.torch}`), gpu.devices.map((device) => h('div', {}, `GPU ${device.index}：${device.name}、メモリ ${device.total_gb} GB（空き ${device.free_gb} GB、このアプリの使用量 ${device.allocated_gb} GB）`)));
    }
  } catch (error) {
    clear(els.system).append(error.message);
  }
}

// ------------------------------------------------------------------ retrieval and ingestion
function retrievalCard() {
  const form = buildForm([
    { key: 'max_recall_rounds', label: '検索回数の上限', type: 'number', min: 1, hint: '1は1回のみの検索です。複数回の検索で関係をたどる推論ができます。' },
    { key: 'candidate_budget', label: '候補数の上限 K', type: 'number', min: 1 },
    { key: 'priming_weight', label: 'プライミングの重み λ', type: 'number', step: '0.05', min: 0 },
    { key: 'cue_preparation', label: '文脈手がかりの準備', type: 'select', options: [['llm', 'リモートモデル＋質問文との照合'], ['rule', 'ルールのみ（年のみを認識し、モデルは呼び出しません）']] },
    { key: 'recall_top_engrams', label: '原文の取得に使う記憶痕跡数', type: 'number', min: 1 },
    { key: 'recognition_fallback_top_k', label: '候補判定を省略する場合の手がかり数', type: 'number', min: 1, hint: '「候補判定なし」のアブレーション実験でのみ使用します。' },
    { key: 'evidence_token_budget', label: '根拠のトークン数上限', type: 'number', min: 1 },
    { key: 'max_evidence_passages', label: '参照原文の最大件数', type: 'number', min: 1 },
    { key: 'present_in_source_order', label: '登録順に根拠を表示する', type: 'checkbox' },
  ], settings.retrieval);
  return card('target', '検索設定', '変更はすぐに反映されます。メモリの内容は変わりません', [form.node, h('div', { class: 'row end' }, button('保存', { icon: 'check', tone: 'primary', onClick: async () => { try { await save('retrieval', form.read()); } catch (error) { toast(error.message, 'error'); } } }))]);
}

function ingestionCard() {
  const form = buildForm([
    { key: 'chunk_tokens', label: '既定の分割サイズ（トークン数の目安）', type: 'number', min: 64 },
    { key: 'extraction_workers', label: '抽出リクエストの並列数', type: 'number', min: 1, hint: 'リモートAPIのレート制限の影響を受けます。' },
    { key: 'include_title', label: '各チャンクの先頭に資料のタイトルを付加する', type: 'checkbox', hint: 'モデルがチャンクの文脈を理解しやすくなります。同じ資料の新しいバージョンでも、変更のないチャンクは再利用できます。' },
  ], settings.ingestion);
  return card('files', '資料の取り込み', '今後アップロードする資料に適用されます', [form.node, h('div', { class: 'row end' }, button('保存', { icon: 'check', tone: 'primary', onClick: async () => { try { await save('ingestion', form.read()); } catch (error) { toast(error.message, 'error'); } } }))]);
}

function addressCard() {
  const form = buildForm([
    { key: 'address_dim', label: 'アドレスの次元数 D', type: 'number', min: 8 },
    { key: 'address_sparsity', label: '活性化する座標数 s', type: 'number', min: 1 },
    { key: 'num_locations', label: '記憶位置の数 M', type: 'number', min: 1 },
    { key: 'activation_radius', label: '活性化半径 ρ', type: 'number', min: 0, hint: '空欄の場合、活性化位置数の期待値に合わせて自動調整します。' },
    { key: 'target_activations', label: '活性化位置数の期待値', type: 'number', min: 1 },
    { key: 'address_seed', label: 'アドレス初期化の乱数シード', type: 'number' },
  ], settings.address);
  const rebuild = button('アドレスインデックスを再構築', { icon: 'refresh', tone: 'primary', onClick: async () => {
    const address = form.read();
    await modal({
      title: '疎アドレスインデックスを再構築',
      body: '新しい設定で記憶位置とすべての記憶痕跡のアドレスを再生成し、バックグラウンドでメモリの新しいバージョンを作成します（リモートモデルは呼び出しません）。処理と検証が完了してから切り替えます。処理中も質問できます。',
      confirmText: '再構築を開始',
      onConfirm: async () => ctx.app.trackJob((await api.post('/api/memory/rebuild-index', { address })).job),
    });
  } });
  return card('database', '疎アドレス（インデックスの再構築が必要）', '論文3.4節：アドレスの次元数・スパース性・記憶位置数・半径が、カバー範囲と干渉の度合いを決めます', [form.node, h('div', { class: 'row end' }, rebuild)]);
}

function dataCard() {
  const status = ctx.app.status || {};
  return card('layers', 'このPCのデータ', null, [h('dl', { class: 'kv' },
    h('dt', {}, 'データフォルダー'), h('dd', { class: 'mono' }, status.data_dir || '—'),
    h('dt', {}, '内容'), h('dd', {}, 'settings.json（設定）、secrets.json（APIキー）、studio.db（資料・タスク・チャット）、files/（元のファイル）、memory/versions/（メモリのバージョン）、llm_cache/（モデル応答のキャッシュ）'),
    h('dt', {}, '現在のメモリバージョン'), h('dd', {}, status.memory ? `${status.memory.version}（記憶痕跡 ${fmtNumber(status.memory.engrams)} 件）` : '—'))]);
}
