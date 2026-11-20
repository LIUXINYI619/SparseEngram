// DOM helpers, shared widgets and Chinese labels. All text goes through textContent (no innerHTML).
import { icon } from './icons.js';

export { icon };

const PROPERTY_KEYS = new Set(['value', 'checked', 'disabled', 'selected', 'multiple', 'indeterminate']);

export function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') element.className = value;
    else if (key === 'style' && typeof value === 'object') Object.assign(element.style, value);
    else if (key === 'dataset') Object.assign(element.dataset, value);
    else if (key.startsWith('on') && typeof value === 'function') element.addEventListener(key.slice(2).toLowerCase(), value);
    else if (PROPERTY_KEYS.has(key)) element[key] = value;
    else element.setAttribute(key, value === true ? '' : value);
  }
  append(element, children);
  return element;
}

export function append(element, ...children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    element.append(child instanceof Node ? child : String(child));
  }
  return element;
}

export function clear(element) {
  while (element.firstChild) element.removeChild(element.firstChild);
  return element;
}

export function replace(element, ...children) {
  clear(element);
  return append(element, children);
}

// ------------------------------------------------------------------ formatting
export function fmtTime(seconds) {
  if (!seconds) return '—';
  const date = new Date(seconds * 1000);
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function fmtRelative(seconds) {
  if (!seconds) return '';
  const delta = Date.now() / 1000 - seconds;
  if (delta < 60) return '刚刚';
  if (delta < 3600) return `${Math.floor(delta / 60)} 分钟前`;
  if (delta < 86400) return `${Math.floor(delta / 3600)} 小时前`;
  return fmtTime(seconds).slice(0, 10);
}

export function fmtBytes(bytes) {
  if (!bytes && bytes !== 0) return '—';
  const units = ['B', 'KB', 'MB', 'GB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(unit ? 1 : 0)} ${units[unit]}`;
}

export function fmtNumber(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return Number(value).toLocaleString('zh-CN', { maximumFractionDigits: digits, minimumFractionDigits: digits });
}

export function truncate(text, length) {
  if (!text) return '';
  return text.length > length ? `${text.slice(0, length)}…` : text;
}

// ------------------------------------------------------------------ labels
export const DOC_STATUS = {
  parsed: ['待写入', ''],
  queued: ['排队中', 'info'],
  ingesting: ['写入中', 'info'],
  ready: ['可用', 'success'],
  partial: ['部分失败', 'warning'],
  failed: ['失败', 'danger'],
  withdrawing: ['撤回中', 'info'],
  replacing: ['替换中', 'info'],
  superseded: ['已被新版本替换', ''],
};
export const JOB_STATUS = {
  queued: ['排队中', 'info'],
  running: ['进行中', 'primary'],
  succeeded: ['已完成', 'success'],
  failed: ['失败', 'danger'],
  cancelled: ['已取消', ''],
  interrupted: ['已中断', 'warning'],
};
export const ORIGIN = {
  distributed: ['分布式回忆', 'violet'],
  direct: ['直接证据', 'primary'],
  fallback: ['语义兜底', ''],
};
export const SCENE_LABEL = {
  compatible: ['场景相符', 'success'],
  incompatible: ['场景冲突', 'danger'],
  unspecified: ['场景未说明', ''],
};
export const PURPOSE = {
  cue_preparation: '情境线索准备',
  recognition: '候选识别',
  clue_extraction: '线索扩展',
  answer_generation: '答案生成',
  scene_engram_extraction: '记忆痕迹抽取',
  connection_test: '连接测试',
};
export const STOP_REASON = {
  round_limit: '达到轮数上限',
  no_new_material: '没有获得新的材料',
  sufficient: '材料已经足够',
  no_new_clues: '没有新的线索',
  clue_error: '线索扩展失败',
  empty_memory: '记忆为空',
};
export const VARIANTS = {
  full: '完整 SparseEngram',
  no_priming: '无情境线索启动',
  no_sdm: '无稀疏分布式记忆',
  neither: '两者都关闭',
  no_recognition: '无候选识别',
  single_round: '单轮检索',
};
export const SCENE_FIELD = { time: '时间', location: '地点', event_stage: '事件阶段', condition: '适用条件' };
export const FILE_TYPE = { text: 'TXT', markdown: 'MD', pdf: 'PDF', docx: 'DOCX' };

export function badge(text, tone = '', title = '') {
  return h('span', { class: `badge ${tone}`.trim(), title: title || null }, text);
}

export function statusBadge(map, key) {
  const [text, tone] = map[key] || [key, ''];
  return badge(text, tone);
}

export function sceneChips(scene) {
  const entries = Object.entries(scene || {}).filter(([, value]) => value);
  if (!entries.length) return h('span', { class: 'muted small' }, '场景未说明');
  return h('span', { class: 'row', style: { gap: '4px' } }, entries.map(([key, value]) => h('span', { class: 'chip scene' }, `${SCENE_FIELD[key] || key}：${value}`)));
}

export function triple(label) {
  if (!label) return h('span', { class: 'muted small' }, '（已不在当前记忆中）');
  return h('span', { class: 'triple' }, h('span', { class: 'strong' }, label.subject), h('span', { class: 'rel' }, label.relation), h('span', { class: 'strong' }, label.target));
}

// ------------------------------------------------------------------ widgets
export function button(label, { icon: iconName, tone = '', size = '', onClick, title, disabled, type = 'button' } = {}) {
  return h('button', { type, class: `btn ${tone} ${size}`.trim(), onclick: onClick, title: title || null, disabled }, iconName ? icon(iconName, size === 'sm' ? 14 : 16) : null, label);
}

export function field(label, control, hint) {
  return h('div', { class: 'field' }, h('label', {}, label), control, hint ? h('div', { class: 'hint' }, hint) : null);
}

export function emptyState(iconName, title, text, action) {
  return h('div', { class: 'empty' }, h('div', { class: 'icon-wrap' }, icon(iconName, 26)), h('h3', {}, title), h('div', {}, text), action ? h('div', { style: { marginTop: '14px' } }, action) : null);
}

export function alertBox(tone, content, iconName) {
  return h('div', { class: `alert ${tone}` }, icon(iconName || (tone === 'danger' ? 'alert' : tone === 'warning' ? 'alert' : 'info'), 16), h('div', {}, content));
}

export function spinner() {
  return h('span', { class: 'spinner' });
}

export function progressBar(fraction, indeterminate = false) {
  return h('div', { class: `progress ${indeterminate ? 'indeterminate' : ''}` }, h('span', { style: { width: `${Math.round((fraction || 0) * 100)}%` } }));
}

export function toast(message, tone = 'info', timeout = 4200) {
  const host = document.getElementById('toasts');
  const iconName = tone === 'success' ? 'check' : tone === 'error' ? 'alert' : 'info';
  const node = h('div', { class: `toast ${tone}` }, icon(iconName, 16), h('div', { class: 'pre' }, message));
  host.append(node);
  setTimeout(() => node.remove(), timeout);
}

export function modal({ title, body, confirmText = '确定', cancelText = '取消', tone = 'primary', onConfirm }) {
  return new Promise((resolve) => {
    const root = document.getElementById('modal-root');
    const close = (value) => {
      backdrop.remove();
      document.removeEventListener('keydown', onKey);
      resolve(value);
    };
    const onKey = (event) => {
      if (event.key === 'Escape') close(false);
    };
    const confirm = button(confirmText, {
      tone,
      onClick: async () => {
        if (onConfirm) {
          confirm.disabled = true;
          try {
            const keep = await onConfirm();
            if (keep === false) {
              confirm.disabled = false;
              return;
            }
          } catch (error) {
            toast(error.message, 'error');
            confirm.disabled = false;
            return;
          }
        }
        close(true);
      },
    });
    const backdrop = h(
      'div',
      { class: 'modal-backdrop', onclick: (event) => event.target === backdrop && close(false) },
      h('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true' },
        h('div', { class: 'modal-head' }, h('h3', {}, title)),
        h('div', { class: 'modal-body' }, body),
        h('div', { class: 'modal-foot' }, cancelText ? button(cancelText, { onClick: () => close(false) }) : null, confirm)),
    );
    document.addEventListener('keydown', onKey);
    root.append(backdrop);
    confirm.focus();
  });
}

export function drawer({ title, subtitle, actions, body, onClose }) {
  const root = document.getElementById('modal-root');
  const close = () => {
    backdrop.remove();
    panel.remove();
    document.removeEventListener('keydown', onKey);
    if (onClose) onClose();
  };
  const onKey = (event) => {
    if (event.key === 'Escape' && !document.querySelector('.modal-backdrop')) close();
  };
  const bodyHost = h('div', { class: 'drawer-body' }, body);
  const backdrop = h('div', { class: 'drawer-backdrop', onclick: close });
  const panel = h('aside', { class: 'drawer' },
    h('div', { class: 'drawer-head' },
      h('div', { style: { flex: 1, minWidth: 0 } }, h('h2', {}, title), subtitle ? h('div', { class: 'muted small' }, subtitle) : null),
      actions || null,
      button('', { icon: 'x', tone: 'ghost icon-only', onClick: close, title: '关闭' })),
    bodyHost);
  document.addEventListener('keydown', onKey);
  root.append(backdrop, panel);
  return { close, body: bodyHost, panel };
}

export function tabs(items, active, onChange) {
  return h('div', { class: 'tabs' }, items.map(([key, label]) => h('button', { class: key === active ? 'active' : '', onclick: () => onChange(key) }, label)));
}

export function segmented(items, active, onChange) {
  const wrap = h('div', { class: 'segmented' });
  const render = (value) => {
    clear(wrap);
    for (const [key, label] of items) wrap.append(h('button', { type: 'button', class: key === value ? 'active' : '', onclick: () => { render(key); onChange(key); } }, label));
  };
  render(active);
  return wrap;
}

export function numberOrNull(value) {
  if (value === '' || value === null || value === undefined) return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

export function usageSummary(usage) {
  const total = (usage && usage.total) || { calls: 0, cache_hits: 0 };
  const remote = total.calls - total.cache_hits;
  const parts = Object.entries((usage && usage.by_purpose) || {}).map(([purpose, values]) => `${PURPOSE[purpose] || purpose}：${values.calls} 次${values.cache_hits ? `（缓存 ${values.cache_hits}）` : ''}`);
  return { text: total.calls ? `调用模型 ${total.calls} 次${total.cache_hits ? `（远程 ${remote}，缓存 ${total.cache_hits}）` : ''}` : '未调用远程模型', detail: parts.join('\n') || '本次没有调用远程模型' };
}
