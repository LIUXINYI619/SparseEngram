// A small unified stroke icon set (24x24 grid, 2px stroke).
const P = (d) => ['path', { d }];
const C = (cx, cy, r) => ['circle', { cx, cy, r }];
const R = (x, y, width, height, rx = 2) => ['rect', { x, y, width, height, rx }];

const ICONS = {
  chat: [P('M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z'), P('M8 9h8'), P('M8 13h5')],
  files: [P('M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'), P('M14 2v6h6'), P('M8 13h8'), P('M8 17h6')],
  nodes: [C(18, 5, 2.5), C(6, 12, 2.5), C(18, 19, 2.5), P('M8.3 13.3l7.4 4.4'), P('M15.7 6.3l-7.4 4.4')],
  activity: [P('M22 12h-4l-3 9L9 3l-3 9H2')],
  sliders: [P('M4 21v-7'), P('M4 10V3'), P('M12 21v-9'), P('M12 8V3'), P('M20 21v-5'), P('M20 12V3'), P('M1 14h6'), P('M9 8h6'), P('M17 16h6')],
  upload: [P('M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'), P('M17 8l-5-5-5 5'), P('M12 3v12')],
  download: [P('M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'), P('M7 10l5 5 5-5'), P('M12 15V3')],
  send: [P('M22 2 11 13'), P('M22 2l-7 20-4-9-9-4z')],
  plus: [P('M12 5v14'), P('M5 12h14')],
  trash: [P('M3 6h18'), P('M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2'), P('M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6')],
  refresh: [P('M21 12a9 9 0 1 1-2.6-6.4L21 8'), P('M21 3v5h-5')],
  play: [P('M6 4l14 8-14 8z')],
  x: [P('M18 6 6 18'), P('M6 6l12 12')],
  check: [P('M20 6 9 17l-5-5')],
  alert: [P('M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z'), P('M12 9v4'), P('M12 17h.01')],
  info: [C(12, 12, 10), P('M12 16v-4'), P('M12 8h.01')],
  search: [C(11, 11, 7), P('M21 21l-4.3-4.3')],
  clock: [C(12, 12, 10), P('M12 6v6l4 2')],
  cpu: [R(4, 4, 16, 16, 2), R(9, 9, 6, 6, 1), P('M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3')],
  cloud: [P('M18 10h-1.3A8 8 0 1 0 9 20h9a5 5 0 0 0 0-10z')],
  database: [P('M3 5c0 1.7 4 3 9 3s9-1.3 9-3-4-3-9-3-9 1.3-9 3z'), P('M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5'), P('M3 12c0 1.7 4 3 9 3s9-1.3 9-3')],
  link: [P('M10 13a5 5 0 0 0 7.5.5l3-3a5 5 0 0 0-7-7l-1.7 1.7'), P('M14 11a5 5 0 0 0-7.5-.5l-3 3a5 5 0 0 0 7 7l1.7-1.7')],
  branch: [C(6, 6, 3), C(6, 18, 3), C(18, 6, 3), P('M6 9v6'), P('M18 9a9 9 0 0 1-9 9')],
  edit: [P('M12 20h9'), P('M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z')],
  eye: [P('M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z'), C(12, 12, 3)],
  chevronRight: [P('M9 18l6-6-6-6')],
  chevronDown: [P('M6 9l6 6 6-6')],
  columns: [R(3, 3, 18, 18, 2), P('M12 3v18')],
  zap: [P('M13 2 3 14h9l-1 8 10-12h-9l1-8z')],
  layers: [P('M12 2 2 7l10 5 10-5z'), P('M2 17l10 5 10-5'), P('M2 12l10 5 10-5')],
  target: [C(12, 12, 10), C(12, 12, 6), C(12, 12, 2)],
  split: [P('M16 3h5v5'), P('M8 3H3v5'), P('M12 22v-8.3a4 4 0 0 0-1.2-2.8L3 3'), P('M21 3l-7.8 7.8a4 4 0 0 0-1.2 2.8V22')],
  key: [C(7.5, 15.5, 5.5), P('M11.5 11.5 21 2'), P('M16 7l3 3'), P('M19 4l2 2')],
  logo: [C(6, 6, 2), C(18, 6, 2), C(12, 12, 2.4), C(6, 18, 2), C(18, 18, 2), P('M7.6 7.6l2.7 2.7M16.4 7.6l-2.7 2.7M7.6 16.4l2.7-2.7M16.4 16.4l-2.7-2.7')],
  scale: [P('M12 3v18'), P('M5 7h14'), P('M5 7l-3 7a4 4 0 0 0 6 0z'), P('M19 7l-3 7a4 4 0 0 0 6 0z')],
};

const SVG = 'http://www.w3.org/2000/svg';

export function icon(name, size = 18, extraClass = '') {
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', size);
  svg.setAttribute('height', size);
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('class', `icon ${extraClass}`.trim());
  for (const [tag, attrs] of ICONS[name] || ICONS.info) {
    const node = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    svg.append(node);
  }
  return svg;
}
