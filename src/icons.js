/**
 * Bespoke Sibem SVG Icon System (UFF • MCTI • 23ª SNCT)
 * Clean geometric 20x20 line+duotone vector icons replacing OS emojis across the UI.
 */

export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

const ICON_BODIES = {
  live: `<circle cx="10" cy="10" r="3.4" fill="currentColor" stroke="none"/><circle cx="10" cy="10" r="6.8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-opacity="0.45"/>`,
  stop: `<rect x="5" y="5" width="10" height="10" rx="2.4" fill="currentColor" fill-opacity="0.22" stroke="currentColor" stroke-width="1.8"/>`,
  eye: `<path d="M2.2 10c1.9-3.6 4.6-5.4 7.8-5.4s5.9 1.8 7.8 5.4c-1.9 3.6-4.6 5.4-7.8 5.4S4.1 13.6 2.2 10Z" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round"/><circle cx="10" cy="10" r="2.5" fill="currentColor" stroke="none"/>`,
  adult: `<circle cx="10" cy="6.4" r="3.1" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="1.75"/><path d="M4.2 16.8c.7-3.1 2.9-4.8 5.8-4.8s5.1 1.7 5.8 4.8" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>`,
  child: `<circle cx="9.2" cy="7.4" r="2.6" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="1.75"/><path d="M4.6 16.8c.5-2.6 2.2-4 4.6-4s4.1 1.4 4.6 4" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/><path d="M15.4 3.4v3.2M13.8 5h3.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>`,
  quiz: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="1.75"/><circle cx="10" cy="10" r="3.8" fill="none" stroke="currentColor" stroke-width="1.65"/><circle cx="10" cy="10" r="1.4" fill="currentColor" stroke="none"/>`,
  star: `<path d="M10 2.6l2.2 4.5 5 .7-3.6 3.5.9 5-4.5-2.4-4.5 2.4.9-5-3.6-3.5 5-.7L10 2.6Z" fill="currentColor" fill-opacity="0.28" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/>`,
  simulator: `<rect x="4" y="2.6" width="12" height="14.8" rx="2.4" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="1.75"/><rect x="6.5" y="5.2" width="7" height="2.8" rx="0.8" fill="currentColor" fill-opacity="0.3" stroke="none"/><circle cx="7.4" cy="11" r="1" fill="currentColor"/><circle cx="10" cy="11" r="1" fill="currentColor"/><circle cx="12.6" cy="11" r="1" fill="currentColor"/><circle cx="7.4" cy="14" r="1" fill="currentColor"/><circle cx="10" cy="14" r="1" fill="currentColor"/><circle cx="12.6" cy="14" r="1" fill="currentColor"/>`,
  mic: `<rect x="7.1" y="2.8" width="5.8" height="9" rx="2.9" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="1.75"/><path d="M4.6 9.6a5.4 5.4 0 0 0 10.8 0M10 15v2.4M7.4 17.4h5.2" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>`,
  micRec: `<circle cx="10" cy="10" r="4.2" fill="#ef4444" stroke="none"/><circle cx="10" cy="10" r="7.4" fill="none" stroke="#f87171" stroke-width="1.7" stroke-opacity="0.65"/>`,
  waveAudio: `<path d="M3.5 10v0M6.8 6.8v6.4M10 4.2v11.6M13.2 6.8v6.4M16.5 8.4v3.2" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>`,
  camera: `<rect x="2.6" y="5.6" width="14.8" height="10.4" rx="2.4" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.75"/><path d="M7.2 5.6L8.4 3.8h3.2l1.2 1.8" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/><circle cx="10" cy="10.8" r="2.6" fill="none" stroke="currentColor" stroke-width="1.7"/>`,
  cameraOff: `<path d="M4.2 5.6H5a2.4 2.4 0 0 0-2.4 2.4v5.6A2.4 2.4 0 0 0 5 16h9.6M17.4 13.4V8A2.4 2.4 0 0 0 15 5.6h-2.2l-1.2-1.8H8.4" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/><path d="M3 3l14 14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>`,
  tv: `<rect x="2.4" y="4" width="15.2" height="10.2" rx="2" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.75"/><path d="M7 16.8h6M10 14.2v2.6" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>`,
  close: `<path d="M5.5 5.5l9 9M14.5 5.5l-9 9" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>`,
  skip: `<path d="M4.2 5.2l5.8 4.8-5.8 4.8V5.2ZM11 5.2l5.2 4.8-5.2 4.8V5.2Z" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/>`,
  chat: `<path d="M3.2 5.2A2.2 2.2 0 0 1 5.4 3h9.2a2.2 2.2 0 0 1 2.2 2.2v6.6a2.2 2.2 0 0 1-2.2 2.2H8.4l-3.6 3v-3H5.4a2.2 2.2 0 0 1-2.2-2.2V5.2Z" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round"/>`,
  wave: `<path d="M7.2 10.6V4.8a1.1 1.1 0 0 1 2.2 0v4.4M9.4 9.2V3.8a1.1 1.1 0 0 1 2.2 0v5.4M11.6 9.2V4.8a1.1 1.1 0 0 1 2.2 0v5.2M13.8 10V6.8a1.1 1.1 0 0 1 2.2 0v4.8c0 3.2-2.2 5.6-5.2 5.6-2.4 0-4.3-1.4-5.4-3.7l-1.3-2.6a1.1 1.1 0 0 1 1.9-1.1l1.2 1.8" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>`,
  check: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.75"/><path d="M6.8 10.2l2.1 2.2 4.4-4.6" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round"/>`,
  alert: `<path d="M10 3.2L17.2 16a1.1 1.1 0 0 1-.95 1.65H3.75A1.1 1.1 0 0 1 2.8 16L10 3.2Z" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M10 8v4" stroke="currentColor" stroke-width="1.85" stroke-linecap="round"/><circle cx="10" cy="14.6" r="1" fill="currentColor"/>`,
  bulb: `<path d="M7.4 13.4c-.7-1-1.9-2.2-1.9-4.1a4.5 4.5 0 1 1 9 0c0 1.9-1.2 3.1-1.9 4.1-.3.4-.5.9-.5 1.4H7.9c0-.5-.2-1-.5-1.4Z" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><path d="M8.1 17.2h3.8" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>`,
  globe: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.12" stroke="currentColor" stroke-width="1.7"/><ellipse cx="10" cy="10" rx="3.4" ry="7.2" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M3.2 10h13.6M4.4 6.6h11.2M4.4 13.4h11.2" fill="none" stroke="currentColor" stroke-width="1.4"/>`,
  building: `<path d="M3 16.8h14M4.4 7.6h11.2M10 3.2L3.4 7.6h13.2L10 3.2Z" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/><path d="M5.8 7.6v9.2M10 7.6v9.2M14.2 7.6v9.2" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>`,
  spark: `<path d="M10 2.6l1.7 5.7 5.7 1.7-5.7 1.7L10 17.4l-1.7-5.7L2.6 10l5.7-1.7L10 2.6Z" fill="currentColor" fill-opacity="0.2" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/>`,
  rocket: `<path d="M11.6 8.4L15.6 4.4c1 .2 1.2.4 1.4 1.4l-4 4-3.2 3.2-2.8-2.8 3.2-3.2 1.4-1.4Z" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/><path d="M8.8 11.2l-3.6.6 1.8-3.4M8.8 11.2l-.6 3.6 3.4-1.8M4.2 15.8l2-2" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>`,
  atom: `<circle cx="10" cy="10" r="1.7" fill="currentColor"/><ellipse cx="10" cy="10" rx="7.2" ry="3" fill="none" stroke="currentColor" stroke-width="1.5" transform="rotate(30 10 10)"/><ellipse cx="10" cy="10" rx="7.2" ry="3" fill="none" stroke="currentColor" stroke-width="1.5" transform="rotate(-30 10 10)"/><ellipse cx="10" cy="10" rx="7.2" ry="3" fill="none" stroke="currentColor" stroke-width="1.5" transform="rotate(90 10 10)"/>`,
  bot: `<rect x="3.5" y="5.2" width="13" height="10.2" rx="3" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.75"/><path d="M10 2.6v2.6" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/><circle cx="7.6" cy="10.2" r="1.2" fill="currentColor"/><circle cx="12.4" cy="10.2" r="1.2" fill="currentColor"/><path d="M8 13h4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>`,
  thumbUp: `<path d="M6.4 9.2v7.2H4.2a1.2 1.2 0 0 1-1.2-1.2v-4.8a1.2 1.2 0 0 1 1.2-1.2h2.2Zm0 0l2.4-5.2a1.4 1.4 0 0 1 2.6.6v3.2h3.4a1.6 1.6 0 0 1 1.6 1.9l-.9 5a1.8 1.8 0 0 1-1.8 1.5H6.4" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/>`,
  thumbDown: `<path d="M6.4 10.8V3.6H4.2A1.2 1.2 0 0 0 3 4.8v4.8a1.2 1.2 0 0 0 1.2 1.2h2.2Zm0 0l2.4 5.2a1.4 1.4 0 0 0 2.6-.6v-3.2h3.4a1.6 1.6 0 0 0 1.6-1.9l-.9-5A1.8 1.8 0 0 0 13.5 3.6H6.4" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/>`,
  headNo: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.75"/><path d="M7.2 7.2l5.6 5.6M12.8 7.2l-5.6 5.6" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>`,
  victory: `<path d="M7.6 11V4.4a1.2 1.2 0 0 1 2.4 0V10M10.4 10V4.4a1.2 1.2 0 0 1 2.4 0V11M12.8 10.4a1.2 1.2 0 0 1 2.4 0v1.8c0 2.8-2 4.8-5 4.8s-5-2-5-4.8v-1.4a1.2 1.2 0 0 1 2.4 0" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>`,
  smile: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.7"/><circle cx="7.6" cy="8.4" r="1" fill="currentColor"/><circle cx="12.4" cy="8.4" r="1" fill="currentColor"/><path d="M6.8 11.6a3.6 3.6 0 0 0 6.4 0" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>`,
  joy: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.16" stroke="currentColor" stroke-width="1.7"/><path d="M6.6 8.4a1.2 1.2 0 0 1 2 0M11.4 8.4a1.2 1.2 0 0 1 2 0" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round"/><path d="M6.4 11.2h7.2a3.6 3.6 0 0 1-7.2 0Z" fill="currentColor" fill-opacity="0.28" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>`,
  sad: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.7"/><circle cx="7.6" cy="8.6" r="1" fill="currentColor"/><circle cx="12.4" cy="8.6" r="1" fill="currentColor"/><path d="M7.2 13.4a3.2 3.2 0 0 1 5.6 0" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>`,
  surprise: `<circle cx="10" cy="10" r="7.2" fill="currentColor" fill-opacity="0.14" stroke="currentColor" stroke-width="1.7"/><circle cx="7.6" cy="8.2" r="1" fill="currentColor"/><circle cx="12.4" cy="8.2" r="1" fill="currentColor"/><circle cx="10" cy="12.6" r="1.6" fill="currentColor" fill-opacity="0.28" stroke="currentColor" stroke-width="1.5"/>`,
  trophy: `<path d="M6.2 3.4h7.6v4.4a3.8 3.8 0 1 1-7.6 0V3.4Z" fill="currentColor" fill-opacity="0.22" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/><path d="M6.2 5H3.8a1.4 1.4 0 0 0 0 2.8h2.4M13.8 5h2.4a1.4 1.4 0 0 1 0 2.8h-2.4M10 11.6v3.2M7 16.8h6" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"/>`,
  restart: `<path d="M4.2 10a5.8 5.8 0 1 0 1.7-4.1L4.2 7.6" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/><path d="M4.2 3.8v3.8H8" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>`,
  userPlus: `<circle cx="8.2" cy="6.6" r="2.8" fill="currentColor" fill-opacity="0.18" stroke="currentColor" stroke-width="1.7"/><path d="M3.2 16.4c.6-2.8 2.4-4.2 5-4.2s4.4 1.4 5 4.2" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><path d="M15.6 7.4v4.4M13.4 9.6h4.4" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"/>`,
  send: `<path d="M3.2 9.8l13.6-6-3.8 13.4-2.8-5.2-7-2.2Z" fill="currentColor" fill-opacity="0.22" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round"/>`,
};

export function iconSvg(name, extraClass = '') {
  const body = ICON_BODIES[name] || ICON_BODIES.spark;
  const cls = extraClass ? `sb-icon ${extraClass}` : 'sb-icon';
  return `<svg class="${cls}" viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">${body}</svg>`;
}

export function withIcon(name, text, extraClass = '') {
  return `${iconSvg(name, extraClass)}<span>${escapeHtml(text)}</span>`;
}
