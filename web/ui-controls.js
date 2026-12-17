const fullscreen = document.querySelector('[data-window-fullscreen]');
const close = document.querySelector('[data-window-close]');
const nativeClose = window.webkit?.messageHandlers?.inspectionClose;

if (close && nativeClose) {
  close.hidden = false;
  close.addEventListener('click', () => nativeClose.postMessage(null));
}
if (fullscreen && document.fullscreenEnabled) {
  fullscreen.hidden = false;
  const update = () => {
    const active = Boolean(document.fullscreenElement);
    fullscreen.setAttribute('aria-pressed', String(active));
    fullscreen.textContent = active ? '退出全屏' : '全屏';
  };
  fullscreen.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch (error) {
      const notice = document.getElementById('notice');
      if (notice) notice.textContent = '无法切换全屏 · ' + error.message;
    }
  });
  document.addEventListener('fullscreenchange', update);
  update();
}

let drag;
let suppressClick;
const switchWidth = 20;
document.addEventListener('pointerdown', event => {
  if (!event.isPrimary || event.button !== 0) return;
  suppressClick = undefined;
  const input = event.target;
  if (input instanceof HTMLInputElement && input.type === 'checkbox' && !input.matches(':disabled')) {
    drag = {input, x:event.clientX, pointer:event.pointerId, moved:false};
  }
});
document.addEventListener('pointermove', event => {
  if (!drag || drag.pointer !== event.pointerId) return;
  const distance = event.clientX - drag.x;
  if (!drag.moved && Math.abs(distance) < 7) return;
  drag.moved = true;
  drag.input.dataset.dragging = '';
  const offset = (drag.input.checked ? switchWidth : 0) + distance;
  drag.input.style.setProperty('--switch-offset', Math.max(0, Math.min(switchWidth, offset)) + 'px');
});
function finishDrag(event) {
  if (!drag || drag.pointer !== event.pointerId) return;
  const {input, x, moved} = drag;
  drag = undefined;
  input.style.removeProperty('--switch-offset');
  delete input.dataset.dragging;
  if (event.type === 'pointerup' && moved) {
    const checked = event.clientX - x > 0;
    if (checked !== input.checked) input.click();
    suppressClick = input;
    setTimeout(() => { if (suppressClick === input) suppressClick = undefined; }, 300);
  }
}
document.addEventListener('pointerup', finishDrag);
document.addEventListener('pointercancel', finishDrag);
document.addEventListener('click', event => {
  if (suppressClick === event.target && event.detail > 0) {
    event.preventDefault();
    event.stopImmediatePropagation();
    suppressClick = undefined;
  }
}, true);
