import { dolly, orbit, pan } from './orbit';
import type { Viewer } from './viewer';

export type AnyViewer = Pick<Viewer, keyof Viewer>;

const RADIANS_PER_PIXEL = 0.005;
const KEY_STEP = 0.1;

/** Mouse, touch and keyboard moves of the camera. */
export function bindControls(canvas: HTMLCanvasElement, viewer: () => AnyViewer, onFocus: () => void): () => void {
  // A new canvas takes new listeners: the old ones, those of the window too, have to go.
  const bound = new AbortController();
  const { signal } = bound;
  const pointers = new Map<number, { x: number; y: number; panning: boolean }>();
  // Screen pixels to units of the distance to the target.
  const panScale = () => viewer().spread / canvas.clientHeight;
  const panBy = (dx: number, dy: number) => viewer().move((pose) => pan(pose, -dx * panScale(), dy * panScale()));

  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, panning: event.button === 2 || event.shiftKey });
  }, { signal });
  const release = (event: PointerEvent) => pointers.delete(event.pointerId);
  canvas.addEventListener('pointerup', release, { signal });
  canvas.addEventListener('pointercancel', release, { signal });
  canvas.addEventListener('contextmenu', (event) => event.preventDefault(), { signal });

  canvas.addEventListener('pointermove', (event) => {
    const pointer = pointers.get(event.pointerId);
    if (!pointer || !viewer().currentScene) return;
    const [dx, dy] = [event.clientX - pointer.x, event.clientY - pointer.y];
    const other = [...pointers.entries()].find(([id]) => id !== event.pointerId)?.[1];
    if (other) {
      const before = Math.hypot(pointer.x - other.x, pointer.y - other.y);
      const after = Math.hypot(event.clientX - other.x, event.clientY - other.y);
      if (before > 0 && after > 0) viewer().move((pose) => dolly(pose, Math.log(before / after)));
      // The middle of the two fingers moves by half of this one.
      panBy(dx / 2, dy / 2);
    } else if (pointer.panning) {
      panBy(dx, dy);
    } else {
      viewer().move((pose) => orbit(pose, -dx * RADIANS_PER_PIXEL, dy * RADIANS_PER_PIXEL));
    }
    pointer.x = event.clientX;
    pointer.y = event.clientY;
  }, { signal });

  canvas.addEventListener(
    'wheel',
    (event) => {
      event.preventDefault();
      // A trackpad pinch arrives as a wheel with ctrlKey and small deltas.
      viewer().move((pose) => dolly(pose, event.deltaY * (event.ctrlKey ? 0.01 : 0.001)));
    },
    { passive: false, signal },
  );

  canvas.addEventListener('dblclick', (event) => {
    void viewer().focusAt(event.offsetX / canvas.clientWidth, event.offsetY / canvas.clientHeight).then(onFocus);
  }, { signal });

  const keys: Record<string, Parameters<Viewer['move']>[0]> = {
    ArrowLeft: (pose) => orbit(pose, -KEY_STEP, 0),
    ArrowRight: (pose) => orbit(pose, KEY_STEP, 0),
    ArrowUp: (pose) => orbit(pose, 0, KEY_STEP),
    ArrowDown: (pose) => orbit(pose, 0, -KEY_STEP),
    '+': (pose) => dolly(pose, -KEY_STEP),
    '=': (pose) => dolly(pose, -KEY_STEP),
    '-': (pose) => dolly(pose, KEY_STEP),
  };
  window.addEventListener('keydown', (event) => {
    const change = keys[event.key];
    // Arrows belong to the panel when the focus is in it: they set its controls and scroll it.
    const inControl = event.target instanceof Element && event.target.closest('aside, input, select') !== null;
    if (!change || inControl || event.metaKey || event.ctrlKey || event.altKey) return;
    event.preventDefault();
    viewer().move(change);
  }, { signal });
  return () => bound.abort();
}
