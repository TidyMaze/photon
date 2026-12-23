import { demos } from './scene/demos';
import { loadGltf } from './scene/gltf';
import type { SceneData, Vec3 } from './types';
import { bindControls } from './ui/controls';
import { frameBounds, lensRadiusFor } from './ui/orbit';
import { Viewer, type Status, type View } from './ui/viewer';

const DEFAULT_SCENE = 'nature-morte';
// Positions of the aperture slider, 0 being closed.
const F_NUMBERS = [0, 16, 11, 8, 5.6, 4, 2.8, 2, 1.4];
const PICTURES: Record<Status['picture'], string> = {
  preview: 'aperçu',
  blend: 'affinage',
  mean: 'affinage',
  oidn: 'débruitée',
  done: 'terminée',
};
const number = (value: number, digits = 0) =>
  value.toLocaleString('fr-FR', { minimumFractionDigits: digits, maximumFractionDigits: digits });
const degrees = (radians: number) => (radians * 180) / Math.PI;

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = element<HTMLCanvasElement>('view');
const panel = element('panel');
const toggle = element<HTMLButtonElement>('toggle');
const sceneSelect = element<HTMLSelectElement>('scene');
const exposure = element<HTMLInputElement>('exposure');
const aperture = element<HTMLInputElement>('aperture');
const focus = element<HTMLInputElement>('focus');
const denoise = element<HTMLInputElement>('denoise');
const sunHeight = element<HTMLInputElement>('sun-height');
const sunDirection = element<HTMLInputElement>('sun-direction');

function say(text: string, action?: { label: string; run(): void }): void {
  const button = element<HTMLButtonElement>('message-action');
  element('message').hidden = !text;
  element('message-text').textContent = text;
  button.hidden = !action;
  button.textContent = action?.label ?? '';
  button.onclick = action?.run ?? null;
}

const PREPARING = 'Préparation du rendu…';
const RECOVERING = 'La carte graphique a été relancée, reprise du rendu…';
// A device lost again this soon is not worth another try.
const RETRY_AFTER_MS = 30_000;

/** Removes a progress message. One with a button is an error: it stays. */
function done(): void {
  if (element('message-action').hidden) say('');
}

const complain = (text: string) => say(text, { label: 'Fermer', run: () => say('') });
const reason = (error: unknown) => (error instanceof Error ? error.message : String(error));

function write(id: string, text: string): void {
  const target = element(id);
  if (target.textContent !== text) target.textContent = text;
}

function showStatus(status: Status): void {
  write('picture', PICTURES[status.picture]);
  write('samples', String(status.samples));
  write('time', status.ms ? `${number(status.ms, 1)} ms` : '');
  write('triangles', number(status.triangles));
  write('resolution', `${status.width} × ${status.height}`);
}

async function start(): Promise<void> {
  // A lost device ends its viewer: what the old one still has to say is ignored.
  let generation = 0;
  const createViewer = () => {
    const mine = ++generation;
    return Viewer.create(canvas, {
      status: showStatus,
      error: (text) => mine === generation && complain(text),
      lost: () => void recover(),
    });
  };
  let viewer = await createViewer();

  const showLens = () => {
    const { lensRadius, focusDistance } = viewer.settings;
    const stop = Number(aperture.value);
    write('aperture-value', lensRadius === 0 ? 'fermée' : `f/${number(F_NUMBERS[stop]!, F_NUMBERS[stop]! % 1 ? 1 : 0)}`);
    write('focus-value', `${number(focusDistance, 2)} m`);
    focus.value = String(Math.log10(focusDistance));
    // A screen reader would otherwise say the position of the slider.
    for (const slider of [aperture, focus]) slider.setAttribute('aria-valuetext', element(`${slider.id}-value`).textContent!);
  };

  const showSettings = () => {
    const { exposure: stops, lensRadius } = viewer.settings;
    exposure.value = String(stops);
    write('exposure-value', number(stops, 1));
    // The stop nearest to the lens of the scene.
    const gap = (stop: number) => Math.abs(lensRadiusFor(F_NUMBERS[stop]!, viewer.fovY) - lensRadius);
    aperture.value = String(F_NUMBERS.map((_, stop) => stop).reduce((best, stop) => (gap(stop) < gap(best) ? stop : best)));
    showLens();
    const environment = viewer.currentScene!.environment;
    element('sun').hidden = environment.kind !== 'sky';
    if (environment.kind !== 'sky') return;
    sunHeight.value = String(Math.round(degrees(environment.sunElevation)));
    sunDirection.value = String(Math.round(degrees(environment.sunAzimuth)));
    showSun();
  };

  const showSun = () => {
    write('sun-height-value', `${sunHeight.value}°`);
    write('sun-direction-value', `${sunDirection.value}°`);
  };

  // Only the last thing asked for is shown, whatever finishes loading first.
  let request = 0;
  // The scene asked for and not yet on screen.
  let pending: { label: string; load: () => Promise<SceneData> } | undefined;
  async function open(label: string, load: () => Promise<SceneData>, view?: View): Promise<void> {
    const mine = ++request;
    pending = { label, load };
    say(view ? RECOVERING : `Chargement de «\u00a0${label}\u00a0»…`);
    try {
      const scene = await load();
      if (mine !== request) return;
      if (!view) say(PREPARING);
      await viewer.load(scene, view);
      if (mine !== request) return;
      showSettings();
      await viewer.drawn();
      if (mine !== request) return;
      pending = undefined;
      done();
    } catch (error) {
      if (mine !== request) return;
      pending = undefined;
      complain(`Impossible d’ouvrir «\u00a0${label}\u00a0». Détail technique : ${reason(error)}`);
    }
  }

  const giveUp = () => {
    panel.inert = true;
    say('La carte graphique a été perdue.', { label: 'Recharger la page', run: () => location.reload() });
  };
  let recoveredAt = -Infinity;
  async function recover(): Promise<void> {
    const { view, currentScene: scene } = viewer;
    viewer.dispose();
    generation++;
    request++;
    if (performance.now() - recoveredAt < RETRY_AFTER_MS) return giveUp();
    say(RECOVERING);
    try {
      viewer = await createViewer();
    } catch (error) {
      console.warn(error);
      return giveUp();
    }
    recoveredAt = performance.now();
    viewer.update({ denoise: denoise.checked });
    if (pending) await open(pending.label, pending.load);
    else if (scene) await open(sceneSelect.selectedOptions[0]!.text, async () => scene, view);
  }

  const fileOption = new Option('', '');
  fileOption.hidden = true;
  sceneSelect.append(...demos.map((demo) => new Option(demo.name, demo.id)), fileOption);
  const openDemo = (id: string) => {
    const demo = demos.find((candidate) => candidate.id === id) ?? demos.find((candidate) => candidate.id === DEFAULT_SCENE)!;
    sceneSelect.value = demo.id;
    return open(demo.name, demo.load);
  };
  sceneSelect.addEventListener('change', () => void openDemo(sceneSelect.value));

  async function loadModelFile(file: File): Promise<SceneData> {
    const url = URL.createObjectURL(file);
    try {
      const scene = await loadGltf(file.name.toLowerCase().endsWith('.gltf') ? url : new Uint8Array(await file.arrayBuffer()));
      const min: Vec3 = [Infinity, Infinity, Infinity];
      const max: Vec3 = [-Infinity, -Infinity, -Infinity];
      scene.positions.forEach((value, i) => {
        min[i % 3] = Math.min(min[i % 3]!, value);
        max[i % 3] = Math.max(max[i % 3]!, value);
      });
      scene.camera = frameBounds(min, max, scene.camera.fovY, canvas.width / canvas.height);
      return scene;
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // Kept until the next sky replaces it: a new device reads it again.
  let skyUrl = '';
  async function openSky(file: File): Promise<void> {
    const url = URL.createObjectURL(file);
    say(`Chargement de «\u00a0${file.name}\u00a0»…`);
    try {
      await viewer.setEnvironment({ kind: 'hdr', url, rotation: 0, intensity: 1 });
      URL.revokeObjectURL(skyUrl);
      skyUrl = url;
      showSettings();
      await viewer.drawn();
      done();
    } catch (error) {
      URL.revokeObjectURL(url);
      complain(`Impossible d’ouvrir «\u00a0${file.name}\u00a0». Détail technique : ${reason(error)}`);
    }
  }

  window.addEventListener('dragover', (event) => event.preventDefault());
  window.addEventListener('drop', (event) => {
    event.preventDefault();
    const file = event.dataTransfer?.files[0];
    if (!file) return;
    if (/\.hdr$/i.test(file.name)) void openSky(file);
    else if (/\.(glb|gltf)$/i.test(file.name)) {
      void open(file.name, async () => {
        const scene = await loadModelFile(file);
        fileOption.text = file.name;
        sceneSelect.value = '';
        return scene;
      });
    } else complain(`«\u00a0${file.name}\u00a0» n’est pas pris en charge. Déposez un fichier .glb, .gltf ou .hdr.`);
  });

  exposure.addEventListener('input', () => {
    viewer.update({ exposure: Number(exposure.value) });
    write('exposure-value', number(Number(exposure.value), 1));
  });
  aperture.addEventListener('input', () => {
    viewer.update({ lensRadius: lensRadiusFor(F_NUMBERS[Number(aperture.value)]!, viewer.fovY) });
    showLens();
  });
  focus.addEventListener('input', () => {
    viewer.update({ focusDistance: 10 ** Number(focus.value) });
    showLens();
  });
  denoise.addEventListener('change', () => viewer.update({ denoise: denoise.checked }));
  element('save').addEventListener('click', () => viewer.savePng(`photon-${sceneSelect.value || 'image'}.png`));

  // A new sky takes a moment: one at a time, and then the latest sliders.
  let skyBusy = false;
  let skyStale = false;
  async function moveSun(): Promise<void> {
    showSun();
    skyStale = true;
    if (skyBusy) return;
    skyBusy = true;
    while (skyStale) {
      skyStale = false;
      const environment = viewer.currentScene?.environment;
      if (environment?.kind !== 'sky') break;
      await viewer.setEnvironment({
        ...environment,
        sunElevation: (Number(sunHeight.value) * Math.PI) / 180,
        sunAzimuth: (Number(sunDirection.value) * Math.PI) / 180,
      }).catch((error: unknown) => complain(`Impossible de déplacer le soleil : ${reason(error)}`));
    }
    skyBusy = false;
  }
  sunHeight.addEventListener('input', () => void moveSun());
  sunDirection.addEventListener('input', () => void moveSun());

  const showPanel = (shown: boolean) => {
    panel.hidden = !shown;
    toggle.setAttribute('aria-expanded', String(shown));
  };
  toggle.addEventListener('click', () => showPanel(!!panel.hidden));
  window.addEventListener('keydown', (event) => {
    // A select uses letters to jump between its options.
    if (event.key.toLowerCase() !== 'h' || event.metaKey || event.ctrlKey || event.target instanceof HTMLSelectElement) return;
    showPanel(!!panel.hidden);
    if (panel.hidden) toggle.focus();
  });

  bindControls(canvas, () => viewer, showLens);
  await openDemo(new URLSearchParams(location.search).get('scene') ?? DEFAULT_SCENE);
}

start().catch((error: unknown) => {
  console.warn(error);
  panel.hidden = toggle.hidden = true;
  say(
    'Photon a besoin de WebGPU, que ce navigateur ne fournit pas. Ouvrez cette page avec une version récente de ' +
      'Google Chrome ou de Microsoft Edge, accélération graphique activée.',
  );
});
