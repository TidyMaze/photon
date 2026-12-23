import type { CameraDesc, SceneData } from '../types';
import { cameraUniform } from '../render/camera';
import { fitView } from './controller';
import { ease, planarDepth, poseFrom, positionOf, type Pose } from './orbit';
import type { Callbacks, Settings, View } from './viewer';

export const MAX_SAMPLES = 4096;
// Denoised frames after the last change, so its history settles before accumulation starts.
export const SETTLE_FRAMES = 8;
export const BLOOM = 0.03;
// Indirect light clamp while moving only: the accumulated image stays unbiased.
export const MOVING_CLAMP = 10;

/** What both viewers do alike: the camera, the settings and the order of loads. */
export abstract class BaseViewer {
  readonly settings: Settings = { exposure: 0, lensRadius: 0, focusDistance: 1, denoise: true };
  protected scene?: SceneData;
  protected goal: Pose = poseFrom([0, 0, 1], [0, 0, 0]);
  protected pose = this.goal;
  protected waiting: (() => void)[] = [];
  protected redisplay = false;
  protected saveName?: string;
  protected stopped = false;
  /** Scene loads, resizes and environment changes run one after the other. */
  private tasks: Promise<unknown> = Promise.resolve();

  protected constructor(
    protected readonly canvas: HTMLCanvasElement,
    protected readonly callbacks: Callbacks,
  ) {}

  /** Something in the picture changed: back to the preview, and restart accumulating. */
  protected abstract invalidate(resetHistory: boolean): void;

  get currentScene(): SceneData | undefined {
    return this.scene;
  }

  private get fit() {
    return fitView(this.scene!.camera.fovY, this.canvas.width / this.canvas.height);
  }

  /** The vertical field of view of the picture: wider than the scene's own when the canvas is narrow. */
  get fovY(): number {
    return this.fit.fovY;
  }

  /** Height seen at the distance of the target, for one unit of that distance. */
  get spread(): number {
    const { fovY, back } = this.fit;
    return 2 * Math.tan(fovY / 2) * back;
  }

  get view(): View {
    // The focus follows the eye: give it for where the eye is going.
    const focusDistance = this.settings.focusDistance * (this.goal.distance / this.pose.distance);
    return { pose: this.goal, settings: { ...this.settings, focusDistance } };
  }

  /** Resolves once a frame of the accumulated image is done on the GPU, so on screen. */
  drawn(): Promise<void> {
    return new Promise((resolve) => this.waiting.push(resolve));
  }

  update(changes: Partial<Settings>): void {
    Object.assign(this.settings, changes);
    const onlyExposure = Object.keys(changes).every((key) => key === 'exposure');
    if (onlyExposure) this.redisplay = true;
    else this.invalidate(true);
  }

  move(change: (pose: Pose) => Pose): void {
    this.goal = change(this.goal);
  }

  savePng(name: string): void {
    this.saveName = name;
    this.redisplay = true;
  }

  protected queue(task: () => Promise<void>): Promise<void> {
    const run = this.tasks.then(task);
    this.tasks = run.catch(() => undefined);
    return run;
  }

  protected look(scene: SceneData, view?: View): void {
    this.scene = scene;
    const { position, target, exposure, lensRadius, focusDistance } = scene.camera;
    this.goal = this.pose = view?.pose ?? poseFrom(position, target);
    Object.assign(this.settings, view?.settings ?? { exposure, lensRadius, focusDistance });
  }

  /** Eases the eye towards where it is going. */
  protected follow(seconds: number): void {
    if (this.pose === this.goal) return;
    // Focus stays on what it was on: it follows the eye.
    const before = this.pose.distance;
    this.pose = ease(this.pose, this.goal, seconds);
    this.settings.focusDistance *= this.pose.distance / before;
    this.invalidate(false);
  }

  /** How much farther than the pose the eye of a narrow picture stands. */
  private get retreat(): number {
    return this.pose.distance * (this.fit.back - 1);
  }

  /** `cameraUniform` words of what is on screen. */
  protected camera(width: number, height: number): Float32Array {
    const desc: CameraDesc = {
      ...this.scene!.camera,
      fovY: this.fovY,
      position: positionOf({ ...this.pose, distance: this.pose.distance + this.retreat }),
      target: this.pose.target,
      lensRadius: this.settings.lensRadius,
      focusDistance: this.settings.focusDistance + this.retreat,
    };
    return cameraUniform(desc, width, height);
  }

  /** Focuses on a point seen `distance` away from the eye, at (u, v). Null on the sky. */
  protected focusOn(distance: number, u: number, v: number): number | null {
    if (distance <= 0) return null;
    const focusDistance = planarDepth(distance, u, v, this.fovY, this.canvas.width / this.canvas.height) - this.retreat;
    this.update({ focusDistance });
    return focusDistance;
  }

  /** Saves the canvas if asked for: call in the same task as the draw, or it is already presented and empty. */
  protected download(): void {
    const name = this.saveName;
    if (!name) return;
    this.saveName = undefined;
    this.canvas.toBlob((blob) => {
      if (!blob) return this.callbacks.error('L’image n’a pas pu être enregistrée.');
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href));
    }, 'image/png');
  }
}
