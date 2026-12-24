import { describe, expect, it } from 'vitest';
import {
  blendWeight,
  FADE_SECONDS,
  fadeAfter,
  HOLD_FRAMES,
  joinsMean,
  fitView,
  frameTime,
  MAX_SAMPLES_PER_FRAME,
  MAX_TRACED_PIXELS,
  nextRows,
  nextSamples,
  nextScale,
  pace,
  PHONE_TRACED_PIXELS,
  previewLevel,
  SCALES,
  traceSize,
} from '../src/ui/controller';
import { dolly, ease, frameBounds, lensRadiusFor, orbit, pan, planarDepth, poseFrom, positionOf, type Pose } from '../src/ui/orbit';

const distanceBetween = (a: number[], b: number[]) => Math.hypot(...a.map((x, k) => x - b[k]!));
const pose: Pose = { target: [1, 2, 3], azimuth: 0.4, elevation: 0.2, distance: 5 };

describe('orbit', () => {
  it('reads a camera and puts it back where it was', () => {
    const position = positionOf(poseFrom([4, 5, 6], [1, 2, 3]));
    expect(distanceBetween(position, [4, 5, 6])).toBeLessThan(1e-9);
  });

  it('keeps the distance to the target', () => {
    const turned = orbit(pose, 1.3, -0.7);
    expect(distanceBetween(positionOf(turned), turned.target)).toBeCloseTo(5, 9);
    expect(turned.azimuth).toBeCloseTo(1.7);
  });

  it('does not flip over the poles', () => {
    expect(orbit(pose, 0, 10).elevation).toBeLessThan(Math.PI / 2);
    expect(orbit(pose, 0, -10).elevation).toBeGreaterThan(-Math.PI / 2);
  });

  it('pans the target and the eye together, across the view', () => {
    const facing: Pose = { target: [0, 0, 0], azimuth: 0, elevation: 0, distance: 2 };
    const moved = pan(facing, 0.5, 0.25);
    expect(moved.target).toEqual([1, 0.5, 0]);
    expect(distanceBetween(positionOf(moved), [1, 0.5, 2])).toBeLessThan(1e-9);
  });

  it('never dollies through the target', () => {
    expect(dolly(pose, -1000).distance).toBeGreaterThan(0);
    expect(dolly(pose, 1).distance).toBeGreaterThan(5);
    expect(dolly(pose, -0.1).distance).toBeLessThan(5);
  });

  it('eases towards the goal and lands exactly on it', () => {
    const goal = orbit(pose, 1, 0);
    let current = pose;
    const first = ease(current, goal, 1 / 60);
    expect(first.azimuth).toBeGreaterThan(pose.azimuth);
    expect(first.azimuth).toBeLessThan(goal.azimuth);
    for (let i = 0; i < 120; i++) current = ease(current, goal, 1 / 60);
    expect(current).toEqual(goal);
  });
});

describe('framing', () => {
  it.each([16 / 9, 0.5])('shows the whole bounding box at aspect %f', (aspect) => {
    const fovY = 0.6;
    const camera = frameBounds([-1, 0, -2], [3, 2, 2], fovY, aspect);
    expect(camera.target).toEqual([1, 1, 0]);
    const radius = Math.hypot(4, 2, 4) / 2;
    const distance = distanceBetween(camera.position, camera.target);
    const halfX = Math.atan(Math.tan(fovY / 2) * aspect);
    // The bounding sphere fits in the narrower of the two half angles.
    expect(Math.asin(radius / distance)).toBeLessThanOrEqual(Math.min(fovY / 2, halfX) + 1e-9);
    expect(camera.focusDistance).toBeCloseTo(distance);
  });
});

describe('lens', () => {
  it('is half of the focal length over the f-number, on a 24 mm high sensor', () => {
    // fovY of a 50 mm lens.
    const fovY = 2 * Math.atan(12 / 50);
    expect(lensRadiusFor(2, fovY)).toBeCloseTo(0.0125, 9);
    expect(lensRadiusFor(0, fovY)).toBe(0);
  });

  it('turns a distance along a ray into a depth along the view axis', () => {
    expect(planarDepth(7, 0.5, 0.5, 1, 2)).toBeCloseTo(7);
    const tangent = Math.tan(0.5);
    expect(planarDepth(7, 1, 0.5, 1, 2)).toBeCloseTo(7 / Math.hypot(1, 2 * tangent));
  });
});

describe('render scale', () => {
  // A frame costs its pixel count.
  const run = (fullCost: number, start = SCALES.length - 1) => {
    const visited = [start];
    for (let i = 0; i < 20; i++) {
      const at = visited.at(-1)!;
      visited.push(nextScale(at, fullCost * SCALES[at]! ** 2, 14));
    }
    return visited;
  };

  it.each([3, 14, 17, 30, 60, 150])('settles within the budget for a full frame of %f ms', (fullCost) => {
    const visited = run(fullCost);
    const end = visited.at(-1)!;
    expect(new Set(visited.slice(-8)).size).toBe(1);
    expect(end === 0 || fullCost * SCALES[end]! ** 2 <= 14 * 1.2).toBe(true);
    if (fullCost <= 14) expect(end).toBe(SCALES.length - 1);
  });

  it('goes back up when the frame becomes cheap', () => {
    expect(run(5, 0).at(-1)).toBe(SCALES.length - 1);
  });

  it('stays in bounds', () => {
    expect(nextScale(0, 1000, 14)).toBe(0);
    expect(nextScale(SCALES.length - 1, 0, 14)).toBe(SCALES.length - 1);
  });
});

describe('samples per frame', () => {
  const run = (perSample: number, start = 1) => {
    const visited = [start];
    for (let i = 0; i < 30; i++) visited.push(nextSamples(visited.at(-1)!, 1 + perSample * visited.at(-1)!, 14));
    return visited;
  };

  it.each([0.5, 1, 3, 6])('fills the budget at %f ms per sample without oscillating', (perSample) => {
    const visited = run(perSample);
    const end = visited.at(-1)!;
    expect(new Set(visited.slice(-10)).size).toBe(1);
    expect(1 + perSample * end).toBeLessThanOrEqual(14 * 1.2);
    if (end < MAX_SAMPLES_PER_FRAME) expect(1 + perSample * (end + 1)).toBeGreaterThan(14 * 0.6);
  });

  it('keeps its count for a frame only slightly over the budget', () => {
    expect(nextSamples(2, 16, 14)).toBe(2);
  });

  it('drops at once when a frame is too long, and stays within 1 and 8', () => {
    expect(nextSamples(16, 160, 14)).toBeLessThanOrEqual(2);
    expect(nextSamples(1, 500, 14)).toBe(1);
    // Room for small windows and fast GPUs, yet a wrong measure never makes a submit of seconds.
    expect(run(0.001).at(-1)).toBe(8);
  });
});

describe('preview level', () => {
  it('is the adapted one while moving, and full resolution once the camera has stopped', () => {
    const full = SCALES.length - 1;
    // A drag can pause for a frame or two: no switch for that.
    expect([1, 2].map((frame) => previewLevel(frame, 0))).toEqual([0, 0]);
    expect([3, 8].map((frame) => previewLevel(frame, 0))).toEqual([full, full]);
  });
});

describe('from the denoised frame to the mean', () => {
  it('starts on the denoised frame, ends on the mean, without a step', () => {
    expect(blendWeight(0)).toBe(0);
    expect(blendWeight(1e6)).toBe(1);
    let previous = 0;
    for (let samples = 1; samples <= 80; samples++) {
      const weight = blendWeight(samples);
      expect(weight).toBeGreaterThanOrEqual(previous);
      expect(weight - previous).toBeLessThan(0.1);
      previous = weight;
    }
    expect(previous).toBe(1);
  });
});

describe('traced size', () => {
  it('follows the device pixels up to the cap, keeping the shape', () => {
    expect(traceSize(800, 600, 1)).toEqual({ canvas: [800, 600], trace: [800, 600] });
    const { canvas, trace } = traceSize(1728, 1117, 2);
    expect(canvas).toEqual([3456, 2234]);
    expect(trace[0] * trace[1]).toBeLessThanOrEqual(MAX_TRACED_PIXELS);
    expect(trace[0] * trace[1]).toBeGreaterThan(0.98 * MAX_TRACED_PIXELS);
    expect(trace[0] / trace[1]).toBeCloseTo(3456 / 2234, 2);
  });
});

describe('traced size on a phone', () => {
  it('takes a lower cap, keeping the shape and the canvas', () => {
    const { canvas, trace } = traceSize(390, 844, 3, PHONE_TRACED_PIXELS);
    expect(PHONE_TRACED_PIXELS).toBe(700_000);
    expect(canvas).toEqual([1170, 2532]);
    expect(trace[0] * trace[1]).toBeLessThanOrEqual(PHONE_TRACED_PIXELS);
    expect(trace[0] * trace[1]).toBeGreaterThan(0.98 * PHONE_TRACED_PIXELS);
    expect(trace[0] / trace[1]).toBeCloseTo(1170 / 2532, 2);
  });
});

describe('pacing of WebGL draws, timed to the refresh of the display', () => {
  it('grows work done within a refresh, shrinks work that takes several', () => {
    expect(pace(16.7, 16.7)).toBe(1);
    expect(pace(33.3, 16.7)).toBe(-1);
    expect(pace(23, 16.7)).toBe(0);
  });
  it('still grows on a display held at 30 Hz, and shrinks above 30 ms on one at 120 Hz', () => {
    expect(pace(33.3, 33.3)).toBe(1);
    expect(pace(66.7, 33.3)).toBe(-1);
    expect(pace(33.3, 8.3)).toBe(-1);
  });
  it('adapts the rows of a submit between one row and the most allowed', () => {
    expect(nextRows(100, 16.7, 16.7, 1000)).toBe(150);
    expect(nextRows(900, 16.7, 16.7, 1000)).toBe(1000);
    expect(nextRows(100, 50, 16.7, 1000)).toBe(50);
    expect(nextRows(1, 500, 16.7, 1000)).toBe(1);
    expect(nextRows(1, 16.7, 16.7, 1000)).toBe(2);
    expect(nextRows(100, 23, 16.7, 1000)).toBe(100);
  });
});

describe('field of view of a narrow picture', () => {
  const degrees = (angle: number) => (angle * Math.PI) / 180;
  const halfWidth = ({ fovY, back }: { fovY: number; back: number }, aspect: number) => back * Math.tan(fovY / 2) * aspect;
  const at43 = (fovY: number) => Math.tan(fovY / 2) * (4 / 3);
  it('leaves a picture of 4:3 or wider alone', () => {
    for (const aspect of [4 / 3, 16 / 9]) expect(fitView(degrees(40), aspect)).toEqual({ fovY: degrees(40), back: 1 });
  });
  it('widens a slightly narrower one, keeping the width seen at 4:3', () => {
    const fit = fitView(degrees(40), 1);
    expect(fit.back).toBe(1);
    expect(fit.fovY).toBeGreaterThan(degrees(40));
    expect(halfWidth(fit, 1)).toBeCloseTo(at43(degrees(40)), 9);
  });
  it('stops widening at 75 degrees and steps back for the rest', () => {
    const fit = fitView(degrees(40), 390 / 844);
    expect(fit.fovY).toBeCloseTo(degrees(75), 9);
    expect(fit.back).toBeGreaterThan(1);
    expect(halfWidth(fit, 390 / 844)).toBeCloseTo(at43(degrees(40)), 9);
  });
  it('never narrows a scene that is already wider than the ceiling', () => {
    const fit = fitView(degrees(90), 0.5);
    expect(fit.fovY).toBeCloseTo(degrees(90), 9);
    expect(halfWidth(fit, 0.5)).toBeCloseTo(at43(degrees(90)), 9);
  });
});

describe('the time of a preview frame', () => {
  it('is the one of the GPU, unless too short to be true', () => {
    expect(frameTime(6, 21)).toBe(6);
    // Safari: 0 to 0.2 ms for a whole frame.
    expect(frameTime(0, 21)).toBe(21);
    expect(frameTime(0.2, 21)).toBe(21);
  });
});

describe('from the loading of a view to its OIDN picture', () => {
  it('fades to it over the same time at any frame rate', () => {
    expect(FADE_SECONDS).toBe(0.2);
    for (const rate of [30, 60, 120]) {
      let fade = 0;
      for (let frame = 0; frame < rate * FADE_SECONDS - 1e-9; frame++) {
        expect(fade).toBeLessThan(1);
        fade = fadeAfter(fade, 1 / rate);
      }
      expect(fade).toBeCloseTo(1, 9);
    }
    expect(fadeAfter(0.9, 0.1)).toBe(1);
  });
  it('counts the preview frames of a camera that has stopped in the mean, not the first ones, which a drag can pause on', () => {
    expect([1, HOLD_FRAMES, HOLD_FRAMES + 1, 8].map(joinsMean)).toEqual([false, false, true, true]);
  });
});
