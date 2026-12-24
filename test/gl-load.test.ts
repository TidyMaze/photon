import { describe, expect, test } from 'vitest';
import { bands } from '../src/gl/load';

describe('bands of a still submit', () => {
  test('a load below one image traces rows of one sample', () => {
    expect(bands({ row: 0, samples: 1 }, 10, 100, 64)).toEqual([{ first: 0, count: 10, samples: 1, whole: false }]);
  });

  test('a load of several images traces them in one draw', () => {
    expect(bands({ row: 0, samples: 1 }, 300, 100, 64)).toEqual([{ first: 0, count: 100, samples: 3, whole: true }]);
  });

  test('never more than 8 samples per draw, nor past the last sample', () => {
    expect(bands({ row: 0, samples: 1 }, 800, 100, 5).map((band) => band.samples)).toEqual([5]);
    expect(bands({ row: 0, samples: 1 }, 2000, 100, 64).map((band) => band.samples)).toEqual([8, 8, 4]);
  });

  test('an image under way keeps its samples, whatever the load became', () => {
    expect(bands({ row: 90, samples: 8 }, 1, 100, 64)).toEqual([{ first: 90, count: 1, samples: 8, whole: false }]);
    expect(bands({ row: 90, samples: 2 }, 400, 100, 64)).toEqual([
      { first: 90, count: 10, samples: 2, whole: true },
      { first: 0, count: 100, samples: 3, whole: true },
      { first: 0, count: 80, samples: 1, whole: false },
    ]);
  });

  test('nothing once the last sample is in', () => {
    expect(bands({ row: 0, samples: 1 }, 100, 100, 0)).toEqual([]);
  });
});
