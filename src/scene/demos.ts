import type { SceneData } from '../types';
import { cornell } from './demos/cornell';
import { exterieur } from './demos/exterieur';
import { materiaux } from './demos/materiaux';
import { natureMorte } from './demos/nature-morte';

export interface Demo {
  id: string;
  name: string;
  load(): Promise<SceneData>;
}

export const demos: Demo[] = [
  { id: 'nature-morte', name: 'Nature morte', load: natureMorte },
  { id: 'materiaux', name: 'Matériaux', load: materiaux },
  { id: 'cornell', name: 'Boîte de Cornell', load: async () => cornell() },
  { id: 'exterieur', name: 'Extérieur au soleil bas', load: exterieur },
];
