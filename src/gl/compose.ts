import { composer } from '../shaders/compose';

/** The GLSL twin of `shader`: joins the modules of `src/gl/shaders`. */
export const glsl = composer(import.meta.glob<string>('./shaders/*.glsl', { query: '?raw', import: 'default', eager: true }));
