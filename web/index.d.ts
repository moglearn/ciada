export interface Sound { ipa: string; start: number; end: number }
export interface Word {
  text: string;
  /** false when the word is in the text but was not spoken; its times are then null. Single words only with `check` */
  said: boolean;
  start: number | null;
  end: number | null;
  start_margin: number | null;
  end_margin: number | null;
  sounds: Sound[];
}
/** Speech that the text does not have. `before` counts the words of the text that come before it. */
export interface Extra { start: number; end: number; before: number; sounds: string[] }
export interface Alignment {
  words: Word[];
  /** Stretches of speech the text does not have. Such passages are always looked for */
  uncovered: [number, number][];
  duration: number;
  /** About 6 for clear speech and its own words, under 2.5 for nearly all other words */
  fit: number | null;
  /** Set when the text and the recording do not seem to belong together */
  warning: string | null;
  /** The same passages with what they sounded like and, with `check`, single words such as "um" or a word said twice */
  extra: Extra[];
}
export interface Samples { samples: Float32Array; rate: number }
export interface Aligned {
  result: Alignment;
  /** The same result as files, by ending: ".srt", ".vtt", ".textgrid", ".json", ".csv", ".txt" */
  files: Record<string, string>;
  seconds: number;
}
export interface Ciada {
  languages: string[];
  align(source: Blob | ArrayBuffer | string | URL | Samples, text: string, language: string, options?: { check?: boolean }): Promise<Aligned>;
  close(): void;
}
export function decode(source: Blob | ArrayBuffer | string | URL): Promise<Samples>;
export function load(options?: { wheel?: string; progress?: (part: number) => void }): Promise<Ciada>;
