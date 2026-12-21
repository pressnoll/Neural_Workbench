export function mountScanner(
  canvas: HTMLCanvasElement,
  dark: boolean,
): { dispose(): void; setDark(value: boolean): void };
