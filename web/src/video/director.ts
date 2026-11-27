/** Video mode: plays the demo on a schedule the recorder controls.
 *
 * Normal mode never imports anything that runs here, and the page behaves
 * exactly as before unless `?video` is in the URL.
 *
 * Timing is read from Date.now() on every animation frame rather than
 * chained timeouts, so a slow frame cannot push the picture out of step with
 * the voice track. The recorder owns the timeline, because it is the side
 * that measured the audio.
 */

export type Scene = {
  /** Index into the ticket list the page was given. */
  ticket: number;
  /** Beat at the start of the scene. */
  from: number;
  /** Beat reached at `reveal` through the scene, then held. */
  to: number;
  /** Milliseconds this scene is on screen. */
  dur: number;
  /** CSS selector to zoom toward while this scene plays. */
  focus?: string;
  /** Requested magnification; clamped to what keeps the target on screen. */
  scale?: number;
  /** Selector to scroll into view instead of showing the stage. */
  scrollTo?: string;
};

export type Timeline = {
  scenes: Scene[];
  /** Fraction of a scene spent revealing before it holds. */
  reveal?: number;
};

export type Frame = {
  ticket: number;
  beat: number;
  transform: string;
};

const ZOOM_MS = 620;
const ZOOM_MARGIN = 56;
const MAX_SCALE = 1.8;
const MIN_SCALE = 1.3;

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));

/** Where the camera should sit for a target element, at identity transform. */
function transformFor(selector: string, wanted: number): string {
  const el = document.querySelector(selector);
  if (!el) return "none";

  const r = el.getBoundingClientRect();
  if (r.width === 0 || r.height === 0) return "none";

  const vw = window.innerWidth;
  const vh = window.innerHeight;

  // Never magnify past the point where the target stops fitting in frame.
  const fits = Math.min(
    (vw - ZOOM_MARGIN * 2) / r.width,
    (vh - ZOOM_MARGIN * 2) / r.height,
  );
  const s = clamp(Math.min(wanted, fits), MIN_SCALE, MAX_SCALE);
  if (s <= 1.001) return "none";

  const cx = r.left + r.width / 2;
  const cy = r.top + r.height / 2;

  // transform-origin is 0 0, so a point p lands at p * s + t.
  let tx = vw / 2 - cx * s;
  let ty = vh / 2 - cy * s;

  // Do not pan past the edges of the page, or the frame shows blank space.
  tx = clamp(tx, vw - vw * s, 0);
  ty = clamp(ty, vh - vh * s, 0);

  return `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${s.toFixed(4)})`;
}

type Listener = (f: Frame) => void;

class Director {
  ready = false;
  error: string | null = null;
  private listener: Listener | null = null;
  private timeline: Timeline | null = null;
  private t0 = 0;
  private raf = 0;
  /** Cached per scene so the camera is computed once, at identity. */
  private camera = new Map<number, string>();

  subscribe(fn: Listener) {
    this.listener = fn;
    return () => {
      if (this.listener === fn) this.listener = null;
    };
  }

  start(timeline: Timeline): number {
    this.timeline = timeline;
    this.t0 = Date.now();
    this.camera.clear();
    cancelAnimationFrame(this.raf);
    this.tick();
    return this.t0;
  }

  get durationMs(): number {
    return (this.timeline?.scenes ?? []).reduce((a, s) => a + s.dur, 0);
  }

  private tick = () => {
    const tl = this.timeline;
    if (!tl || !this.listener) return;

    const reveal = tl.reveal ?? 0.7;
    const elapsed = Date.now() - this.t0;

    let acc = 0;
    let index = tl.scenes.length - 1;
    let within = 0;
    for (let i = 0; i < tl.scenes.length; i += 1) {
      const s = tl.scenes[i];
      if (elapsed < acc + s.dur || i === tl.scenes.length - 1) {
        index = i;
        within = elapsed - acc;
        break;
      }
      acc += s.dur;
    }

    const scene = tl.scenes[index];
    const progress = clamp(within / Math.max(1, scene.dur * reveal), 0, 1);
    const beat = Math.round(scene.from + (scene.to - scene.from) * progress);

    // Measure the target once, before any transform is applied, then reuse it.
    // A scene often starts while the previous screen is still leaving, so the
    // target may not be mounted on the first frame. Only a successful
    // measurement is cached; a miss is retried, otherwise the shot would stay
    // wide for its whole scene.
    let transform = "none";
    if (scene.focus) {
      if (!this.camera.has(index)) {
        const measured = transformFor(scene.focus, scene.scale ?? 1.5);
        if (measured !== "none") this.camera.set(index, measured);
      }
      transform = this.camera.get(index) ?? "none";
      // Pull back before the cut so the next scene starts from the wide shot.
      if (within > scene.dur - ZOOM_MS) transform = "none";
    }

    this.listener({ ticket: scene.ticket, beat, transform });

    if (elapsed < this.durationMs) {
      this.raf = requestAnimationFrame(this.tick);
    }
  };
}

export const director = new Director();

export const videoMode = (): boolean =>
  typeof window !== "undefined" &&
  new URLSearchParams(window.location.search).has("video");

/** Registered once per page load: React runs effects twice in development. */
let registered = false;

export function registerDemoApi() {
  if (registered) return;
  registered = true;
  // The data this page replays is generated ahead of time from the real
  // decision engine, so there is nothing to wait on once the bundle is up.
  director.ready = true;
  (window as unknown as { __demo: unknown }).__demo = {
    get ready() {
      return director.ready;
    },
    get error() {
      return director.error;
    },
    start: (timeline: Timeline) => director.start(timeline),
    duration: () => director.durationMs,
  };
}

export { ZOOM_MS };
