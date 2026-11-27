import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import type { Ticket } from "../types";
import {
  CHANNEL_LABEL,
  LANGUAGE_LABEL,
  STAGES,
  TONE_CLASS,
  URGENCY_STYLE,
  tone,
} from "../lib/display";

/* The run is a list of beats, and everything visible is derived from the beat
   index. Pausing, stepping and scrubbing therefore need no extra state, and
   the picture can never disagree with itself.

   The panel is a fixed height and shows one screen at a time. Nothing is
   stacked and nothing is scrolled: the whole process plays inside one frame,
   because it is a process, not a page. */
const FIELD_BEATS = 4;
const RULE_BEATS = 8;
const B_FIELDS = 1;
const B_RULES = B_FIELDS + FIELD_BEATS; // 5
const B_LOCK = B_RULES + RULE_BEATS; // 13
const B_SEAL = B_LOCK + 1; // 14
const B_ACT = B_SEAL + 1; // 15
const B_DONE = B_ACT + 1; // 16
const TOTAL = B_DONE + 1;

/** Long enough to read, short enough to keep watching. */
function beatMs(beat: number): number {
  if (beat === 0) return 2300;
  if (beat < B_RULES) return 480;
  if (beat === B_RULES) return 620;
  if (beat < B_LOCK) return 340;
  if (beat === B_LOCK) return 1300;
  if (beat === B_SEAL) return 3000;
  if (beat === B_ACT) return 3400;
  return 2000;
}

const clamp = (n: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, n));

/** Five screens; the middle three all belong to stage 3, Decide. */
type Screen = "receive" | "understand" | "rules" | "verdict" | "act";

function screenOf(beat: number): Screen {
  if (beat < B_FIELDS) return "receive";
  if (beat < B_RULES) return "understand";
  if (beat <= B_LOCK) return "rules";
  if (beat < B_ACT) return "verdict";
  return "act";
}

const SCREEN_STAGE: Record<Screen, number> = {
  receive: 0,
  understand: 1,
  rules: 2,
  verdict: 2,
  act: 3,
};

const ease = [0.22, 1, 0.36, 1] as const;

export default function Flow({
  tickets,
  drive,
}: {
  tickets: Ticket[];
  /** Set only while recording: the frame to render, chosen by the director. */
  drive?: { ticket: number; beat: number } | null;
}) {
  const [ownIndex, setIndex] = useState(0);
  const [ownBeat, setBeat] = useState(0);
  const [ownStarted, setStarted] = useState(false);
  const [playing, setPlaying] = useState(false);

  /* In video mode the recorder owns the clock, so the component renders the
     frame it is handed and runs no timer of its own. */
  const index = drive ? drive.ticket : ownIndex;
  const beat = drive ? drive.beat : ownBeat;
  const started = drive ? true : ownStarted;

  const ticket = tickets[index];
  const screen = screenOf(beat);
  const stage = SCREEN_STAGE[screen];
  const done = beat >= B_DONE;

  useEffect(() => {
    if (drive || !playing || beat >= B_DONE) return;
    const id = window.setTimeout(() => setBeat((b) => b + 1), beatMs(beat));
    return () => window.clearTimeout(id);
  }, [drive, playing, beat]);

  useEffect(() => {
    if (done) setPlaying(false);
  }, [done]);

  const stageRef = useRef<HTMLElement>(null);

  /* The stage is exactly one screen tall. Re-framing it on every start means
     the run is always watched whole, never half out of view because a chip
     at the bottom of the section took focus. */
  const frame = useCallback(() => {
    stageRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  const run = useCallback(() => {
    setBeat(0);
    setStarted(true);
    setPlaying(true);
    frame();
  }, [frame]);

  const pick = useCallback(
    (i: number) => {
      setIndex(i);
      setBeat(0);
      setStarted(true);
      setPlaying(true);
      frame();
    },
    [frame],
  );

  const firedCount = useMemo(
    () => ticket.factors.filter((f) => f.triggered).length,
    [ticket],
  );

  return (
    <section
      id="flow"
      ref={stageRef}
      className="relative mx-auto flex w-full max-w-6xl flex-col justify-center overflow-hidden px-5 py-12 sm:px-8 lg:min-h-screen lg:pb-8 lg:pt-20"
    >
      <div
        className="wash pointer-events-none absolute -right-32 top-1/4 -z-10 size-[560px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #e9e9f1, transparent)" }}
      />
      <div
        className="wash pointer-events-none absolute -left-32 bottom-1/4 -z-10 size-[480px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #f1eae3, transparent)" }}
      />

      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          <Eyebrow>Built for the EU AI Act transparency rules</Eyebrow>
          <h1 className="mt-2.5 max-w-2xl text-[24px] font-bold leading-tight tracking-tight text-head sm:text-[30px]">
            An AI agent that sorts IT helpdesk tickets and records why.
          </h1>
        </div>
        <p className="max-w-xs text-sm leading-relaxed text-mist-400">
          Press play and watch one real request go through, rule by rule.
          Replayed from the actual decision engine.
        </p>
      </div>

      <Pipeline stage={stage} beat={beat} started={started} />

      {/* Fixed height: screens replace one another inside it, so the page
          never grows and nothing moves out from under the viewer. */}
      {/* Tall enough on a phone that all eight rules are visible at once,
          and fluid on a laptop so the whole run still fits one screen. */}
      <div className="relative mt-3 h-[600px] overflow-hidden rounded-3xl edge glass shadow-lift sm:h-[500px] lg:h-[clamp(395px,44vh,460px)]">
        <AnimatePresence mode="wait">
          {!started ? (
            <Screenly key="idle">
              <Idle ticket={ticket} onRun={run} />
            </Screenly>
          ) : screen === "receive" ? (
            <Screenly key="receive">
              <Receive ticket={ticket} />
            </Screenly>
          ) : screen === "understand" ? (
            <Screenly key="understand">
              <Understand ticket={ticket} shown={clamp(beat, 0, FIELD_BEATS)} />
            </Screenly>
          ) : screen === "rules" ? (
            <Screenly key="rules">
              <Rules
                ticket={ticket}
                checked={clamp(beat - B_RULES + 1, 0, RULE_BEATS)}
                locked={beat >= B_LOCK}
              />
            </Screenly>
          ) : screen === "verdict" ? (
            <Screenly key="verdict">
              <Verdict ticket={ticket} firedCount={firedCount} />
            </Screenly>
          ) : (
            <Screenly key="act">
              <Act ticket={ticket} />
            </Screenly>
          )}
        </AnimatePresence>
      </div>

      {/* Nothing to drive in a recording, and a cursor-less play button on
          screen only reads as something the viewer failed to click. */}
      {!drive && (
        <>
          <Controls
            beat={beat}
            started={started}
            playing={playing}
            done={done}
            onPlay={() => (started ? setPlaying((p) => !p) : run())}
            onReplay={run}
            onScrub={(b) => {
              setStarted(true);
              setBeat(b);
              setPlaying(false);
            }}
          />
          <Picker tickets={tickets} active={index} onPick={pick} />
        </>
      )}
    </section>
  );
}

/** Every screen enters and leaves the same way, so the panel reads as one
 *  surface showing successive moments rather than separate components. */
function Screenly({ children }: { children: React.ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -10 }}
      transition={{ duration: 0.28, ease }}
      className="absolute inset-0 flex flex-col p-5 sm:p-6"
    >
      {children}
    </motion.div>
  );
}

function Eyebrow({ children }: { children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-2 rounded-full edge bg-fill/[0.04] px-3 py-1 text-[11px] font-semibold uppercase tracking-widest text-accent-400">
      <span className="size-1.5 rounded-full bg-accent-400" />
      {children}
    </span>
  );
}

function Pipeline({
  stage,
  beat,
  started,
}: {
  stage: number;
  beat: number;
  started: boolean;
}) {
  const progress = started ? clamp(beat / (TOTAL - 1), 0, 1) : 0;
  return (
    <div className="rounded-3xl edge glass px-6 py-5">
      <div className="relative">
        <div className="absolute left-[12.5%] right-[12.5%] top-6 hidden h-px bg-fill/10 sm:block" />
        <motion.div
          className="absolute left-[12.5%] top-6 hidden h-px bg-gradient-to-r from-accent-600 to-accent-400 sm:block"
          animate={{ width: `${progress * 75}%` }}
          transition={{ type: "spring", stiffness: 55, damping: 18 }}
        />
        {started && (
          <motion.div
            className="absolute top-6 hidden size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-accent-400 shadow-[0_0_12px_3px_rgba(12,14,20,0.30)] sm:block"
            animate={{ left: `${12.5 + progress * 75}%` }}
            transition={{ type: "spring", stiffness: 55, damping: 18 }}
          />
        )}

        <ol className="relative grid grid-cols-4 gap-2">
          {STAGES.map((s, i) => {
            const passed = started && i < stage;
            const on = started && i === stage;
            return (
              <li key={s.key} className="flex flex-col items-center text-center">
                <motion.span
                  animate={on ? { scale: [1, 1.09, 1] } : { scale: 1 }}
                  transition={{ duration: 1.8, repeat: on ? Infinity : 0 }}
                  className={[
                    "relative z-10 grid size-12 place-items-center rounded-2xl text-sm font-bold transition-colors",
                    on
                      ? "bg-accent-500 text-white glow-accent"
                      : passed
                        ? "bg-accent-500/20 text-accent-400 edge-strong"
                        : "bg-ink-800 text-mist-400/70 edge",
                  ].join(" ")}
                >
                  {passed ? "✓" : i + 1}
                </motion.span>
                <p
                  className={[
                    "mt-2.5 text-[13px] font-semibold transition-colors",
                    on || passed ? "text-head" : "text-mist-400/70",
                  ].join(" ")}
                >
                  {s.title}
                </p>
                <p className="mt-0.5 hidden max-w-[180px] text-[11px] leading-snug text-mist-400/70 sm:block">
                  {s.plain}
                </p>
              </li>
            );
          })}
        </ol>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------- screens */

function ScreenTitle({ kicker, title }: { kicker: string; title: string }) {
  return (
    <div className="mb-4 flex items-baseline gap-2.5">
      <span className="font-mono text-[11px] font-medium text-accent-400">
        {kicker}
      </span>
      <span className="text-[11px] font-semibold uppercase tracking-widest text-mist-400">
        {title}
      </span>
      <span className="h-px flex-1 bg-fill/[0.06]" />
    </div>
  );
}

function RequestBubble({ ticket, big }: { ticket: Ticket; big?: boolean }) {
  const lang = LANGUAGE_LABEL[ticket.extracted.language];
  return (
    <div data-v="request" className="rounded-2xl edge bg-ink-800/70 p-4">
      <div className="flex flex-wrap items-center gap-2 text-[11px] text-mist-400">
        <span className="grid size-6 place-items-center rounded-full bg-accent-500/20 text-[10px] font-bold text-accent-400">
          {ticket.requester.slice(0, 2).toUpperCase()}
        </span>
        <span className="font-medium text-mist-300">{ticket.requester}</span>
        <span className="text-mist-400/50">·</span>
        <span>{CHANNEL_LABEL[ticket.channel] ?? ticket.channel}</span>
        <span className="text-mist-400/50">·</span>
        <span>{ticket.ageMinutes} min ago</span>
        <span className="ml-auto inline-flex items-center gap-1.5 rounded-full edge bg-fill/[0.04] px-2 py-0.5">
          {lang?.flag} {lang?.name}
        </span>
      </div>
      <p
        className={[
          "mt-3 leading-relaxed text-head",
          big ? "text-lg sm:text-xl" : "text-sm",
        ].join(" ")}
      >
        {ticket.body}
      </p>
    </div>
  );
}

function Idle({ ticket, onRun }: { ticket: Ticket; onRun: () => void }) {
  return (
    <div className="flex h-full flex-col">
      <ScreenTitle kicker="00" title="Ready" />
      <div className="flex flex-1 flex-col justify-center gap-6">
        <RequestBubble ticket={ticket} big />
        <div className="flex flex-wrap items-center gap-4">
          <button
            onClick={onRun}
            className="group inline-flex items-center gap-2.5 rounded-full bg-accent-500 px-7 py-3.5 text-sm font-semibold text-white transition hover:bg-accent-400 glow-accent"
          >
            <span className="text-base">▶</span>
            Run it
          </button>
          <p className="text-sm text-mist-400">
            Takes about 15 seconds. Nothing to scroll.
          </p>
        </div>
      </div>
    </div>
  );
}

function Receive({ ticket }: { ticket: Ticket }) {
  return (
    <div className="flex h-full flex-col">
      <ScreenTitle kicker="01" title="Receive" />
      <div className="flex flex-1 flex-col justify-center gap-4">
        <RequestBubble ticket={ticket} big />
        <p className="text-sm text-mist-400">
          A request arrives. Nothing has been decided, and nobody has read it
          yet.
        </p>
      </div>
    </div>
  );
}

function Understand({ ticket, shown }: { ticket: Ticket; shown: number }) {
  const e = ticket.extracted;
  const u = URGENCY_STYLE[e.urgency] ?? URGENCY_STYLE.normal;
  const ut = TONE_CLASS[u.tone];
  const items = [
    { k: "What kind of problem", v: e.categoryLabel, hot: false },
    { k: "What is affected", v: e.affectedSystem ?? "Not named", hot: false },
    { k: "How urgent", v: u.label, hot: true },
    { k: "Language", v: LANGUAGE_LABEL[e.language]?.name ?? e.language, hot: false },
  ];
  return (
    <div className="flex h-full flex-col">
      <ScreenTitle kicker="02" title="Understand" />
      <p className="text-sm text-mist-400">
        The model reads the message once and fills in the facts.{" "}
        <span className="text-mist-200">Nothing is decided here.</span>
      </p>
      <div className="flex flex-1 items-center">
        <div data-v="facts" className="grid w-full grid-cols-2 gap-3 sm:grid-cols-4">
          {items.map((it, i) => (
            <motion.div
              key={it.k}
              initial={{ opacity: 0, y: 16, scale: 0.95 }}
              animate={
                i < shown
                  ? { opacity: 1, y: 0, scale: 1 }
                  : { opacity: 0, y: 16, scale: 0.95 }
              }
              transition={{ duration: 0.4, ease }}
              className="rounded-2xl edge bg-ink-800/70 p-4"
            >
              <p className="text-[10px] font-medium uppercase tracking-wider text-mist-400/70">
                {it.k}
              </p>
              <p
                className={[
                  "mt-2 text-base font-semibold leading-snug",
                  it.hot ? ut.text : "text-head",
                ].join(" ")}
              >
                {it.v}
              </p>
            </motion.div>
          ))}
        </div>
      </div>
      <p className="text-xs text-mist-400/70">
        {e.errorCode
          ? `An error code was found in the text: ${e.errorCode}`
          : "Checked against a fixed schema, so an invented field is rejected here."}
      </p>
    </div>
  );
}

function Rules({
  ticket,
  checked,
  locked,
}: {
  ticket: Ticket;
  checked: number;
  locked: boolean;
}) {
  return (
    <div className="flex h-full flex-col">
      <ScreenTitle kicker="03" title="Decide" />
      <p className="mb-2 text-[13px] text-mist-400">
        Eight questions, always in the same order. The first{" "}
        <span className="text-mist-200">yes</span> decides.
      </p>
      <div data-v="rules" className="flex flex-1 flex-col justify-center gap-1">
        {ticket.factors.map((f, i) => {
          const asked = i < checked;
          const win = locked && f.deciding;
          const outranked = locked && f.triggered && !f.deciding;
          return (
            <motion.div
              key={f.id}
              data-v={`rule-${f.rank}`}
              animate={{
                opacity: asked ? 1 : 0.28,
                backgroundColor: win
                  ? "rgba(12,14,20,0.055)"
                  : "rgba(12,14,20,0.022)",
              }}
              transition={{ duration: 0.3 }}
              className={[
                "flex items-center gap-3 rounded-xl px-3.5 py-1",
                win ? "edge-strong glow-accent" : "edge",
              ].join(" ")}
            >
              <span className="w-3.5 shrink-0 font-mono text-[11px] text-mist-400/60">
                {f.rank}
              </span>
              <span
                className={[
                  "flex-1 text-[13px] leading-snug",
                  win ? "font-semibold text-head" : "text-mist-300",
                ].join(" ")}
              >
                {f.question}
              </span>
              <AnimatePresence mode="wait">
                {asked && (
                  <motion.span
                    key={f.triggered ? "y" : "n"}
                    initial={{ scale: 0.5, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    transition={{ type: "spring", stiffness: 420, damping: 22 }}
                    className={[
                      "shrink-0 rounded-md px-2 py-0.5 text-[11px] font-bold",
                      f.triggered
                        ? "bg-go-500/15 text-go-400"
                        : "bg-fill/[0.04] text-mist-400/70",
                    ].join(" ")}
                  >
                    {f.triggered ? "YES" : "no"}
                  </motion.span>
                )}
              </AnimatePresence>
              <span className="shrink-0 text-right sm:w-[86px]">
                {win && (
                  <motion.span
                    initial={{ opacity: 0, x: -6 }}
                    animate={{ opacity: 1, x: 0 }}
                    className="text-[10px] font-bold uppercase tracking-wider text-accent-400"
                  >
                    decided it
                  </motion.span>
                )}
                {outranked && (
                  <motion.span
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    className="text-[10px] font-medium text-warn-400/80"
                  >
                    outranked
                  </motion.span>
                )}
              </span>
            </motion.div>
          );
        })}
      </div>

      <Evidence ticket={ticket} checked={checked} locked={locked} />
    </div>
  );
}

/** Why the rule just answered the way it did, in the engine's own words.
 *
 *  One line at a time rather than a line under all eight: the evidence is the
 *  interesting part, but eight of them at once does not fit the frame and
 *  nobody reads them in parallel anyway. The height is fixed so the list
 *  above never shifts as the text changes.
 */
function Evidence({
  ticket,
  checked,
  locked,
}: {
  ticket: Ticket;
  checked: number;
  locked: boolean;
}) {
  const current = locked
    ? ticket.factors.find((f) => f.deciding)
    : ticket.factors[checked - 1];

  return (
    <div className="mt-2 flex h-9 items-center gap-2.5 rounded-lg bg-fill/[0.03] px-3">
      <AnimatePresence mode="wait">
        {current && (
          <motion.p
            key={current.id}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.2 }}
            className="truncate text-[11px] leading-snug text-mist-400"
          >
            <span className="font-mono text-mist-400/70">{current.rank} ·</span>{" "}
            {current.evidence}
          </motion.p>
        )}
      </AnimatePresence>
    </div>
  );
}

function Verdict({ ticket, firedCount }: { ticket: Ticket; firedCount: number }) {
  const d = ticket.decision;
  const t = tone(d.action);
  return (
    <div className="flex h-full flex-col">
      <ScreenTitle kicker="03" title="Decided, and written down" />
      <div className="flex flex-1 flex-col justify-center gap-3">
        <motion.div
          initial={{ opacity: 0, scale: 0.97 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ duration: 0.4, ease }}
          data-v="verdict"
          className={["rounded-2xl p-5 ring-1", t.bg, t.ring].join(" ")}
        >
          <div className="flex items-center gap-3.5">
            <span className={["h-11 w-1 rounded-full", t.dot].join(" ")} />
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-widest text-mist-400">
                Decision
              </p>
              <p className={["text-2xl font-bold", t.text].join(" ")}>
                {d.actionName}
              </p>
            </div>
            <span className="ml-auto text-right">
              <span className="block text-[11px] text-mist-400">confidence</span>
              <span className="font-mono text-base text-head">
                {(d.confidence * 100).toFixed(0)}%
              </span>
            </span>
          </div>
          <p className="mt-3 text-sm leading-relaxed text-mist-200">
            {d.actionMeaning}
          </p>
          <p className="mt-2 text-xs text-mist-400">
            {firedCount > 1
              ? `${firedCount} of the 8 rules said yes. The higher one wins, every time.`
              : "1 of the 8 rules said yes. The other 7 are kept on record too."}
          </p>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5, type: "spring", stiffness: 220, damping: 22 }}
          className="rounded-2xl border border-dashed border-accent-500/35 bg-accent-500/[0.06] p-4"
        >
          <div className="flex items-center gap-2.5">
            <motion.span
              initial={{ scaleX: 0, opacity: 0 }}
              animate={{ scaleX: 1, opacity: 1 }}
              transition={{ delay: 0.55, duration: 0.4, ease }}
              className="h-4 w-1 origin-left rounded-full bg-accent-500"
            />
            <p className="text-sm font-semibold text-head">
              The reason is on record, and nothing has happened yet
            </p>
          </div>

          {/* Verbatim, not a paraphrase. This is the string the audit table
              stores, so what the page shows is what an auditor would read. */}
          <p
            data-v="record"
            className="mt-2 rounded-lg bg-ink-950/70 p-2.5 font-mono text-[11px] leading-relaxed text-mist-300"
          >
            {d.rationale}
          </p>

          <p className="mt-1.5 text-[11px] leading-relaxed text-mist-400">
            Saved with all eight answers, the evidence behind each, and what
            was retrieved. If it cannot be saved, the agent does not act.
          </p>
        </motion.div>
      </div>
    </div>
  );
}

function Act({ ticket }: { ticket: Ticket }) {
  const x = ticket.executed;
  const t = tone(ticket.decision.action);
  return (
    <div className="flex h-full flex-col">
      <ScreenTitle kicker="04" title="Act" />
      <div className="flex flex-1 flex-col justify-center gap-3">
        <div className="flex flex-wrap items-center gap-2.5 rounded-2xl edge bg-ink-800/70 p-4">
          <span className={["size-2 rounded-full", t.dot].join(" ")} />
          <p className="text-sm text-mist-200">{x.detail}</p>
          {x.target && (
            <span className="ml-auto rounded-full edge bg-fill/[0.04] px-2.5 py-1 font-mono text-[11px] text-mist-300">
              → {x.target}
            </span>
          )}
        </div>

        {x.replyText ? (
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.25, ease }}
            className="rounded-2xl rounded-tl-sm edge bg-accent-500/[0.07] p-4"
          >
            <p className="mb-2 text-[10px] font-semibold uppercase tracking-widest text-accent-400">
              Reply sent in {LANGUAGE_LABEL[x.replyLanguage ?? "en"]?.name}
            </p>
            <p className="whitespace-pre-line text-sm leading-relaxed text-mist-200">
              {x.replyText.trim()}
            </p>
          </motion.div>
        ) : (
          <motion.div
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.25, ease }}
            className="rounded-2xl edge bg-fill/[0.03] p-4"
          >
            <p className="text-sm leading-relaxed text-mist-400">
              No reply goes to the requester for this one. The work moves to the
              team named above, with everything the agent read already attached.
            </p>
          </motion.div>
        )}

        <p className="text-xs text-mist-400">
          {x.requiresHuman
            ? "A person takes it from here. What was decided and what was done are stored separately, so a failure now cannot quietly rewrite the reason."
            : "Closed without a person needing to touch it."}
        </p>
      </div>
    </div>
  );
}

function Controls({
  beat,
  started,
  playing,
  done,
  onPlay,
  onReplay,
  onScrub,
}: {
  beat: number;
  started: boolean;
  playing: boolean;
  done: boolean;
  onPlay: () => void;
  onReplay: () => void;
  onScrub: (b: number) => void;
}) {
  return (
    <div className="mt-4 flex flex-wrap items-center gap-4 rounded-2xl edge glass px-5 py-3">
      <button
        onClick={done ? onReplay : onPlay}
        className="grid size-10 shrink-0 place-items-center rounded-full bg-accent-500 text-white transition hover:bg-accent-400 glow-accent"
        aria-label={done ? "Play again" : playing ? "Pause" : "Play"}
      >
        {done ? "↻" : playing ? "❚❚" : "▶"}
      </button>
      <div className="flex min-w-[160px] flex-1 items-center gap-3">
        <input
          type="range"
          min={0}
          max={TOTAL - 1}
          value={started ? beat : 0}
          onChange={(e) => onScrub(Number(e.target.value))}
          className="h-1 w-full cursor-pointer appearance-none rounded-full bg-fill/10 accent-accent-500"
          aria-label="Step through the run"
        />
      </div>
      <span className="shrink-0 text-xs text-mist-400">
        {done ? "Finished" : started ? "Running" : "Press play"}
      </span>
    </div>
  );
}

function Picker({
  tickets,
  active,
  onPick,
}: {
  tickets: Ticket[];
  active: number;
  onPick: (i: number) => void;
}) {
  return (
    <div className="mt-3 flex items-center gap-3">
      <p className="shrink-0 text-[11px] font-medium uppercase tracking-widest text-mist-400/70">
        Try another
      </p>
      <div className="scroll-quiet flex gap-2 overflow-x-auto pb-1">
        {tickets.map((t, i) => {
          const on = i === active;
          return (
            <button
              key={t.id}
              onClick={() => onPick(i)}
              title={t.body}
              className={[
                "inline-flex max-w-[220px] shrink-0 items-center gap-2 rounded-full px-3 py-1.5 text-xs transition",
                on
                  ? "edge-strong bg-accent-500/14 text-head"
                  : "edge bg-fill/[0.03] text-mist-300 hover:bg-fill/[0.06]",
              ].join(" ")}
            >
              <span>{LANGUAGE_LABEL[t.extracted.language]?.flag}</span>
              <span className="truncate">{t.body}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
