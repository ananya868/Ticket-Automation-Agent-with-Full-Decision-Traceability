import { motion } from "motion/react";
import type { Metrics } from "../types";

const ease = [0.22, 1, 0.36, 1] as const;

export default function Hero({ metrics }: { metrics: Metrics }) {
  return (
    <section className="relative overflow-hidden">
      {/* Ground: a faint grid under three pale colour washes. Kept very light
          and heavily blurred so they tint the page without ever competing
          with the text sitting on top. */}
      <div className="pointer-events-none absolute inset-0 grid-faint opacity-70" />
      <div
        className="wash pointer-events-none absolute -left-40 -top-64 size-[680px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #e7e7ee, transparent)" }}
      />
      <div
        className="wash pointer-events-none absolute -right-48 -top-20 size-[620px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #f0e8e1, transparent)" }}
      />
      <div
        className="wash pointer-events-none absolute -bottom-40 left-1/3 size-[520px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #f4e9e9, transparent)" }}
      />
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-40 bg-gradient-to-b from-transparent to-page" />

      <div className="relative mx-auto w-full max-w-7xl px-5 pb-24 pt-28 sm:px-8 sm:pt-36">
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, ease }}
          className="inline-flex items-center gap-2 rounded-full edge glass px-3.5 py-1.5 text-xs font-medium text-mist-300"
        >
          <span className="relative flex size-1.5">
            <span className="absolute inline-flex size-full animate-ping rounded-full bg-go-400 opacity-70" />
            <span className="relative inline-flex size-1.5 rounded-full bg-go-400" />
          </span>
          Built for the EU AI Act transparency rules
        </motion.div>

        <motion.h1
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.75, delay: 0.06, ease }}
          className="mt-7 max-w-4xl text-[2.6rem] font-extrabold leading-[1.06] tracking-tight text-head sm:text-6xl"
        >
          An AI agent that sorts IT helpdesk tickets and records why.
        </motion.h1>

        <motion.p
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.16, ease }}
          className="mt-7 max-w-2xl text-lg leading-relaxed text-mist-400 sm:text-xl"
        >
          It reads a request in German or English, works out what is wrong, and
          decides what to do about it: fix it, send a help article, pass it to
          the right team, or escalate it.
          <span className="text-mist-200">
            {" "}
            The reason is written to a permanent record before anything
            happens, so any decision can be reconstructed months later.
          </span>
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.26, ease }}
          className="mt-10 flex flex-wrap items-center gap-3"
        >
          <a
            href="#flow"
            className="group inline-flex items-center gap-2 rounded-full bg-accent-500 px-6 py-3 text-sm font-semibold text-white transition hover:bg-accent-400 glow-accent"
          >
            Watch it decide
            <span className="transition-transform group-hover:translate-y-0.5">
              ↓
            </span>
          </a>
          <a
            href="#proof"
            className="inline-flex items-center gap-2 rounded-full edge glass px-6 py-3 text-sm font-semibold text-mist-200 transition hover:bg-fill/10"
          >
            See the numbers
          </a>
        </motion.div>

        <motion.dl
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.36, ease }}
          className="mt-16 grid max-w-3xl grid-cols-2 gap-px overflow-hidden rounded-2xl edge bg-fill/10 sm:grid-cols-4"
        >
          {[
            { v: metrics.accuracy, k: "right action" },
            { v: metrics.savingRouted, k: "cheaper to run" },
            { v: String(metrics.unloggedDecisions), k: "unexplained decisions" },
            { v: `${metrics.auditLookupMs} ms`, k: "to look one up" },
          ].map((s) => (
            <div key={s.k} className="bg-ink-950/80 px-5 py-5 backdrop-blur">
              <dt className="text-2xl font-bold tracking-tight text-head sm:text-3xl">
                {s.v}
              </dt>
              <dd className="mt-1 text-xs leading-snug text-mist-400">{s.k}</dd>
            </div>
          ))}
        </motion.dl>
      </div>
    </section>
  );
}
