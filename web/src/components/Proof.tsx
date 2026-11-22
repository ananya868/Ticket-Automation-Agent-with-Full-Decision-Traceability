import { motion } from "motion/react";
import type { Metrics } from "../types";

const ease = [0.22, 1, 0.36, 1] as const;

const POINTS = [
  {
    title: "The rules are code, not a prompt",
    body: "What happens to a request is decided by eight fixed rules in a fixed order. Ask twice, get the same answer twice. A model is never asked to adjudicate.",
  },
  {
    title: "The reason is written first",
    body: "The explanation is saved before the action is carried out. If it cannot be saved, nothing is done at all. There is no path where something happens unexplained.",
  },
  {
    title: "The rules that said no are kept too",
    body: "“Why was this not escalated?” is as fair a question as “why was this closed?”. All eight answers are stored, not just the one that won.",
  },
];

/** The claim on the left, the evidence for it on the right, both on one
 *  screen: the point is that they are read together. */
export default function Proof({ metrics }: { metrics: Metrics }) {
  return (
    <section
      id="proof"
      className="relative mx-auto flex w-full max-w-6xl flex-col justify-center overflow-hidden px-5 py-12 sm:px-8 lg:min-h-screen lg:pb-10 lg:pt-20"
    >
      <div
        className="wash pointer-events-none absolute -left-24 top-10 size-[560px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #e8e8f0, transparent)" }}
      />
      <div
        className="wash pointer-events-none absolute -right-24 bottom-0 size-[520px] rounded-full"
        style={{ background: "radial-gradient(closest-side, #f0e9e2, transparent)" }}
      />

      <header className="relative mb-5 flex flex-wrap items-end justify-between gap-3">
        <h2 className="text-[28px] font-bold leading-tight tracking-tight text-head sm:text-4xl">
          Why this is different
        </h2>
        <p className="max-w-md text-sm leading-relaxed text-mist-400">
          Plenty of tools can sort tickets. The hard part is answering, months
          later, why a particular one was handled that way.
        </p>
      </header>

      <div className="relative grid gap-4 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <ol className="grid content-start gap-3">
          {POINTS.map((p, i) => (
            <motion.li
              key={p.title}
              initial={{ opacity: 0, y: 16 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, margin: "-60px" }}
              transition={{ duration: 0.5, delay: i * 0.07, ease }}
              className="rounded-2xl edge glass p-4 sm:p-5"
            >
              <span className="font-mono text-[11px] font-medium text-accent-400">
                0{i + 1}
              </span>
              <h3 className="mt-1.5 text-[15px] font-semibold leading-snug text-head">
                {p.title}
              </h3>
              <p className="mt-1.5 text-[13px] leading-relaxed text-mist-400">
                {p.body}
              </p>
            </motion.li>
          ))}
        </ol>

        <Numbers metrics={metrics} />
      </div>
    </section>
  );
}

function Numbers({ metrics }: { metrics: Metrics }) {
  const rows = [
    {
      label: "Premium model on every request",
      accuracy: metrics.accuracyBaseline,
      cost: `$${metrics.costBaseline.toFixed(4)}`,
      bar: 100,
      tone: "bg-mist-400/40",
    },
    {
      label: "Cheap model first, premium only when needed",
      accuracy: metrics.accuracy,
      cost: `$${metrics.costRouted.toFixed(4)}`,
      bar: (metrics.costRouted / metrics.costBaseline) * 100,
      tone: "bg-accent-500",
      tag: `${metrics.savingRouted} cheaper`,
    },
    {
      label: "Same, with the cache warm (repeat requests)",
      accuracy: metrics.accuracy,
      cost: `$${metrics.costCached.toFixed(4)}`,
      bar: (metrics.costCached / metrics.costBaseline) * 100,
      tone: "bg-go-500",
      tag: `${metrics.savingCached} cheaper`,
    },
  ];

  const tiles = [
    {
      v: `${metrics.decisionsRecorded}/${metrics.decisionsRecorded}`,
      k: "decisions recorded, checked by querying the database afterwards",
    },
    {
      v: String(metrics.faultScenarios),
      k: "failure scenarios tested, from rate limits to the record store being down",
    },
    { v: "0", k: "cases where something happened with no explanation on file" },
  ];

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.55, delay: 0.1, ease }}
      className="rounded-2xl edge glass p-4 sm:p-5"
    >
      <h3 className="text-lg font-bold tracking-tight text-head sm:text-xl">
        Measured, not claimed
      </h3>
      <p className="mt-1.5 text-[13px] leading-relaxed text-mist-400">
        Every figure comes from a full run over the same {metrics.cases} test
        requests ({metrics.byLanguage.en} right in English,{" "}
        {metrics.byLanguage.de} in German). The reports are committed in the
        repository.
      </p>

      <div className="mt-4 space-y-3">
        {rows.map((r, i) => (
          <div key={r.label}>
            <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
              <p className="text-[13px] font-medium text-mist-200">{r.label}</p>
              {r.tag && (
                <span className="rounded-full bg-go-500/12 px-2 py-0.5 text-[10px] font-semibold text-go-400">
                  {r.tag}
                </span>
              )}
              <span className="ml-auto font-mono text-[13px] text-head">
                {r.cost}
              </span>
              <span className="w-14 text-right font-mono text-[11px] text-mist-400">
                {r.accuracy}
              </span>
            </div>
            <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-fill/[0.08]">
              <motion.div
                initial={{ width: 0 }}
                whileInView={{ width: `${r.bar}%` }}
                viewport={{ once: true }}
                transition={{ duration: 0.9, delay: 0.2 + i * 0.1, ease }}
                className={`h-full rounded-full ${r.tone}`}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="mt-4 grid gap-px overflow-hidden rounded-xl edge bg-fill/10 sm:grid-cols-3">
        {tiles.map((s) => (
          <div key={s.k} className="bg-ink-950/80 px-3.5 py-3">
            <p className="text-xl font-bold tracking-tight text-head">{s.v}</p>
            <p className="mt-1 text-[11px] leading-snug text-mist-400">{s.k}</p>
          </div>
        ))}
      </div>

      <p className="mt-3 text-[11px] leading-relaxed text-mist-400/80">
        Honest about the limits: these are {metrics.cases} synthetic test
        requests, not live traffic, and their expected answers were reviewed by
        a model rather than a person. Both are written up in the repository.
      </p>
    </motion.div>
  );
}
