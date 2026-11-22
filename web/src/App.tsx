import Hero from "./components/Hero";
import Flow from "./components/Flow";
import Proof from "./components/Proof";
import data from "./data/demo.json";
import type { DemoData } from "./types";

const demo = data as DemoData;

const STACK = [
  ["Pipeline", "LangGraph, Pydantic"],
  ["Models", "GPT-4o mini / 4o, Ollama"],
  ["Search", "Qdrant"],
  ["Cache", "Redis Stack"],
  ["Records", "PostgreSQL"],
  ["Service", "FastAPI"],
];

export default function App() {
  return (
    <div className="relative min-h-screen">
      <Nav />
      <main>
        <Hero metrics={demo.metrics} />
        <Flow tickets={demo.tickets} />
        <Proof metrics={demo.metrics} />
      </main>
      <Footer />
    </div>
  );
}

function Nav() {
  return (
    <header className="fixed inset-x-0 top-0 z-50">
      <div className="mx-auto flex w-full max-w-7xl items-center gap-4 px-5 py-4 sm:px-8">
        <a
          href="#top"
          className="flex items-center gap-2.5 rounded-full edge glass px-3.5 py-2"
        >
          <span className="grid size-5 place-items-center rounded-md bg-accent-500 text-[10px] font-black text-white">
            T
          </span>
          <span className="text-sm font-semibold tracking-tight text-head">
            Ticket Agent
          </span>
        </a>
        <nav className="ml-auto hidden items-center gap-1 rounded-full edge glass px-2 py-1.5 sm:flex">
          {[
            ["Watch it work", "#flow"],
            ["Why it is different", "#proof"],
          ].map(([label, href]) => (
            <a
              key={href}
              href={href}
              className="rounded-full px-3.5 py-1.5 text-sm text-mist-300 transition hover:bg-fill/[0.06] hover:text-head"
            >
              {label}
            </a>
          ))}
        </nav>
      </div>
    </header>
  );
}

function Footer() {
  return (
    <footer className="border-t border-fill/10">
      <div className="mx-auto w-full max-w-7xl px-5 py-14 sm:px-8">
        <div className="grid gap-10 sm:grid-cols-2">
          <div>
            <p className="text-lg font-semibold text-head">
              Ticket Automation Agent
            </p>
            <p className="mt-2 max-w-sm text-sm leading-relaxed text-mist-400">
              An IT helpdesk agent whose reasoning is recorded before it acts,
              so any decision can be reconstructed later.
            </p>
          </div>
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-widest text-mist-400">
              Built with
            </p>
            <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-2.5">
              {STACK.map(([k, v]) => (
                <div key={k}>
                  <dt className="text-[11px] text-mist-400/70">{k}</dt>
                  <dd className="text-sm text-mist-200">{v}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
        <p className="mt-12 text-xs text-mist-400/60">
          Replayed from the project's own decision engine over its committed
          test set.
        </p>
      </div>
    </footer>
  );
}
