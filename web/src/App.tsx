import { useEffect, useState } from "react";
import Flow from "./components/Flow";
import Proof from "./components/Proof";
import data from "./data/demo.json";
import type { DemoData } from "./types";
import {
  ZOOM_MS,
  director,
  registerDemoApi,
  videoMode,
  type Frame,
} from "./video/director";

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
  const recording = videoMode();
  const [frame, setFrame] = useState<Frame | null>(null);

  useEffect(() => {
    if (!recording) return;
    registerDemoApi();
    return director.subscribe(setFrame);
  }, [recording]);

  return (
    <div
      className="relative min-h-screen"
      /* The camera is a transform on the page itself, so the browser keeps
         re-rendering text at full resolution instead of us enlarging pixels
         after the fact. */
      style={
        recording
          ? {
              transformOrigin: "0 0",
              transform: frame?.transform ?? "none",
              transition: `transform ${ZOOM_MS}ms cubic-bezier(0.4, 0, 0.2, 1)`,
            }
          : undefined
      }
    >
      <Nav />
      <main>
        {/* The run is the landing page: someone arriving sees the thing
            working, not a pitch about it. */}
        <Flow
          tickets={demo.tickets}
          drive={
            recording && frame
              ? { ticket: frame.ticket, beat: frame.beat }
              : null
          }
        />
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
        {/* The run is already on screen, so the only place worth linking to
            is the evidence behind it. */}
        <nav className="ml-auto hidden rounded-full edge glass px-2 py-1.5 sm:flex">
          <a
            href="#proof"
            className="rounded-full px-3.5 py-1.5 text-sm text-mist-300 transition hover:bg-fill/[0.06] hover:text-head"
          >
            Why it is different
          </a>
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
