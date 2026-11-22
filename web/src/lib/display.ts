/** Wording and colour for the things the pipeline produces.
 *
 * Everything factual comes from demo.json. This file only decides how it is
 * said and shown, so the copy can change without touching the data.
 */

type Tone = "hot" | "warn" | "go" | "accent" | "slate";

/** Colour carries the weight of an outcome, so it is the only thing an action
 *  gets here. The wording comes from the data. */
export const ACTION_TONE: Record<string, Tone> = {
  priority_escalation: "hot",
  flag_potential_incident: "hot",
  duplicate_detection: "slate",
  request_clarification: "warn",
  auto_resolve: "go",
  self_service_deflection: "go",
  sla_risk_flagging: "warn",
  route_with_context: "accent",
};

export const TONE_CLASS: Record<
  string,
  { text: string; bg: string; ring: string; dot: string }
> = {
  hot: {
    text: "text-hot-400",
    bg: "bg-hot-500/10",
    ring: "ring-hot-500/30",
    dot: "bg-hot-400",
  },
  warn: {
    text: "text-warn-400",
    bg: "bg-warn-400/10",
    ring: "ring-warn-400/30",
    dot: "bg-warn-400",
  },
  go: {
    text: "text-go-400",
    bg: "bg-go-500/10",
    ring: "ring-go-500/30",
    dot: "bg-go-400",
  },
  accent: {
    text: "text-accent-400",
    bg: "bg-accent-500/10",
    ring: "ring-accent-500/30",
    dot: "bg-accent-400",
  },
  slate: {
    text: "text-slate-400",
    bg: "bg-slate-400/10",
    ring: "ring-slate-400/30",
    dot: "bg-slate-400",
  },
};

export const URGENCY_STYLE: Record<string, { label: string; tone: string }> = {
  blocking: { label: "Cannot work", tone: "hot" },
  high: { label: "High", tone: "warn" },
  normal: { label: "Normal", tone: "accent" },
  low: { label: "Low", tone: "slate" },
};

export const CHANNEL_LABEL: Record<string, string> = {
  email: "Email",
  web_form: "Web form",
  chat_widget: "Chat",
};

export const LANGUAGE_LABEL: Record<string, { flag: string; name: string }> = {
  en: { flag: "🇬🇧", name: "English" },
  de: { flag: "🇩🇪", name: "German" },
};

/** The four stages, in the order the graph runs them. */
export const STAGES = [
  {
    key: "receive",
    title: "Receive",
    plain: "A request arrives, in any language.",
  },
  {
    key: "understand",
    title: "Understand",
    plain: "Read it into facts a computer can check.",
  },
  {
    key: "decide",
    title: "Decide",
    plain: "Check 8 fixed rules and pick one action.",
  },
  {
    key: "act",
    title: "Act",
    plain: "Carry it out, and record what happened.",
  },
] as const;

export function tone(action: string) {
  return TONE_CLASS[ACTION_TONE[action] ?? "accent"];
}
