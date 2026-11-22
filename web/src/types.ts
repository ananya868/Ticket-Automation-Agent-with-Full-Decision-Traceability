/** Shapes of web/src/data/demo.json, written by scripts/build_demo_data.py. */

export type Factor = {
  rank: number;
  id: string;
  question: string;
  triggered: boolean;
  evidence: string;
  confidence: number | null;
  leadsTo: string;
  deciding: boolean;
};

export type Extracted = {
  category: string;
  categoryLabel: string;
  affectedSystem: string | null;
  urgency: string;
  language: string;
  errorCode: string | null;
};

export type Decision = {
  action: string;
  actionName: string;
  actionMeaning: string;
  confidence: number;
  rationale: string;
  decidingFactor: string | null;
  routedTo: string | null;
};

export type Executed = {
  detail: string;
  target: string | null;
  replyText: string | null;
  replyLanguage: string | null;
  requiresHuman: boolean;
  executed: boolean;
  linkedTicketIds: string[];
};

export type EvidenceItem = {
  source: string;
  itemId: string;
  score: number | null;
  excerpt: string | null;
};

export type Ticket = {
  id: string;
  body: string;
  requester: string;
  channel: string;
  ageMinutes: number;
  note: string | null;
  extracted: Extracted;
  factors: Factor[];
  decision: Decision;
  evidence: EvidenceItem[];
  executed: Executed;
};

export type Metrics = {
  goldenVersion: string;
  cases: number;
  accuracy: string;
  accuracyBaseline: string;
  accuracyLocal: string;
  byLanguage: { en: string; de: string };
  costBaseline: number;
  costRouted: number;
  costCached: number;
  savingRouted: string;
  savingCached: string;
  unloggedDecisions: number;
  decisionsRecorded: number;
  auditLookupMs: number;
  faultScenarios: number;
  reports: Record<string, string>;
};

export type DemoData = {
  generatedFrom: string;
  goldenVersion: string;
  ladder: { rank: number; factor: string; action: string }[];
  metrics: Metrics;
  tickets: Ticket[];
};
