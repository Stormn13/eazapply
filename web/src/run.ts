// Browser-side orchestration: the server is stateless, so the run lives here
// (and in sessionStorage, so a refresh resumes from the last finished step).

import {
  ApiError,
  compilePdf,
  draftResume,
  fetchJd,
  layoutLatex,
  repairLatex,
  scoreResume,
  uploadSources,
} from "./api";

const STORAGE = "eazapply.run";
const MAX_REPAIRS = 2;

export interface Draft {
  text: string;
  score?: number;
  feedback?: string[];
}

export interface RunError {
  code: string;
  message: string;
  log?: string;
}

export interface Run {
  url: string;
  status: "running" | "done" | "error";
  log: string[];
  sourceText?: string;
  sourceFiles?: string[];
  jd?: string;
  drafts: Draft[];
  next?: "revise" | "finish";
  stopReason?: string;
  latex?: string;
  filename?: string;
  repairs: number;
  compileLog?: string;
  pdfBase64?: string;
  error?: RunError;
}

export function newRun(url: string): Run {
  return { url, status: "running", log: [], drafts: [], repairs: 0 };
}

export function loadRun(): Run | null {
  try {
    const raw = sessionStorage.getItem(STORAGE);
    return raw ? (JSON.parse(raw) as Run) : null;
  } catch {
    return null;
  }
}

export function saveRun(run: Run | null): void {
  try {
    if (run) sessionStorage.setItem(STORAGE, JSON.stringify(run));
    else sessionStorage.removeItem(STORAGE);
  } catch {
    // Storage full or disabled: the run still works, it just won't survive a refresh.
  }
}

export function bestDraft(run: Run): Draft | undefined {
  return run.drafts
    .filter((draft) => draft.score !== undefined)
    .reduce<Draft | undefined>((best, draft) => (!best || draft.score! > best.score! ? draft : best), undefined);
}

/** True when resuming needs the PDFs again (they can't be kept across a refresh). */
export function needsFiles(run: Run): boolean {
  return run.sourceText === undefined;
}

function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1] ?? "");
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

export function pdfBlob(run: Run): Blob | null {
  if (!run.pdfBase64) return null;
  const bytes = Uint8Array.from(atob(run.pdfBase64), (c) => c.charCodeAt(0));
  return new Blob([bytes], { type: "application/pdf" });
}

/**
 * Advance the run step by step until it finishes or fails. `update` receives a
 * fresh copy after every change. Calling it again on a failed run resumes it.
 */
export async function advance(start: Run, files: File[], update: (run: Run) => void): Promise<void> {
  let run: Run = { ...start, status: "running", error: undefined };
  const commit = (patch: Partial<Run>) => {
    run = { ...run, ...patch };
    saveRun(run);
    update(run);
  };
  const say = (line: string) => commit({ log: [...run.log, line] });
  const amend = (suffix: string) => commit({ log: [...run.log.slice(0, -1), run.log[run.log.length - 1] + suffix] });

  try {
    commit({});

    if (run.sourceText === undefined) {
      say(`> reading ${files.length} PDF${files.length === 1 ? "" : "s"}…`);
      const sources = await uploadSources(files);
      commit({ sourceText: sources.source_text, sourceFiles: sources.files.map((file) => file.name) });
      amend(" ok");
    }

    if (run.jd === undefined) {
      say("> fetching the job posting…");
      const { jd } = await fetchJd(run.url);
      commit({ jd });
      amend(" ok");
    }

    while (run.next !== "finish") {
      const last = run.drafts[run.drafts.length - 1];
      if (!last || (last.score !== undefined && run.next === "revise")) {
        const number = run.drafts.length + 1;
        say(number === 1 ? "> writing draft 1…" : `> revising: draft ${number}…`);
        const { resume_text } = await draftResume({
          jd: run.jd!,
          source_text: run.sourceText!,
          resume_text: last?.text ?? "",
          feedback: last?.feedback ?? [],
        });
        commit({ drafts: [...run.drafts, { text: resume_text }] });
        amend(" done");
      } else {
        say(`> scoring draft ${run.drafts.length}…`);
        const history = run.drafts.flatMap((draft) => (draft.score === undefined ? [] : [draft.score]));
        const result = await scoreResume({ jd: run.jd!, resume_text: last.text, score_history: history });
        const drafts = [...run.drafts.slice(0, -1), { ...last, score: result.score, feedback: result.feedback }];
        commit({ drafts, next: result.next, stopReason: result.stop_reason ?? undefined });
        amend(` ATS ${result.score.toFixed(1)}/10`);
        if (result.next === "finish" && result.stop_reason) say(`> stopping: ${result.stop_reason}`);
      }
    }

    if (run.latex === undefined) {
      const best = bestDraft(run)!;
      say(`> laying out the best draft (${best.score!.toFixed(1)})…`);
      const { latex, filename } = await layoutLatex({ jd: run.jd!, resume_text: best.text });
      commit({ latex, filename });
      amend(" ok");
    }

    while (run.pdfBase64 === undefined) {
      say("> rendering PDF…");
      try {
        const pdf = await compilePdf(run.latex!);
        commit({ pdfBase64: await blobToBase64(pdf), compileLog: undefined });
        amend(" ok");
      } catch (error) {
        if (!(error instanceof ApiError) || error.code !== "compile_failed" || run.repairs >= MAX_REPAIRS) throw error;
        amend(" LaTeX error");
        say(`> fixing LaTeX (attempt ${run.repairs + 1} of ${MAX_REPAIRS})…`);
        const { latex } = await repairLatex({ latex: run.latex!, log: error.log ?? error.message });
        commit({ latex, repairs: run.repairs + 1, compileLog: error.log });
        amend(" ok");
      }
    }

    say("> done.");
    commit({ status: "done" });
  } catch (error) {
    const known = error instanceof ApiError;
    const runError: RunError = {
      code: known ? error.code : "unexpected",
      message: known ? error.message : "Something went wrong in the page. Retry.",
      log: known ? error.log : undefined,
    };
    if (run.log.length) amend(" failed");
    commit({ status: "error", error: runError });
  }
}
