import { useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from "react";
import { fetchProviders, getKey, getProvider, setKey, setProvider, type ProviderInfo } from "./api";
import { HeroArt } from "./HeroArt";
import { advance, bestDraft, loadRun, needsFiles, newRun, pdfBlob, saveRun, type Run } from "./run";
import { Window } from "./Window";

const MAX_FILES = 5;
const MAX_TOTAL_BYTES = 4 * 1024 * 1024;
const KEY_ERRORS = new Set(["rate_limited", "key_rejected", "key_missing", "llm_unavailable"]);
const REPO_URL = "https://github.com/Stormn13/eazapply";
const LOW_MATCH_SCORE = 5;
// Shown until /api/providers answers (or if it can't be reached).
const FALLBACK_PROVIDERS: ProviderInfo[] = [
  { id: "gemini", label: "Gemini", model: "", shared_key: true, key_url: "https://aistudio.google.com/apikey" },
  { id: "llm7", label: "LLM7", model: "", shared_key: true, key_url: "https://llm7.io" },
];

function initialRun(): Run | null {
  const run = loadRun();
  if (run?.status === "running") {
    // A reload stopped the requests mid-step; offer to resume from the last finished step.
    return { ...run, status: "error", error: { code: "interrupted", message: "The page was reloaded during a run." } };
  }
  return run;
}

function formatBytes(bytes: number): string {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function App() {
  const [run, setRun] = useState<Run | null>(initialRun);
  const [url, setUrl] = useState(run?.url ?? "");
  const [files, setFiles] = useState<File[]>([]);
  const [filesChanged, setFilesChanged] = useState(false);
  const [fileError, setFileError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [providers, setProviders] = useState<ProviderInfo[]>(FALLBACK_PROVIDERS);
  const [providerId, setProviderId] = useState(() => getProvider() ?? FALLBACK_PROVIDERS[0].id);
  const [apiKey, setApiKey] = useState(() => getKey(providerId));
  const [showKey, setShowKey] = useState(false);
  const keyInput = useRef<HTMLInputElement>(null);
  const urlInput = useRef<HTMLInputElement>(null);
  const logEnd = useRef<HTMLLIElement>(null);

  const running = run?.status === "running";
  const pdfUrl = useMemo(() => {
    const blob = run ? pdfBlob(run) : null;
    return blob ? URL.createObjectURL(blob) : null;
  }, [run?.pdfBase64]);
  useEffect(() => {
    return () => {
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
    };
  }, [pdfUrl]);
  useEffect(() => {
    // Block body on purpose: newer browsers return a Promise from scrollIntoView.
    logEnd.current?.scrollIntoView({ block: "nearest" });
  }, [run?.log.length]);

  useEffect(() => {
    fetchProviders()
      .then(({ default: fallback, providers: list }) => {
        setProviders(list);
        const stored = getProvider();
        const chosen = list.some((p) => p.id === stored) ? stored! : fallback;
        chooseProvider(chosen);
      })
      .catch(() => setProvider(getProvider() ?? FALLBACK_PROVIDERS[0].id));
  }, []);

  const provider = providers.find((p) => p.id === providerId) ?? providers[0];

  function chooseProvider(id: string) {
    setProvider(id);
    setProviderId(id);
    setApiKey(getKey(id));
    setShowKey(false);
  }

  function saveKey(value: string) {
    setApiKey(value);
    setKey(providerId, value);
  }

  function addFiles(incoming: FileList | null) {
    if (!incoming) return;
    const pdfs = Array.from(incoming).filter((file) => file.type === "application/pdf" || /\.pdf$/i.test(file.name));
    const skipped = incoming.length - pdfs.length;
    const next = [...files, ...pdfs.filter((file) => !files.some((f) => f.name === file.name && f.size === file.size))];
    const total = next.reduce((sum, file) => sum + file.size, 0);
    if (next.length > MAX_FILES) return setFileError(`Up to ${MAX_FILES} PDFs per run.`);
    if (total > MAX_TOTAL_BYTES) return setFileError("PDFs are limited to 4 MB in total.");
    setFileError(skipped ? "Only PDF files are accepted; others were skipped." : "");
    setFiles(next);
    setFilesChanged(true);
  }

  function removeFile(index: number) {
    setFiles(files.filter((_, i) => i !== index));
    setFilesChanged(true);
    setFileError("");
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    addFiles(event.dataTransfer.files);
  }

  const canReuseSources = Boolean(run?.sourceText !== undefined && !filesChanged);
  const hasSources = files.length > 0 || canReuseSources;
  const needsOwnKey = !provider.shared_key && !apiKey.trim();
  const canStart = !running && url.trim().length > 0 && hasSources && !needsOwnKey;

  function start(event?: FormEvent) {
    event?.preventDefault();
    if (!canStart) return;
    const fresh = newRun(url.trim());
    if (canReuseSources && run) {
      fresh.sourceText = run.sourceText;
      fresh.sourceFiles = run.sourceFiles;
    }
    setFilesChanged(false);
    void advance(fresh, files, setRun);
  }

  function resume() {
    if (!run) return;
    if (run.url !== url.trim() || filesChanged) return start();
    if (needsFiles(run) && files.length === 0) return;
    void advance(run, files, setRun);
  }

  function reset() {
    saveRun(null);
    setRun(null);
    setFiles([]);
    setFilesChanged(false);
    urlInput.current?.focus();
  }

  useEffect(() => {
    if (run?.status === "error" && run.error && KEY_ERRORS.has(run.error.code)) keyInput.current?.focus();
  }, [run?.status, run?.error?.code]);

  const best = run ? bestDraft(run) : undefined;
  const lastScored = run?.drafts.filter((draft) => draft.score !== undefined).at(-1);
  const filename = run?.filename ?? "resume";
  const texUrl = useMemo(
    () => (run?.latex && run.status === "done" ? URL.createObjectURL(new Blob([run.latex], { type: "application/x-tex" })) : null),
    [run?.latex, run?.status],
  );
  useEffect(() => {
    return () => {
      if (texUrl) URL.revokeObjectURL(texUrl);
    };
  }, [texUrl]);

  return (
    <>
      <nav className="topbar" aria-label="Main">
        <a className="topbar__brand" href="#top">
          <img src="/favicon.svg" alt="" width="20" height="20" />
          eazapply
        </a>
        <a href="#how">How it works</a>
        <a href={REPO_URL} target="_blank" rel="noreferrer">
          GitHub
        </a>
      </nav>

      <main id="top">
        <header className="hero">
          <div className="hero__copy">
            <h1>
              Tailor your resume
              <br />
              to any job.
            </h1>
            <p>Paste a job link, drop your resumes, get an ATS-checked PDF.</p>
            <button className="button" type="button" onClick={() => urlInput.current?.focus()}>
              Start ▸
            </button>
          </div>
          <HeroArt />
        </header>

        <form className="band" onSubmit={start} aria-label="New run">
          <div className="grid grid--inputs">
            <div className="stack">
              <Window title="job.url">
                <label className="label" htmlFor="job-url">
                  Link to the job posting
                </label>
                <input
                  ref={urlInput}
                  id="job-url"
                  className="field"
                  type="url"
                  inputMode="url"
                  placeholder="https://careers.example.com/jobs/1234"
                  value={url}
                  onChange={(event) => setUrl(event.target.value)}
                  disabled={running}
                  required
                />
                <p className="hint">Use a public page. Sites behind a login, like LinkedIn, usually block this.</p>
              </Window>

              <Window title="sources/">
                <div
                  className={`dropzone${dragging ? " dropzone--active" : ""}`}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={onDrop}
                >
                  <input
                    id="sources"
                    type="file"
                    accept="application/pdf,.pdf"
                    multiple
                    className="visually-hidden"
                    onChange={(event) => {
                      addFiles(event.target.files);
                      event.target.value = "";
                    }}
                    disabled={running}
                  />
                  <label htmlFor="sources" className="dropzone__label">
                    <strong>Drop your resume PDFs here</strong> or <u>browse</u>
                    <span className="hint">Up to {MAX_FILES} PDFs, 4 MB in total. Every fact on the new resume comes from these.</span>
                  </label>
                </div>
                {fileError && <p className="field-error">{fileError}</p>}
                {files.length > 0 && (
                  <ul className="files">
                    {files.map((file, index) => (
                      <li key={`${file.name}-${file.size}`}>
                        <span className="files__name">{file.name}</span>
                        <span className="files__size">{formatBytes(file.size)}</span>
                        <button type="button" className="icon-button" onClick={() => removeFile(index)} disabled={running} aria-label={`Remove ${file.name}`}>
                          ✕
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                {files.length === 0 && canReuseSources && (
                  <p className="hint">Using the PDFs from your last run: {run?.sourceFiles?.join(", ")}.</p>
                )}
                <p className="privacy">
                  Your files are sent to {provider.label} (writing) and latex.ytotech.com (PDF rendering) and aren't stored by
                  us.
                </p>
              </Window>
            </div>

            <Window title="settings.cfg" className="settings">
              <label className="label" htmlFor="provider">
                AI provider
              </label>
              <select
                id="provider"
                className="field"
                value={providerId}
                onChange={(event) => chooseProvider(event.target.value)}
                disabled={running}
              >
                {providers.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                    {p.model && p.model !== "default" ? ` (${p.model})` : ""}
                  </option>
                ))}
              </select>
              <p className="hint">If one provider is busy or rate-limited, switch and resume.</p>

              <label className="label label--spaced" htmlFor="api-key">
                Your {provider.label} API key <span className="optional">{provider.shared_key ? "optional" : "required"}</span>
              </label>
              <div className="key-row">
                <input
                  ref={keyInput}
                  id="api-key"
                  className="field"
                  type={showKey ? "text" : "password"}
                  autoComplete="off"
                  spellCheck={false}
                  placeholder={provider.shared_key ? "Leave empty to use the shared key" : `Paste your ${provider.label} key`}
                  value={apiKey}
                  onChange={(event) => saveKey(event.target.value)}
                />
                <button type="button" className="button button--small" onClick={() => setShowKey(!showKey)}>
                  {showKey ? "Hide" : "Show"}
                </button>
              </div>
              <p className="hint">
                Stored in this browser only and sent with each request. Our server never saves it.
                {provider.shared_key
                  ? " Runs on the shared key are limited; your own key has no limit."
                  : " This server has no shared key for this provider."}{" "}
                Get one at{" "}
                <a href={provider.key_url} target="_blank" rel="noreferrer">
                  {new URL(provider.key_url).hostname}
                </a>
                .
              </p>
              {apiKey && (
                <button type="button" className="link-button" onClick={() => saveKey("")}>
                  Forget my {provider.label} key
                </button>
              )}
            </Window>
          </div>

          <div className="actions">
            <button className="button button--primary" type="submit" disabled={!canStart}>
              {running ? "Running…" : run?.status === "done" ? "Run again ▸" : "Generate ▸"}
            </button>
            {!running && !canStart && (
              <span className="hint">
                {!url.trim() ? "Add a job link" : !hasSources ? "Add at least one PDF" : `Add your ${provider.label} key`} to start.
              </span>
            )}
          </div>
        </form>

        {run && (
          <div className="band band--run">
            <Window title="run.log" className="runlog">
              <ol className="log" aria-live="polite">
                {run.log.map((line, index) => (
                  <li key={index}>{line}</li>
                ))}
                {running && (
                  <li ref={logEnd} className="log__cursor" aria-hidden="true">
                    ▮
                  </li>
                )}
              </ol>
            </Window>

            {run.jd && (
              <Window title="job.md" className="job">
                <details open={run.status !== "done"}>
                  <summary>What the model read from the job posting</summary>
                  <div className="job__text">{run.jd}</div>
                </details>
                <p className="hint">If this isn't the job you linked, the page probably needs a login or loads with JavaScript. Try another link.</p>
              </Window>
            )}

            {run.status === "error" && run.error && (
              <Window title="error.txt" tone="alert">
                <p className="error-message">{run.error.message}</p>
                {KEY_ERRORS.has(run.error.code) && <p className="hint">Add your own key or switch provider in settings.cfg above, then resume.</p>}
                {run.error.log && (
                  <details>
                    <summary>Compiler log</summary>
                    <pre className="pre">{run.error.log}</pre>
                  </details>
                )}
                {needsFiles(run) && files.length === 0 && <p className="hint">Add your PDFs again to resume.</p>}
                <div className="button-row">
                  <button type="button" className="button" onClick={resume} disabled={needsFiles(run) && files.length === 0}>
                    {run.error.code === "compiler_unavailable" ? "Retry compile" : "Resume"}
                  </button>
                  <button type="button" className="button" onClick={reset}>
                    Start over
                  </button>
                </div>
              </Window>
            )}

            {run.status === "done" && (
              <div className="grid grid--results">
                <Window title={`${filename}.pdf`} className="pdf">
                  {pdfUrl && <iframe className="pdf__frame" src={pdfUrl} title="Your tailored resume" />}
                  <p className="pdf__mobile hint">Your PDF is ready. Download it below.</p>
                  <div className="button-row">
                    {pdfUrl && (
                      <a className="button button--primary" href={pdfUrl} download={`${filename}.pdf`}>
                        Download PDF
                      </a>
                    )}
                    {texUrl && (
                      <a className="button" href={texUrl} download={`${filename}.tex`}>
                        Download .tex
                      </a>
                    )}
                  </div>
                </Window>

                <Window title="ats_report.txt" className="report">
                  {best?.score !== undefined && best.score < LOW_MATCH_SCORE && (
                    <div className="notice" role="note">
                      <strong>Low match ({best.score.toFixed(1)}/10).</strong> This role asks for things your PDFs don't show,
                      and rewording can't add them. See the feedback below. A role closer to your background will score
                      higher.
                    </div>
                  )}
                  <p className="label">Score per draft</p>
                  <ol className="scores">
                    {run.drafts.map((draft, index) =>
                      draft.score === undefined ? null : (
                        <li key={index} className={draft === best ? "scores__best" : ""}>
                          <span className="scores__value">{draft.score.toFixed(1)}</span>
                          <span className="scores__name">draft {index + 1}</span>
                        </li>
                      ),
                    )}
                  </ol>
                  <p className="hint">The PDF uses the highest-scoring draft. Scores are an LLM estimate, not a real employer's ATS.</p>
                  {lastScored?.feedback && lastScored.feedback.length > 0 && (
                    <>
                      <p className="label">Last feedback</p>
                      <ul className="feedback">
                        {lastScored.feedback.map((item, index) => (
                          <li key={index}>{item}</li>
                        ))}
                      </ul>
                    </>
                  )}
                  <p className="hint">Check every line before you send it. The resume should only contain facts from your PDFs.</p>
                </Window>
              </div>
            )}
          </div>
        )}

        <section id="how" className="band">
          <Window title="how_it_works.md">
            <ol className="steps">
              <li>
                <strong>Read.</strong> We fetch the job posting and pull out what the role asks for.
              </li>
              <li>
                <strong>Draft and score.</strong> A model rewrites your resume from your PDFs only, scores it against the
                role, and revises up to five times, stopping when the score stops improving.
              </li>
              <li>
                <strong>Typeset.</strong> The best draft is laid out in LaTeX and rendered to a PDF you can download.
              </li>
            </ol>
          </Window>
        </section>
      </main>

      <footer className="footer">
        Nothing is stored on our servers. <a href={REPO_URL}>Source on GitHub</a>.
      </footer>
    </>
  );
}
