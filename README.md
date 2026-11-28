# EazApply

**[Try it live → eazapply.vercel.app](https://eazapply.vercel.app/)** · [Watch the YouTube demo](https://www.youtube.com/watch?v=4bEn4I3vJm8)

EazApply tailors a resume to a job posting. Paste a job link and upload your existing resume PDFs. EazApply drafts a tailored resume using only facts from those PDFs, scores it against the role, revises it, and returns a typeset PDF. It runs as a web app on Vercel, or as a command-line tool.

## How it works

```mermaid
flowchart LR
    A[Job posting URL] --> B[Fetch page and summarize requirements]
    S[Your resume PDFs] --> T[Extract text]
    B --> D[Draft resume]
    T --> D
    D --> E[Score against the role]
    E -->|Revise| D
    E -->|Target, plateau, regression, or 5 drafts| F[Lay out best draft in LaTeX]
    F --> G[Render PDF]
    G -->|LaTeX error, up to 2 repairs| F
```

The revision loop stops when one of these happens:
- the ATS-style score reaches **9.5/10**
- the score improves by less than **0.1**
- the score drops
- five drafts have been written

The highest-scoring draft is laid out with [the LaTeX template](core/resume_format/format.tex). If the PDF fails to render, the model repairs the LaTeX up to two times.

### Web architecture

Each step is a short, separate request (`POST /api/sources`, `/jd`, `/draft`, `/score`, `/latex`, `/compile`, `/repair`). The **browser** holds the run's state and drives the loop. Every request finishes well inside Vercel's 300-second function limit, and nothing is stored on the server: no database, no saved files.

| Piece | Where |
|---|---|
| Frontend (Vite + React) | [`web/`](web/) |
| API (FastAPI, one Vercel function) | [`api/index.py`](api/index.py) |
| Workflow steps shared by the API and CLI | [`core/`](core/) |
| Command-line runner (LangGraph) | [`main.py`](main.py) |

Resume text goes to the AI provider picked in the page's settings, [Gemini](https://ai.google.dev/) or [LLM7](https://llm7.io/), for writing, and LaTeX goes to [latex.ytotech.com](https://latex.ytotech.com) for rendering. The web page tells users this next to the upload box.

## Deploy to Vercel

[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https%3A%2F%2Fgithub.com%2FStormn13%2Feazapply&env=GEMINI_API_KEY&envDescription=Server-side%20Gemini%20key%20used%20when%20visitors%20don%27t%20bring%20their%20own&envLink=https%3A%2F%2Faistudio.google.com%2Fapikey)

1. Click the button, or import the repository in Vercel. The project settings come from [`vercel.json`](vercel.json); keep the root directory as the repository root.
2. Set the environment variables:

   | Variable | Required | Purpose |
   |---|---|---|
   | `GEMINI_API_KEY` | At least one key recommended | Shared Gemini key, used when a visitor doesn't add their own. Stays on the server. |
   | `LLM7_API_KEY` | | Shared LLM7 key. A provider without a shared key still works for visitors who bring their own. |
   | `LLM_PROVIDER` | No | Default provider in the dropdown (`gemini` or `llm7`). Defaults to the first one with a key. |
   | `GEMINI_MODEL`, `LLM7_MODEL` | No | Model overrides. Defaults: `gemini-2.5-flash` and LLM7's `default`. |
   | `LATEX_COMPILE_URL` | No | Your own [latex-on-http](https://github.com/YtoTech/latex-on-http) instance, if you don't want to use the public one. |

3. Deploy, then open `https://<your-app>/api/health`. It should return `{"ok": true}`.
4. **Protect your key with a firewall rule.** Go to **Firewall → Configure → New rule** and set:
   - **If:** request path starts with `/api/`, **and** request header `X-LLM-Key` is missing
   - **Then:** rate limit with a fixed window of 10 minutes and 20 requests per IP, then deny

   One full run is about 6–15 requests, so this allows roughly one run per 10 minutes on your key. Visitors who add their own key in the page's settings aren't limited. If the rule editor can't match a missing header, apply the limit to all `/api/` requests.

The API also has these limits built in:
- up to 5 PDFs per run, 4 MB in total
- caps on the size of each text input
- 10 PDF renders per IP per 10 minutes, counted in memory on each instance

### Security notes

- The API never compiles LaTeX locally. TeX can read any file the process can reach, including environment variables, so rendering always goes to the remote service.
- The job-page fetcher accepts only `http(s)` URLs that resolve to public addresses, and checks again after each redirect.
- A visitor's own key is stored in their browser's `localStorage`. It is sent with each request in the `X-LLM-Key` header, with the chosen provider in `X-LLM-Provider`, and never logged or stored by the server.

## Local development

Requires Python 3.11+ and Node 20+.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt uvicorn
cp .env.example .env               # then set GEMINI_API_KEY and/or LLM7_API_KEY

uvicorn api.index:app --reload --port 8000     # API, from the repository root
npm --prefix web install
npm --prefix web run dev                       # frontend at http://localhost:5173; proxies /api to :8000
```

The API docs are at `http://localhost:8000/api/docs`.

## Command-line use

Put one or more resume PDFs anywhere under `user_data/` (for example `user_data/career_sources/`), then run:

```bash
python main.py https://careers.example.com/jobs/1234
```

The resume is saved to `user_data/generated/<role-name>.pdf`, with the `.tex` next to it. Existing files are never overwritten; a suffix such as `-2` is added instead.

The CLI renders with local `pdflatex` if it's installed ([MiKTeX](https://miktex.org/) or TeX Live), and otherwise uses the remote service. To choose explicitly, set `LATEX_COMPILER=local` or `LATEX_COMPILER=remote`. If rendering still fails after the repairs, the failed `.tex` and its compiler log are kept in `user_data/generated/`.

Some sites, including LinkedIn, block automated requests or require a login. Use a job page that's publicly accessible.

## Tests

```bash
python -m unittest discover -s tests -t .
npm --prefix web run build        # type-checks the frontend
```

## Screenshots

Generated resume PDF using synthetic demo data:

![EazApply generated resume demo](docs/screenshots/eazapply-demo-1.png)

## Notes

- The ATS score is an LLM-generated estimate for comparing drafts, not a score from a specific employer's ATS.
- Resume content is meant to come only from the supplied PDFs. Review every line of the generated resume before you use it.
- To change the layout, edit [`core/resume_format/format.tex`](core/resume_format/format.tex). It compiles with both pdflatex and XeLaTeX.
