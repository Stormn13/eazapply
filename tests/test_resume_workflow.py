import json
import socket
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import core.compiler as compiler
import core.nodes.ats_score as ats_node
import core.nodes.jd_to_resume as draft_node
import core.nodes.latex_to_pdf as pdf_node
import core.nodes.resume_to_latex as latex_node
import core.nodes.webscrap as scrape_node
from core.compiler import CompileResult, CompilerUnavailable
from core.models import model_config
from core.output import write_unique
from core.sources import SourceError, extract_pdf_text, format_sources, load_source_dir


def config_for(fn):
    return model_config(RunnableLambda(fn))


class AtsWorkflowTests(unittest.TestCase):
    def test_parser_validates_score_and_feedback(self) -> None:
        self.assertEqual(
            ats_node._parse_ats_result('{"score": 8.75, "feedback": ["Add supported keywords"]}'),
            (8.75, ["Add supported keywords"]),
        )
        with self.assertRaises(ValueError):
            ats_node._parse_ats_result('{"score": 11, "feedback": []}')
        with self.assertRaises(ValueError):
            ats_node._parse_ats_result('{"score": 8, "feedback": "not a list"}')

    def test_ats_node_tracks_scores_and_preserves_best_resume(self) -> None:
        result = ats_node.ats_score(
            {
                "jd": "Python developer",
                "resume_text": "Current draft",
                "ats_score_history": [8.1],
                "best_resume_text": "Earlier draft",
                "best_ats_score": 8.2,
            },
            config_for(lambda _: AIMessage(content=json.dumps({"score": 8.4, "feedback": ["Clarify project impact"]}))),
        )

        self.assertEqual(result["ats_score_history"], [8.1, 8.4])
        self.assertEqual(result["best_resume_text"], "Current draft")
        self.assertEqual(result["best_ats_score"], 8.4)

    def test_router_stops_on_target_plateau_regression_or_iteration_cap(self) -> None:
        cases = [
            ({"ats_score_history": [9.5], "resume_iteration": 1}, "generate_latex"),
            ({"ats_score_history": [8.0, 8.05], "resume_iteration": 2}, "generate_latex"),
            ({"ats_score_history": [8.0, 7.9], "resume_iteration": 2}, "generate_latex"),
            ({"ats_score_history": [8.0, 8.2], "resume_iteration": 5}, "generate_latex"),
            ({"ats_score_history": [8.0, 8.2], "resume_iteration": 2}, "revise_resume"),
        ]
        for state, expected in cases:
            with self.subTest(state=state):
                self.assertEqual(ats_node.route_after_ats_score(state), expected)

    def test_stop_reason_explains_why_the_loop_ends(self) -> None:
        self.assertIsNone(ats_node.stop_reason([7.0, 8.0], 2))
        self.assertEqual(ats_node.stop_reason([9.6], 1), "reached the target score (9.5)")
        self.assertEqual(ats_node.stop_reason([3.0, 3.0], 2), "score didn't improve (3.0 → 3.0)")
        self.assertEqual(ats_node.stop_reason([8.0, 7.5], 2), "score dropped (8.0 → 7.5); keeping the best draft")
        self.assertEqual(ats_node.stop_reason([5, 6, 7, 8, 9], 5), "reached the 5-draft limit")

    def test_scoring_and_drafting_prompts_know_today(self) -> None:
        today = date.today().isoformat()
        prompts = []

        def capture(prompt_value):
            prompts.append(prompt_value.to_messages()[0].content)
            return AIMessage(content=json.dumps({"score": 7, "feedback": []}))

        ats_node.ats_score({"jd": "Role", "resume_text": "Draft"}, config_for(capture))
        draft_node.jd_to_resume({"jd": "Role", "source_text": "Facts"}, config_for(lambda p: prompts.append(p.to_messages()[0].content) or "Draft"))
        self.assertEqual(len(prompts), 2)
        for system in prompts:
            self.assertIn(f"Today's date is {today}", system)

    def test_revision_uses_feedback_and_supplied_source_text(self) -> None:
        captured = {}

        def capture_prompt(prompt_value):
            captured["human"] = prompt_value.to_messages()[1].content
            return "Revised resume"

        result = draft_node.jd_to_resume(
            {
                "jd": "Python developer",
                "source_text": "[Source resume: cv.pdf]\nBuilt Python tools",
                "resume_text": "Current draft",
                "ats_feedback": ["Bring Python project experience forward"],
                "resume_iteration": 2,
            },
            config_for(capture_prompt),
        )

        self.assertEqual(result["resume_text"], "Revised resume")
        self.assertEqual(result["resume_iteration"], 3)
        self.assertIn("Current draft", captured["human"])
        self.assertIn("Bring Python project experience forward", captured["human"])
        self.assertIn("[Source resume: cv.pdf]\nBuilt Python tools", captured["human"])

    def test_drafting_requires_source_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "source_text"):
            draft_node.jd_to_resume({"jd": "Python developer"}, config_for(lambda _: "unused"))


class SourceTests(unittest.TestCase):
    def test_rejects_non_pdf_bytes(self) -> None:
        with self.assertRaisesRegex(SourceError, "not a PDF"):
            extract_pdf_text(b"hello", "notes.txt")
        with self.assertRaisesRegex(SourceError, "could not be read"):
            extract_pdf_text(b"%PDF-1.4 garbage", "broken.pdf")

    def test_format_labels_sources_and_skips_empty(self) -> None:
        self.assertEqual(
            format_sources([("a.pdf", "Alpha"), ("b.pdf", "  "), ("c.pdf", "Gamma")]),
            "[Source resume: a.pdf]\nAlpha\n\n[Source resume: c.pdf]\nGamma",
        )

    def test_source_dir_skips_generated_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "career").mkdir()
            (root / "generated").mkdir()
            (root / "career" / "cv.pdf").write_bytes(b"cv")
            (root / "generated" / "old.pdf").write_bytes(b"old")
            with patch("core.sources.extract_pdf_text", side_effect=lambda data, name: f"text of {name}"):
                text = load_source_dir(root)
        self.assertEqual(text, "[Source resume: cv.pdf]\ntext of cv.pdf")


class ScrapeTests(unittest.TestCase):
    def _response(self, status=200, body=b"", location=None):
        response = MagicMock()
        response.status_code = status
        response.is_redirect = location is not None
        response.headers = {"location": location} if location else {}
        response.encoding = "utf-8"
        response.iter_content.return_value = [body]
        response.__enter__.return_value = response
        return response

    def _public_dns(self, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    def test_rejects_non_http_and_private_addresses(self) -> None:
        self.assertEqual(scrape_node.webscrap({"jd_link": "file:///etc/passwd"})["error_code"], 1)
        private = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]
        with patch.object(scrape_node.socket, "getaddrinfo", return_value=private):
            result = scrape_node.webscrap({"jd_link": "http://metadata.internal/"})
        self.assertIn("private network", result["error_message"])

    def test_redirect_to_private_address_is_blocked(self) -> None:
        def dns(host, *args, **kwargs):
            ip = "10.0.0.5" if host == "internal.example" else "93.184.216.34"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))]

        with (
            patch.object(scrape_node.socket, "getaddrinfo", side_effect=dns),
            patch.object(scrape_node.requests, "get", return_value=self._response(302, location="https://internal.example/")),
        ):
            result = scrape_node.webscrap({"jd_link": "https://jobs.example/role"})
        self.assertIn("private network", result["error_message"])

    def test_short_page_fails_with_login_hint(self) -> None:
        with (
            patch.object(scrape_node.socket, "getaddrinfo", side_effect=self._public_dns),
            patch.object(scrape_node.requests, "get", return_value=self._response(body=b"<p>Sign in</p>")),
        ):
            result = scrape_node.webscrap({"jd_link": "https://www.linkedin.com/jobs/view/1/"})
        self.assertEqual(result["error_code"], scrape_node.SCRAPE_FAILED)
        self.assertIn("LinkedIn", result["error_message"])
        self.assertEqual(scrape_node.route_after_webscrap(result), "stop")

    def test_reads_job_page_text(self) -> None:
        page = b"<html><nav>menu</nav><p>" + b"Python engineer role. " * 30 + b"</p><script>x()</script></html>"
        with (
            patch.object(scrape_node.socket, "getaddrinfo", side_effect=self._public_dns),
            patch.object(scrape_node.requests, "get", return_value=self._response(body=page)),
        ):
            result = scrape_node.webscrap({"jd_link": "https://jobs.example/role"})
        self.assertIn("Python engineer role.", result["raw_website_text"])
        self.assertNotIn("menu", result["raw_website_text"])
        self.assertNotIn("x()", result["raw_website_text"])
        self.assertEqual(scrape_node.route_after_webscrap(result), "extract")


class LatexWorkflowTests(unittest.TestCase):
    def _template(self, root: Path) -> Path:
        template = root / "format.tex"
        template.write_text(
            r"\documentclass{article}" "\n" r"\begin{document}" "\n"
            "Example content that should be replaced\n" r"\end{document}" "\n",
            encoding="utf-8",
        )
        return template

    def test_latex_node_uses_template_preamble_and_best_resume(self) -> None:
        generated_body = r"\section{Skills}" "\n" r"\begin{resume_list}" "\n" r"\item Python" "\n" r"\end{resume_list}"
        prompts = []

        def generate(prompt_value):
            prompts.append(prompt_value.to_messages()[1].content)
            if prompt_value.to_messages()[0].content.startswith("Give the job description a concise filename label"):
                return "Machine Learning Intern"
            return generated_body

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(latex_node, "TEMPLATE_PATH", self._template(Path(temp_dir))):
                result = latex_node.resume_to_latex(
                    {
                        "best_resume_text": "Verified candidate resume",
                        "resume_text": "Lower scoring draft",
                        "jd": "Machine learning internship",
                    },
                    config_for(generate),
                )

        output = result["latex"]
        self.assertEqual(result["filename_stem"], "machine-learning-intern")
        self.assertTrue(output.startswith(r"\documentclass{article}"))
        self.assertIn(generated_body, output)
        self.assertNotIn("Example content", output)
        self.assertEqual(output.count(r"\begin{document}"), 1)
        self.assertEqual(output.count(r"\end{document}"), 1)
        self.assertIn("Verified candidate resume", prompts[0])

    def test_latex_node_falls_back_when_filename_label_is_unusable(self) -> None:
        def generate(prompt_value):
            if prompt_value.to_messages()[0].content.startswith("Give the job description a concise filename label"):
                return "Engineer"
            return r"\section{Skills}"

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(latex_node, "TEMPLATE_PATH", self._template(Path(temp_dir))):
                result = latex_node.resume_to_latex(
                    {"best_resume_text": "Resume", "jd": "Job"}, config_for(generate)
                )
        self.assertEqual(result["filename_stem"], latex_node.FALLBACK_FILENAME_STEM)

    def test_filename_label_requires_two_or_three_words_and_is_sanitized(self) -> None:
        for label in ("Engineer", "Machine Learning Software Engineer"):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "2- or 3-word"):
                    latex_node._generate_filename_stem("A job description", RunnableLambda(lambda _, value=label: value))

        self.assertEqual(
            latex_node._generate_filename_stem("A job description", RunnableLambda(lambda _: '"Machine Learning Intern!"')),
            "machine-learning-intern",
        )


class OutputTests(unittest.TestCase):
    def test_uses_a_unique_stem_when_files_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "machine-learning-intern.tex").write_text("existing tex")
            (output_dir / "machine-learning-intern-2.pdf").write_bytes(b"existing pdf")

            written = write_unique(output_dir, "machine-learning-intern", {".tex": "new", ".pdf": b"%PDF"})

            self.assertEqual(written[".tex"].name, "machine-learning-intern-3.tex")
            self.assertEqual(written[".pdf"].read_bytes(), b"%PDF")
            self.assertEqual((output_dir / "machine-learning-intern.tex").read_text(), "existing tex")
            self.assertEqual((output_dir / "machine-learning-intern-2.pdf").read_bytes(), b"existing pdf")


class CompilerTests(unittest.TestCase):
    def _http(self, status, content_type="application/json", content=b"", data=None):
        response = MagicMock()
        response.status_code = status
        response.headers = {"content-type": content_type}
        response.content = content
        response.text = json.dumps(data or {})
        response.json.return_value = data or {}
        return response

    def test_remote_returns_pdf(self) -> None:
        with patch.object(compiler.requests, "post", return_value=self._http(201, "application/pdf", b"%PDF-1.5")) as post:
            result = compiler.compile_remote("source", url="https://compile.example/builds/sync")
        self.assertEqual(result.pdf, b"%PDF-1.5")
        self.assertEqual(post.call_args.kwargs["json"]["compiler"], "pdflatex")
        self.assertEqual(post.call_args.kwargs["json"]["resources"], [{"main": True, "content": "source"}])

    def test_remote_compilation_error_returns_log(self) -> None:
        data = {"error": "COMPILATION_ERROR", "log_files": {"__main_document__.log": "! Undefined control sequence."}}
        with patch.object(compiler.requests, "post", return_value=self._http(400, data=data)):
            result = compiler.compile_remote("source")
        self.assertIsNone(result.pdf)
        self.assertIn("Undefined control sequence", result.log)

    def test_remote_outage_raises_unavailable(self) -> None:
        with patch.object(compiler.requests, "post", return_value=self._http(503)):
            with self.assertRaises(CompilerUnavailable):
                compiler.compile_remote("source")
        with patch.object(compiler.requests, "post", side_effect=compiler.requests.Timeout("slow")):
            with self.assertRaises(CompilerUnavailable):
                compiler.compile_remote("source")

    def test_compile_url_comes_from_environment(self) -> None:
        with (
            patch.dict(compiler.os.environ, {"LATEX_COMPILE_URL": "https://self-hosted.example/builds/sync"}),
            patch.object(compiler.requests, "post", return_value=self._http(201, "application/pdf", b"%PDF")) as post,
        ):
            compiler.compile_remote("source")
        self.assertEqual(post.call_args.args[0], "https://self-hosted.example/builds/sync")

    def test_local_compiles_and_reports_missing_pdflatex(self) -> None:
        def create_pdf(command, **kwargs):
            output_dir = Path(command[command.index("-output-directory") + 1])
            (output_dir / "resume.pdf").write_bytes(b"%PDF-1.4")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with (
            patch.object(compiler.shutil, "which", return_value="pdflatex"),
            patch.object(compiler.subprocess, "run", side_effect=create_pdf),
        ):
            self.assertEqual(compiler.compile_local("source").pdf, b"%PDF-1.4")

        with patch.object(compiler.shutil, "which", return_value=None):
            with self.assertRaisesRegex(CompilerUnavailable, "pdflatex is required"):
                compiler.compile_local("source")


class PdfNodeTests(unittest.TestCase):
    broken = r"\documentclass{article}\begin{document}Bad }} source\end{document}"
    fixed = r"\documentclass{article}\begin{document}Fixed source\end{document}"

    def test_repairs_and_retries(self) -> None:
        compiled = []

        def fake_compile(source):
            compiled.append(source)
            if len(compiled) == 1:
                return CompileResult(None, "! Too many }'s.\nl.1 Bad }} source")
            return CompileResult(b"%PDF-1.4", "")

        repair_prompts = []

        def repair(prompt_value):
            repair_prompts.append(prompt_value.to_messages()[1].content)
            return AIMessage(content=f"```latex\n{self.fixed}\n```")

        with patch.object(pdf_node, "compile_latex", side_effect=fake_compile):
            result = pdf_node.latex_to_pdf({"latex": self.broken}, config_for(repair))

        self.assertEqual(compiled, [self.broken, self.fixed])
        self.assertEqual(len(repair_prompts), 1)
        self.assertIn("Too many }'s", repair_prompts[0])
        self.assertIn(self.broken, repair_prompts[0])
        self.assertEqual(result, {"latex": self.fixed, "pdf": b"%PDF-1.4"})

    def test_stops_after_two_failed_repairs_and_keeps_source_and_log(self) -> None:
        compile_count = 0

        def failing_compile(source):
            nonlocal compile_count
            compile_count += 1
            return CompileResult(None, "! Too many }'s.")

        repairs = []
        with patch.object(pdf_node, "compile_latex", side_effect=failing_compile):
            with self.assertRaisesRegex(pdf_node.LatexCompileError, "after 2 repair attempts") as ctx:
                pdf_node.latex_to_pdf(
                    {"latex": self.broken},
                    config_for(lambda _: repairs.append(1) or AIMessage(content=self.fixed)),
                )

        self.assertEqual(len(repairs), 2)
        self.assertEqual(compile_count, 3)
        self.assertEqual(ctx.exception.source, self.fixed)
        self.assertIn("Too many }'s", ctx.exception.log)

    def test_keeps_compiler_log_if_repair_request_fails(self) -> None:
        with (
            patch.object(pdf_node, "compile_latex", return_value=CompileResult(None, "! Too many }'s.")),
            patch.object(pdf_node, "repair_latex", side_effect=RuntimeError("LLM7 unavailable")),
        ):
            with self.assertRaisesRegex(pdf_node.LatexCompileError, "LLM7 unavailable") as ctx:
                pdf_node.latex_to_pdf({"latex": self.broken}, config_for(lambda _: "unused"))

        self.assertEqual(ctx.exception.source, self.broken)
        self.assertIn("Too many }'s", ctx.exception.log)


if __name__ == "__main__":
    unittest.main()
