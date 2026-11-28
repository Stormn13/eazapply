import json
import os
import unittest
from unittest.mock import patch

import httpx
import openai
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import api.index as api
from core.compiler import CompileResult, CompilerUnavailable
from core.nodes.webscrap import ScrapeError


def tiny_pdf(text: str) -> bytes:
    """A minimal, valid one-page PDF containing `text`."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj".encode() + body + b"endobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


def fake_model(reply):
    return RunnableLambda(lambda _: AIMessage(content=reply(_) if callable(reply) else reply))


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(api.app)
        api.compile_limiter = api.SlidingWindowLimiter(api.COMPILE_LIMIT, api.COMPILE_WINDOW_SECONDS)
        self.models = []
        patcher = patch.object(api, "default_model", side_effect=lambda provider_id=None: self._next_model(f"server:{provider_id}"))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(api, "create_model", side_effect=lambda provider_id, key: self._next_model(f"{provider_id}:{key}"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.reply = "ok"

    def _next_model(self, key):
        self.models.append(key)
        return fake_model(self.reply)

    def assertError(self, response, status, code):
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(response.json()["error"]["code"], code)

    # -- sources

    def test_sources_extracts_text_and_labels_files(self) -> None:
        response = self.client.post(
            "/api/sources",
            files=[("files", ("cv.pdf", tiny_pdf("Built Python tools"), "application/pdf"))],
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIn("[Source resume: cv.pdf]", body["source_text"])
        self.assertIn("Built Python tools", body["source_text"])
        self.assertEqual(body["files"][0]["name"], "cv.pdf")

    def test_sources_rejects_non_pdf_too_many_and_too_large(self) -> None:
        response = self.client.post("/api/sources", files=[("files", ("cv.pdf", b"not a pdf", "application/pdf"))])
        self.assertError(response, 400, "invalid_source")

        six = [("files", (f"{i}.pdf", tiny_pdf("x"), "application/pdf")) for i in range(6)]
        self.assertError(self.client.post("/api/sources", files=six), 400, "invalid_request")

        big = b"%PDF" + b"0" * (api.MAX_SOURCE_BYTES + 1)
        response = self.client.post("/api/sources", files=[("files", ("big.pdf", big, "application/pdf"))])
        self.assertError(response, 413, "too_large")

    # -- jd

    def test_jd_scrape_failure_skips_llm(self) -> None:
        with patch.object(api, "fetch_page_text", side_effect=ScrapeError("Couldn't read a job description")):
            response = self.client.post("/api/jd", json={"url": "https://www.linkedin.com/jobs/view/1/"})
        self.assertError(response, 422, "scrape_failed")
        self.assertEqual(self.models, [])

    def test_jd_uses_server_key_by_default_and_user_key_when_sent(self) -> None:
        self.reply = "- Python\n- APIs"
        with patch.object(api, "fetch_page_text", return_value="Job page text " * 50):
            first = self.client.post("/api/jd", json={"url": "https://jobs.example/1"})
            second = self.client.post(
                "/api/jd", json={"url": "https://jobs.example/1"}, headers={"X-LLM-Key": "user-key"}
            )
        self.assertEqual(first.json(), {"jd": "- Python\n- APIs"})
        self.assertEqual(second.status_code, 200)
        self.assertEqual(self.models, [f"server:{api.default_provider_id()}", f"{api.default_provider_id()}:user-key"])

    # -- draft / score loop

    def test_draft_sends_sources_and_feedback(self) -> None:
        prompts = []
        self.reply = lambda prompt: prompts.append(prompt.to_messages()[1].content) or "Draft 2"
        response = self.client.post(
            "/api/draft",
            json={
                "jd": "Python role",
                "source_text": "[Source resume: cv.pdf]\nPython",
                "resume_text": "Draft 1",
                "feedback": ["Lead with Python"],
            },
        )
        self.assertEqual(response.json(), {"resume_text": "Draft 2"})
        self.assertIn("Lead with Python", prompts[0])
        self.assertIn("Draft 1", prompts[0])

    def test_score_returns_next_step(self) -> None:
        self.reply = json.dumps({"score": 8.0, "feedback": ["Add metrics"]})
        response = self.client.post(
            "/api/score", json={"jd": "Python role", "resume_text": "Draft", "score_history": [7.0]}
        )
        self.assertEqual(
            response.json(),
            {"score": 8.0, "feedback": ["Add metrics"], "score_history": [7.0, 8.0], "next": "revise", "stop_reason": None},
        )

        self.reply = json.dumps({"score": 9.6, "feedback": []})
        response = self.client.post("/api/score", json={"jd": "Python role", "resume_text": "Draft"})
        self.assertEqual(response.json()["next"], "finish")
        self.assertEqual(response.json()["stop_reason"], "reached the target score (9.5)")

    def test_score_refuses_runs_past_the_draft_limit(self) -> None:
        response = self.client.post(
            "/api/score", json={"jd": "Python role", "resume_text": "Draft", "score_history": [5, 6, 7, 8, 8.5]}
        )
        self.assertError(response, 400, "invalid_request")

    def test_unusable_model_output_is_llm_failed(self) -> None:
        self.reply = "not json"
        response = self.client.post("/api/score", json={"jd": "Python role", "resume_text": "Draft"})
        self.assertError(response, 502, "llm_failed")

    # -- keys and limits

    def test_rejected_user_key_is_reported_without_echoing_it(self) -> None:
        request = httpx.Request("POST", "https://api.llm7.io/v1/chat/completions")
        error = openai.AuthenticationError("bad key", response=httpx.Response(401, request=request), body=None)
        with (
            patch.object(api, "fetch_page_text", return_value="Job page text " * 50),
            patch.object(api.jd_extraction, "jd_extraction", side_effect=error),
        ):
            response = self.client.post(
                "/api/jd", json={"url": "https://jobs.example/1"}, headers={"X-LLM-Key": "secret-user-key"}
            )
        self.assertError(response, 401, "key_rejected")
        self.assertNotIn("secret-user-key", response.text)

    def test_provider_header_selects_provider(self) -> None:
        with patch.object(api, "fetch_page_text", return_value="Job page text " * 50):
            self.client.post("/api/jd", json={"url": "https://jobs.example/1"}, headers={"X-LLM-Provider": "llm7"})
            self.client.post(
                "/api/jd",
                json={"url": "https://jobs.example/1"},
                headers={"X-LLM-Provider": "gemini", "X-LLM-Key": "g-key"},
            )
            unknown = self.client.post("/api/jd", json={"url": "https://jobs.example/1"}, headers={"X-LLM-Provider": "nope"})
        self.assertEqual(self.models, ["server:llm7", "gemini:g-key"])
        self.assertError(unknown, 400, "invalid_request")

    def test_providers_lists_options_without_leaking_keys(self) -> None:
        with patch.dict(os.environ, {"LLM7_API_KEY": "server-secret"}):
            response = self.client.get("/api/providers")
        body = response.json()
        self.assertEqual({p["id"] for p in body["providers"]}, {"gemini", "llm7"})
        self.assertIn(body["default"], {"gemini", "llm7"})
        self.assertTrue(next(p for p in body["providers"] if p["id"] == "llm7")["shared_key"])
        self.assertNotIn("server-secret", response.text)

    def test_overloaded_provider_is_reported_by_name(self) -> None:
        request = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
        error = openai.InternalServerError("high demand", response=httpx.Response(503, request=request), body=None)
        with (
            patch.object(api, "fetch_page_text", return_value="Job page text " * 50),
            patch.object(api.jd_extraction, "jd_extraction", side_effect=error),
        ):
            response = self.client.post("/api/jd", json={"url": "https://jobs.example/1"}, headers={"X-LLM-Provider": "gemini"})
        self.assertError(response, 503, "llm_unavailable")
        self.assertIn("Gemini is overloaded", response.json()["error"]["message"])

    def test_missing_server_key_asks_for_own_key(self) -> None:
        with (
            patch.object(api, "default_model", side_effect=ValueError("LLM7_API_KEY is not configured")),
            patch.object(api, "fetch_page_text", return_value="Job page text " * 50),
        ):
            response = self.client.post("/api/jd", json={"url": "https://jobs.example/1"})
        self.assertError(response, 503, "key_missing")

    def test_oversized_input_is_too_large(self) -> None:
        response = self.client.post(
            "/api/latex", json={"jd": "x" * (api.MAX_JD_CHARS + 1), "resume_text": "Draft"}
        )
        self.assertError(response, 413, "too_large")

    # -- latex / compile / repair

    def test_compile_returns_pdf_and_uses_remote_backend_only(self) -> None:
        with patch.object(api, "compile_latex", return_value=CompileResult(b"%PDF-1.5", "")) as compile_mock:
            response = self.client.post("/api/compile", json={"latex": r"\documentclass{article}"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertEqual(response.content, b"%PDF-1.5")
        self.assertEqual(compile_mock.call_args.kwargs["backend"], "remote")

    def test_compile_failure_and_outage(self) -> None:
        with patch.object(api, "compile_latex", return_value=CompileResult(None, "! Undefined control sequence.")):
            response = self.client.post("/api/compile", json={"latex": "bad"})
        self.assertError(response, 422, "compile_failed")
        self.assertIn("Undefined control sequence", response.json()["error"]["log"])

        with patch.object(api, "compile_latex", side_effect=CompilerUnavailable("down")):
            response = self.client.post("/api/compile", json={"latex": "ok"})
        self.assertError(response, 503, "compiler_unavailable")

    def test_compile_is_rate_limited_per_ip(self) -> None:
        with patch.object(api, "compile_latex", return_value=CompileResult(b"%PDF", "")):
            statuses = [
                self.client.post("/api/compile", json={"latex": "x"}, headers={"x-real-ip": "1.2.3.4"}).status_code
                for _ in range(api.COMPILE_LIMIT + 1)
            ]
            other = self.client.post("/api/compile", json={"latex": "x"}, headers={"x-real-ip": "5.6.7.8"})
        self.assertEqual(statuses[:-1], [200] * api.COMPILE_LIMIT)
        self.assertEqual(statuses[-1], 429)
        self.assertEqual(other.status_code, 200)

    def test_repair_returns_fixed_latex(self) -> None:
        fixed = r"\documentclass{article}\begin{document}Fixed\end{document}"
        self.reply = f"```latex\n{fixed}\n```"
        response = self.client.post("/api/repair", json={"latex": "broken", "log": "! Too many }'s."})
        self.assertEqual(response.json(), {"latex": fixed})


if __name__ == "__main__":
    unittest.main()
