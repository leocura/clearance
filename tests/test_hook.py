"""Unit tests for hook/clearance_hook.py."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from hook import clearance_hook as ch


class TestStage1Filters(unittest.TestCase):
    def test_paths_match_stage1(self) -> None:
        path_prompts = [
            "Read plan.md first and implement Phase 2",
            "Check /home/leocura/app.py for bugs",
            'Update "src/app.py" and (daemon/server.py) or trainer/train.py.',
            "Refactor src/api/auth to use JWT",
            "Edit ~/config/settings.json",
            "Run ./scripts/retrain.sh now",
            "Fix schema.sql, cargo.toml, main.rs, lib.c, server.go, and app.ts",
            "Update config.yaml now",
        ]
        for prompt in path_prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(ch.is_stage1_skip(prompt), f"Expected skip for: {prompt}")

    def test_document_extensions_do_not_match_stage1(self) -> None:
        doc_prompts = [
            "analisa matricula_45123.pdf",
            "revisa esse contrato.docx e aponta os riscos",
            "extrai as colunas da planilha.xlsx",
            "confere os valores em dados.csv",
            "leia a minuta.doc anexa",
            "resume relatorio.xls para a diretoria",
            "analisa docs/matricula_45123.pdf",
            "revisa ./anexos/contrato.docx",
            "confere /tmp/docs/LAUDO.PDF.",
            "extrai docs/2026/balanco.xlsx",
        ]
        for prompt in doc_prompts:
            with self.subTest(prompt=prompt):
                self.assertFalse(ch.is_stage1_skip(prompt), f"Unexpected skip for: {prompt}")

    def test_non_paths_do_not_match_stage1(self) -> None:
        non_path_prompts = [
            "Build an admin panel",
            "Build a read/write cache for sessions",
            "Add dark mode to the app",
            "cria um worker que le direto da fila",
        ]
        for prompt in non_path_prompts:
            with self.subTest(prompt=prompt):
                self.assertFalse(ch.is_stage1_skip(prompt), f"Unexpected skip for: {prompt}")

    def test_ptbr_and_english_opt_outs_match_stage1(self) -> None:
        opt_out_prompts = [
            "just build the admin panel",
            "skip grill and implement auth",
            "só faz esse endpoint logo",
            "so faz a migracao agora",
            "sem perguntas, cria o painel",
            "vai direto pro codigo",
            "pula o grill e gera a tabela",
            "pode fazer direto esse parecer",
            "não pergunta nada e implementa",
            "nao pergunta e resolve",
        ]
        for prompt in opt_out_prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(ch.is_stage1_skip(prompt), f"Expected opt-out skip: {prompt}")

    def test_questions_match_stage1(self) -> None:
        for prompt in (
            "How does auth work here?",
            "Why did this test fail?",
            "Explain the daemon architecture",
            "What does retrain.sh do?",
        ):
            with self.subTest(prompt=prompt):
                self.assertTrue(ch.is_stage1_skip(prompt))


class TestTemplateRouting(unittest.TestCase):
    def test_all_type_and_lang_combinations(self) -> None:
        code_eng = ch.build_grill_message("code", "eng")
        self.assertIn("architecture/stack", code_eng)
        self.assertIn("acceptance criteria", code_eng)
        self.assertIn("English", code_eng)

        code_por = ch.build_grill_message("code", "por")
        self.assertIn("arquitetura/stack", code_por)
        self.assertIn("critérios de aceite", code_por)
        self.assertIn("pt-BR", code_por)

        doc_eng = ch.build_grill_message("doc", "eng")
        self.assertIn("output format", doc_eng)
        self.assertIn("OCR", doc_eng)
        self.assertIn("English", doc_eng)

        doc_por = ch.build_grill_message("doc", "por")
        self.assertIn("formato de saída", doc_por)
        self.assertIn("OCR", doc_por)
        self.assertIn("pt-BR", doc_por)

        legal_eng = ch.build_grill_message("legal", "eng")
        self.assertIn("represented party", legal_eng)
        self.assertIn("deadlines/jurisdiction", legal_eng)
        self.assertIn("English", legal_eng)

        legal_por = ch.build_grill_message("legal", "por")
        self.assertIn("parte representada", legal_por)
        self.assertIn("prazos/jurisdição", legal_por)
        self.assertIn("pt-BR", legal_por)

    def test_fallback_when_axis_missing(self) -> None:
        fallback = ch.build_grill_message(None, None)
        self.assertIn("architecture/stack", fallback)
        self.assertIn("same language", fallback)


class TestHookFlow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.env_patch = mock.patch.dict(
            os.environ,
            {
                "XDG_RUNTIME_DIR": str(self.tmp_path / "runtime"),
                "CLEARANCE_STATE_DIR": str(self.tmp_path / "state"),
                "CLEARANCE_SOCKET_PATH": str(self.tmp_path / "missing.sock"),
            },
        )
        self.env_patch.start()

    def tearDown(self) -> None:
        self.env_patch.stop()
        self.tmp.cleanup()

    def _payload(
        self,
        text: str,
        conv_id: str = "conv-1",
        cwd: str | Path | None = None,
        workspace_paths: list[str] | None = None,
    ) -> str:
        data: dict[str, object] = {
            "invocationNum": 0,
            "lastUserInput": text,
            "conversationId": conv_id,
        }
        if cwd is not None:
            data["cwd"] = str(cwd)
        if workspace_paths is not None:
            data["workspacePaths"] = workspace_paths
        return json.dumps(data)

    def _daemon_result(
        self,
        *,
        prob: float,
        trigger: bool,
        threshold: float | None = 0.8,
        lang: str | None = "eng",
        lang_prob: float | None = 0.99,
        ptype: str | None = "code",
        type_prob: float | None = 0.95,
    ) -> dict[str, object]:
        return {
            "prob": prob,
            "trigger": trigger,
            "threshold": threshold,
            "lang": lang,
            "lang_prob": lang_prob,
            "type": ptype,
            "type_prob": type_prob,
        }

    def test_daemon_unavailable_does_not_mark_seen(self) -> None:
        out = ch.run_hook(self._payload("build an admin panel"))
        self.assertEqual(out, {})
        self.assertFalse(ch.has_seen_conversation("conv-1"))

    def test_not_triggered_does_not_mark_seen_and_logs_multiaxis_utf8(self) -> None:
        mocked = self._daemon_result(
            prob=0.25,
            trigger=False,
            threshold=0.8,
            lang="por",
            lang_prob=0.994,
            ptype="doc",
            type_prob=0.881,
        )
        with mock.patch.object(ch, "query_daemon", return_value=mocked):
            out = ch.run_hook(self._payload("implementação clara sem ambiguidade"))
        self.assertEqual(out, {})
        self.assertFalse(ch.has_seen_conversation("conv-1"))

        decisions = (self.tmp_path / "state" / "decisions.jsonl").read_text(encoding="utf-8")
        self.assertIn("implementação clara", decisions)
        rec = json.loads(decisions.strip())
        self.assertEqual(rec["conversation_id"], "conv-1")
        self.assertEqual(rec["threshold"], 0.8)
        self.assertEqual(rec["lang"], "por")
        self.assertEqual(rec["lang_prob"], 0.994)
        self.assertEqual(rec["type"], "doc")
        self.assertEqual(rec["type_prob"], 0.881)
        self.assertFalse(rec["triggered"])

    def test_triggered_routes_domain_template_marks_seen_and_blocks_next_turn(self) -> None:
        legal_mock = self._daemon_result(
            prob=0.92,
            trigger=True,
            threshold=0.8,
            lang="por",
            lang_prob=0.998,
            ptype="legal",
            type_prob=0.912,
        )
        with mock.patch.object(ch, "query_daemon", return_value=legal_mock):
            out1 = ch.run_hook(self._payload("analisa matricula_45123.pdf", conv_id="conv-legal"))
        self.assertIn("injectSteps", out1)
        msg = out1["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("parte representada", msg)
        self.assertIn("pt-BR", msg)
        self.assertTrue(ch.has_seen_conversation("conv-legal"))

        with mock.patch.object(ch, "query_daemon", side_effect=AssertionError("should not query")):
            out2 = ch.run_hook(self._payload("build another app", conv_id="conv-legal"))
        self.assertEqual(out2, {})

        decisions = (self.tmp_path / "state" / "decisions.jsonl").read_text(encoding="utf-8")
        rec = json.loads(decisions.strip())
        self.assertEqual(rec["lang"], "por")
        self.assertEqual(rec["type"], "legal")
        self.assertTrue(rec["triggered"])

    def test_triggered_routes_doc_por_and_code_eng(self) -> None:
        doc_mock = self._daemon_result(
            prob=0.90, trigger=True, threshold=0.8, lang="por", lang_prob=0.99, ptype="doc", type_prob=0.85
        )
        with mock.patch.object(ch, "query_daemon", return_value=doc_mock):
            out_doc = ch.run_hook(self._payload("extrai dados das atas", conv_id="conv-doc"))
        doc_msg = out_doc["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("formato de saída", doc_msg)
        self.assertIn("pt-BR", doc_msg)

        code_mock = self._daemon_result(
            prob=0.95, trigger=True, threshold=0.8, lang="eng", lang_prob=0.99, ptype="code", type_prob=0.97
        )
        with mock.patch.object(ch, "query_daemon", return_value=code_mock):
            out_code = ch.run_hook(self._payload("build an admin panel", conv_id="conv-code"))
        code_msg = out_code["injectSteps"][0]["systemMessage"]["systemMessage"]
        self.assertIn("architecture/stack", code_msg)
        self.assertIn("English", code_msg)

    def test_decisions_log_rotation(self) -> None:
        decisions_path = ch.get_decisions_path()
        decisions_path.parent.mkdir(parents=True, exist_ok=True)
        decisions_path.write_bytes(b"x" * ch.MAX_DECISIONS_BYTES)

        ch.log_decision(
            "hello",
            0.5,
            False,
            conversation_id="c1",
            threshold=0.8,
            lang="eng",
            lang_prob=0.99,
            prompt_type="code",
            type_prob=0.95,
        )
        self.assertTrue(decisions_path.with_name("decisions.jsonl.1").exists())
        self.assertLess(decisions_path.stat().st_size, 1024)

    def test_stale_seen_markers_are_pruned(self) -> None:
        stale = ch.marker_path_for("old-conv")
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.touch()
        old_ts = 1_000_000_000
        os.utime(stale, (old_ts, old_ts))

        ch.mark_conversation_seen("fresh-conv")
        self.assertFalse(stale.exists())
        self.assertTrue(ch.marker_path_for("fresh-conv").exists())

    def test_query_daemon_over_unix_socket_multiaxis_and_v1_fallback(self) -> None:
        responses = [
            b'{"prob": 0.91, "trigger": true, "threshold": 0.8, "lang": "por", "lang_prob": 0.996, "type": "legal", "type_prob": 0.918, "latency_ms": 14.2}\n',
            b'{"prob": 0.42, "trigger": false, "threshold": 0.75}\n',
        ]
        sock_path = self.tmp_path / "test.sock"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(2)

        def _serve_two() -> None:
            for payload in responses:
                conn, _ = srv.accept()
                with conn:
                    conn.recv(4096)
                    conn.sendall(payload)

        t = threading.Thread(target=_serve_two, daemon=True)
        t.start()
        try:
            with mock.patch.dict(os.environ, {"CLEARANCE_SOCKET_PATH": str(sock_path)}):
                res1 = ch.query_daemon("analisa essa matricula", timeout_s=1.0)
                res2 = ch.query_daemon("build an app", timeout_s=1.0)
            self.assertEqual(
                res1,
                {
                    "prob": 0.91,
                    "trigger": True,
                    "threshold": 0.8,
                    "lang": "por",
                    "lang_prob": 0.996,
                    "type": "legal",
                    "type_prob": 0.918,
                },
            )
            self.assertEqual(
                res2,
                {
                    "prob": 0.42,
                    "trigger": False,
                    "threshold": 0.75,
                    "lang": None,
                    "lang_prob": None,
                    "type": None,
                    "type_prob": None,
                },
            )
        finally:
            t.join(timeout=1.0)
            srv.close()

    def test_active_plan_continuation_prompts_bypass_daemon(self) -> None:
        ws = self.tmp_path / "active-ws"
        ws.mkdir()
        (ws / "plan.md").write_text(
            "# Plan\n## Phase 1\n- [x] Done\n## Phase 2\n- [ ] Next\n",
            encoding="utf-8",
        )
        prompts = [
            "continue",
            "please continue",
            "next phase",
            "implement phase 2",
            "resume plan",
            "faz a próxima fase",
            "continua o plano",
            "executa a fase 1",
            "pode continuar",
            "vamos para a próxima fase",
        ]
        for idx, prompt in enumerate(prompts):
            with self.subTest(prompt=prompt):
                with mock.patch.object(
                    ch, "query_daemon", side_effect=AssertionError("daemon must not be queried")
                ):
                    out = ch.run_hook(
                        self._payload(prompt, conv_id=f"conv-plan-{idx}", cwd=ws)
                    )
                self.assertEqual(out, {})
                self.assertFalse(ch.has_seen_conversation(f"conv-plan-{idx}"))

        # Also verify workspacePaths fallback when cwd is empty
        with mock.patch.object(
            ch, "query_daemon", side_effect=AssertionError("daemon must not be queried")
        ):
            out_ws = ch.run_hook(
                self._payload(
                    "faz a próxima fase",
                    conv_id="conv-plan-ws",
                    cwd="",
                    workspace_paths=[str(ws)],
                )
            )
        self.assertEqual(out_ws, {})

    def test_active_plan_unrelated_vague_prompt_still_queries_daemon(self) -> None:
        ws = self.tmp_path / "active-vague-ws"
        ws.mkdir()
        (ws / "plan.md").write_text("# Plan\n## Phase 1\n- [ ] Todo\n", encoding="utf-8")
        vague_mock = self._daemon_result(
            prob=0.94, trigger=True, threshold=0.8, lang="eng", lang_prob=0.99, ptype="code", type_prob=0.96
        )
        for idx, prompt in enumerate(
            (
                "build a billing dashboard",
                "create a subscription plan selector",
                "cria um plano de assinatura",
            )
        ):
            with self.subTest(prompt=prompt):
                with mock.patch.object(ch, "query_daemon", return_value=vague_mock) as mocked_q:
                    out = ch.run_hook(
                        self._payload(prompt, conv_id=f"conv-unrelated-{idx}", cwd=ws)
                    )
                mocked_q.assert_called_once_with(prompt, timeout_s=0.5)
                self.assertIn("injectSteps", out)

    def test_completed_plan_does_not_bypass_continuation_prompts(self) -> None:
        ws = self.tmp_path / "done-ws"
        ws.mkdir()
        (ws / "plan.md").write_text("# Plan\n## Phase 1\n- [x] Done\n", encoding="utf-8")
        mocked = self._daemon_result(
            prob=0.91, trigger=True, threshold=0.8, lang="eng", lang_prob=0.98, ptype="code", type_prob=0.94
        )
        for idx, prompt in enumerate(("next phase", "implement phase 2", "continua o plano")):
            with self.subTest(prompt=prompt):
                with mock.patch.object(ch, "query_daemon", return_value=mocked) as mocked_q:
                    out = ch.run_hook(
                        self._payload(prompt, conv_id=f"conv-done-{idx}", cwd=ws)
                    )
                mocked_q.assert_called_once_with(prompt, timeout_s=0.5)
                self.assertIn("injectSteps", out)

    def test_module_disable_toggles_return_empty_dict(self) -> None:
        payload = self._payload("build a billing dashboard", conv_id="conv-disabled")
        for env_patch in (
            {"CLEARANCE_GRILL": "0"},
            {"CLEARANCE_GRILL": "false"},
            {"CLEARANCE_GRILL": "off"},
            {"CLEARANCE_DISABLE_MODULES": "grill"},
            {"CLEARANCE_DISABLE_MODULES": "staged_plan, grill"},
        ):
            with self.subTest(env=env_patch):
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    with mock.patch.object(
                        ch, "query_daemon", side_effect=AssertionError("should not query when disabled")
                    ):
                        self.assertEqual(ch.run_hook(payload), {})

        vague_mock = self._daemon_result(prob=0.95, trigger=True)
        with mock.patch.dict(os.environ, {"CLEARANCE_GRILL": "1"}, clear=False):
            with mock.patch.object(ch, "query_daemon", return_value=vague_mock):
                out = ch.run_hook(payload)
                self.assertIn("injectSteps", out)

    def test_direct_executable_invocation_from_unrelated_cwd_respects_active_plan(self) -> None:
        script = Path(ch.__file__).resolve()
        ws = self.tmp_path / "exec-ws"
        ws.mkdir()
        (ws / "plan.md").write_text("# Exec\n## Phase 1\n- [ ] Todo\n", encoding="utf-8")
        proc = subprocess.run(
            [str(script)],
            input=self._payload("next phase", conv_id="conv-exec", cwd=ws),
            text=True,
            capture_output=True,
            cwd=tempfile.gettempdir(),
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), {})


if __name__ == "__main__":
    unittest.main()
