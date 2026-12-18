"""Offline regression suite. All provider boundaries are fakes; env files are forbidden."""
import atexit
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


def forbid_environment_files(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        if Path(os.fsdecode(args[0])).name.startswith(".env"):
            raise AssertionError("Tests must not read environment files")


sys.addaudithook(forbid_environment_files)
temporary = tempfile.TemporaryDirectory()
atexit.register(temporary.cleanup)
process_environment = patch.dict(os.environ, {
    "APP_ENV": "test",
    "AUDIT_DB_PATH": str(Path(temporary.name) / "audit.db"),
    "UPLOAD_DIR": str(Path(temporary.name) / "uploads"),
    "RAG_SERVICE_SECRET": "test-service-key",
    "ADMIN_API_KEY": "test-admin-key",
}, clear=True)
process_environment.start()
atexit.register(process_environment.stop)

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from sqlalchemy import create_engine, func, select

from app.api import routes, security
from app.core import config
from app.core.config import Settings, get_settings
from app.core.errors import ServiceSetupError
from app.main import app
from app.rag import vectorstore, workflow
from app.rag.state import EvidenceGrade, RewrittenQuery, RouteDecision
from app.services import audit
from scripts.migrate_audit import migrate_audit

HEADERS = {"X-Service-Key": "test-service-key"}
ADMIN_HEADERS = {**HEADERS, "X-Admin-Key": "test-admin-key"}
DOC = Document(page_content="Employees submit tax project reviews to their manager.", metadata={
    "source": "company-handbook.txt", "document_id": "doc-123", "page": 0,
})


class ScriptedModel:
    def __init__(self, *, route="kb", grades=None):
        self.route = route
        self.grades = iter(grades or ["good"])
        self.prompts = []

    def with_structured_output(self, schema, **kwargs):
        def invoke(messages):
            self.prompts.extend(m.content for m in messages)
            if schema is RouteDecision:
                return RouteDecision(route=self.route)
            if schema is EvidenceGrade:
                return EvidenceGrade(grade=next(self.grades))
            if schema is RewrittenQuery:
                return RewrittenQuery(rewritten_query="company tax project review process")
            raise AssertionError("Unexpected structured output schema")
        return SimpleNamespace(invoke=invoke)

    def invoke(self, messages):
        self.prompts.extend(m.content for m in messages)
        return AIMessage(content="Submit the review to your manager. [company-handbook.txt]")


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.settings = get_settings().model_copy(update={"max_retries": 2, "allow_web_search": False})
        for module in (workflow, vectorstore, routes, audit):
            self.stack.enter_context(patch.object(module, "get_settings", return_value=self.settings))
        self.model = ScriptedModel()
        self.model_patch = self.stack.enter_context(patch.object(workflow, "llm", return_value=self.model))
        self.retriever = MagicMock()
        self.retriever.invoke.return_value = [DOC]
        self.stack.enter_context(patch.object(workflow, "get_retriever", return_value=self.retriever))
        self.client = self.stack.enter_context(TestClient(app))

    def test_health_get_and_legacy_post(self):
        for method, path in (("get", "/api/health"), ("post", "/api/health"), ("get", "/api/v1/health")):
            self.assertEqual(getattr(self.client, method)(path).status_code, 200)

    def test_chat_requires_service_key_and_rejects_blank_question(self):
        self.assertEqual(self.client.post("/api/chat", json={"question": "hello"}).status_code, 401)
        self.assertEqual(self.client.post("/api/chat/stream", json={"question": "hello"}).status_code, 401)
        self.assertEqual(self.client.post("/api/chat", headers=HEADERS, json={"question": "  "}).status_code, 422)
        self.assertEqual(self.client.post("/api/chat", headers=HEADERS, json={"question": "hello", "namespace": "production"}).status_code, 422)
        self.assertEqual(self.client.post("/api/ingest", headers=HEADERS, files={"file": ("x.txt", b"text")}).status_code, 403)

    def test_client_header_cannot_replace_missing_server_secret(self):
        settings = self.settings.model_copy(update={"rag_service_secret": ""})
        with patch.object(security, "get_settings", return_value=settings):
            result = self.client.post("/api/v1/chat", headers=HEADERS, json={"question": "Company policy?"})
        self.assertEqual(result.status_code, 503)
        self.assertIn("RAG_SERVICE_SECRET", result.json()["error"]["message"])
        self.retriever.invoke.assert_not_called()

    def test_private_kb_chat_and_citation_and_audit(self):
        result = self.client.post("/api/chat", headers=HEADERS, json={"question": "How do we review a tax project?"})
        self.assertEqual(result.status_code, 200, result.text)
        body = result.json()
        self.assertEqual(body["source_used"], "private_kb")
        self.assertEqual(body["citations"][0]["page"], 1)
        self.assertEqual(body["citations"][0]["document_id"], "doc-123")
        self.assertNotIn(body["answer"], " ".join(body["trace"]))
        self.assertIn("tax and accounting", " ".join(self.model.prompts))
        with audit.get_engine().connect() as connection:
            row = connection.execute(select(audit.query_audit).where(
                audit.query_audit.c.request_id == body["request_id"],
            )).mappings().one()
            self.assertEqual(row["question"], "")
            self.assertEqual(row["trace_json"], body["trace"])

    def test_direct_branch_does_not_retrieve(self):
        self.model.route = "direct"
        result = workflow.ask_question("Hello there")
        self.assertEqual(result["source_used"], "direct")
        self.retriever.invoke.assert_not_called()

    def test_web_fallback_branch(self):
        self.settings.allow_web_search = True
        self.model.grades = iter(["weak", "good"])
        search = MagicMock()
        search.invoke.return_value = {"results": [{
            "title": "Public guidance", "url": "https://example.com/guidance", "content": "Public information",
        }]}
        with patch.object(workflow, "web_search", return_value=search):
            result = workflow.ask_question("What public guidance is available?")
        self.assertEqual(result["source_used"], "web_search")
        self.assertEqual(result["citations"][0]["type"], "web")

    def test_rewrite_then_private_success(self):
        self.model.grades = iter(["weak", "good"])
        result = workflow.ask_question("How do I get a review?")
        self.assertEqual(result["source_used"], "private_kb")
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(self.retriever.invoke.call_args.args[0], "company tax project review process")

    def test_retry_limit_without_external_search(self):
        self.retriever.invoke.return_value = []
        with patch.object(workflow, "web_search") as search:
            result = workflow.ask_question("Missing company process")
        self.assertEqual(result["source_used"], "insufficient_evidence")
        self.assertEqual(result["retry_count"], 2)
        self.assertEqual(result["citations"], [])
        search.assert_not_called()

    def test_retry_limit_after_weak_web(self):
        self.settings.allow_web_search = True
        self.settings.max_retries = 1
        self.model.grades = iter(["weak"] * 4)
        search = MagicMock()
        search.invoke.return_value = {"results": [{"title": "Weak", "url": "https://example.com", "content": "unrelated"}]}
        with patch.object(workflow, "web_search", return_value=search):
            result = workflow.ask_question("Missing process")
        self.assertEqual(result["source_used"], "insufficient_evidence")
        self.assertEqual(search.invoke.call_count, 2)
        self.assertEqual(result["citations"], [])

    def test_provider_error_is_redacted(self):
        self.retriever.invoke.side_effect = RuntimeError("secret-provider-key")
        result = self.client.post("/api/chat", headers=HEADERS, json={"question": "Company policy?"})
        self.assertEqual(result.status_code, 502)
        self.assertNotIn("secret-provider-key", result.text)

    def test_audit_failure_does_not_discard_answer(self):
        with patch.object(routes, "write_audit", side_effect=RuntimeError("private-db-url")):
            result = self.client.post("/api/chat", headers=HEADERS, json={"question": "Company policy?"})
        self.assertEqual(result.status_code, 200)
        self.assertNotIn("private-db-url", result.text)

    def test_stream_executes_graph_and_finishes_once(self):
        result = self.client.post("/api/v1/chat/stream", headers=HEADERS, json={"question": "Company tax review?"})
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.headers["content-type"].startswith("text/event-stream"))
        events = parse_events(result.text)
        self.assertEqual(events[0][0], "run.started")
        self.assertEqual(events[-1][0], "run.completed")
        self.assertEqual(sum(name == "run.completed" for name, _ in events), 1)
        self.assertTrue(any(name == "node.completed" for name, _ in events))
        self.assertEqual([event["sequence"] for _, event in events], list(range(1, len(events) + 1)))
        self.assertNotIn(DOC.page_content, result.text)
        self.assertEqual(events[-1][1]["source_used"], "private_kb")

    def test_stream_failure_is_terminal_and_redacted(self):
        self.retriever.invoke.side_effect = RuntimeError("private-provider-detail")
        result = self.client.post("/api/chat/stream", headers=HEADERS, json={"question": "Company policy?"})
        events = parse_events(result.text)
        self.assertEqual(events[-1][0], "run.failed")
        self.assertNotIn("private-provider-detail", result.text)
        self.assertFalse(any(name == "run.completed" for name, _ in events))

    def test_stream_and_json_timeout(self):
        self.settings.chat_timeout_seconds = 0.01

        async def slow_answer(question):
            await asyncio.sleep(1)

        async def slow_stream(question):
            await asyncio.sleep(1)
            yield "result", {}

        with patch.object(routes, "ask_question_async", slow_answer):
            result = self.client.post("/api/chat", headers=HEADERS, json={"question": "Company policy?"})
            self.assertEqual(result.status_code, 504)
        with patch.object(routes, "stream_question", slow_stream):
            result = self.client.post("/api/chat/stream", headers=HEADERS, json={"question": "Company policy?"})
            self.assertEqual(parse_events(result.text)[-1][1]["code"], "CHAT_TIMEOUT")

    def test_upload_returns_stable_ids_and_removes_temp_files(self):
        store = MagicMock()
        store.add_documents.side_effect = lambda docs, ids: ids
        with patch.object(vectorstore, "get_vector_store", return_value=store):
            first = self.client.post("/api/ingest", headers=ADMIN_HEADERS, files={"file": ("policy.txt", b"Company tax review policy.")})
            second = self.client.post("/api/ingest", headers=ADMIN_HEADERS, files={"file": ("policy.txt", b"Company tax review policy.")})
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["document_ids"], second.json()["document_ids"])
        self.assertTrue(first.json()["document_ids"])
        self.assertEqual(list(Path(self.settings.upload_dir).iterdir()), [])

    def test_upload_limits_and_empty_files(self):
        self.settings.max_upload_bytes = 4
        for filename, content, expected in (("x.exe", b"x", 400), ("x.txt", b"", 422), ("x.txt", b"12345", 413), ("x.txt", b"   ", 422)):
            result = self.client.post("/api/ingest", headers=ADMIN_HEADERS, files={"file": (filename, content)})
            self.assertEqual(result.status_code, expected, result.text)
        self.assertEqual(list(Path(self.settings.upload_dir).iterdir()), [])

    def test_pinecone_dimension_mismatch_never_deletes(self):
        self.settings.pinecone_api_key = "fake-key"
        self.settings.pinecone_index_name = "test-index"
        client = MagicMock()
        client.list_indexes.return_value.names.return_value = ["test-index"]
        client.describe_index.return_value = {"dimension": 1536, "status": {"ready": True}}
        with patch.object(vectorstore, "Pinecone", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "dimension mismatch"):
                vectorstore.ensure_pinecone_index_exists()
        client.delete_index.assert_not_called()
        client.create_index.assert_not_called()

    def test_missing_index_is_not_implicitly_created(self):
        self.settings.pinecone_api_key = "fake-key"
        self.settings.pinecone_index_name = "test-index"
        client = MagicMock()
        client.list_indexes.return_value.names.return_value = []
        with patch.object(vectorstore, "Pinecone", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "provision"):
                vectorstore.ensure_pinecone_index_exists()
        client.create_index.assert_not_called()

    def test_missing_index_is_identified_during_chat_and_ingestion(self):
        self.settings.pinecone_api_key = "synthetic-key"
        self.settings.pinecone_index_name = "test-index"
        client = MagicMock()
        client.list_indexes.return_value.names.return_value = []
        self.retriever.invoke.side_effect = lambda question: vectorstore.ensure_pinecone_index_exists()
        with patch.object(vectorstore, "Pinecone", return_value=client), patch.object(vectorstore, "_vector_store", None):
            result = self.client.post("/api/v1/chat", headers=HEADERS, json={"question": "Company policy?"})
            self.assertEqual(result.status_code, 503)
            self.assertEqual(result.json()["error"]["code"], "PINECONE_INDEX_MISSING")
            result = self.client.post("/api/v1/chat/stream", headers=HEADERS, json={"question": "Company policy?"})
            self.assertEqual(parse_events(result.text)[-1][1]["code"], "PINECONE_INDEX_MISSING")
            result = self.client.post("/api/v1/ingest", headers=ADMIN_HEADERS, files={"file": ("policy.txt", b"Company policy.")})
            self.assertEqual(result.status_code, 503)
            self.assertEqual(result.json()["error"]["code"], "PINECONE_INDEX_MISSING")
            self.assertIn("scripts.provision_index", result.json()["error"]["message"])
        client.create_index.assert_not_called()
        client.delete_index.assert_not_called()

    def test_namespace_changes_vector_ids(self):
        store = MagicMock()
        store.add_documents.side_effect = lambda docs, ids: ids
        with patch.object(vectorstore, "get_vector_store", return_value=store):
            first = vectorstore.add_documents_to_vector_store([DOC])
            self.settings.pinecone_namespace = "different-environment"
            second = vectorstore.add_documents_to_vector_store([DOC])
        self.assertNotEqual(first, second)

    def test_chunk_ids_do_not_depend_on_batch_order(self):
        other = Document(page_content="Another policy", metadata={"source": "other.txt", "start_index": 0})
        store = MagicMock()
        store.add_documents.side_effect = lambda docs, ids: ids
        with patch.object(vectorstore, "get_vector_store", return_value=store):
            first = vectorstore.add_documents_to_vector_store([DOC, other])
            second = vectorstore.add_documents_to_vector_store([other, DOC])
        self.assertEqual(first, list(reversed(second)))


def parse_events(text):
    result = []
    for block in text.split("\n\n"):
        if block.startswith(":") or not block.strip():
            continue
        parts = dict(line.split(": ", 1) for line in block.splitlines())
        result.append((parts["event"], json.loads(parts["data"])))
    return result


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        # Exercise the real first graph node with deliberately absent Groq settings.
        self.settings = Settings(_env_file=None)
        self.stack.enter_context(patch.object(workflow, "get_settings", return_value=self.settings))
        self.stack.enter_context(patch.object(workflow, "_llm", None))
        self.groq = self.stack.enter_context(patch.object(workflow, "ChatGroq"))
        self.client = self.stack.enter_context(TestClient(app))

    def test_groq_key_name_from_readme_is_supported(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "synthetic-standard-key"}):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.groq_dev_api_key, "synthetic-standard-key")
        with patch.dict(os.environ, {
            "GROQ_API_KEY": "synthetic-standard-key", "GROQ_DEV_API_KEY": "synthetic-legacy-key",
        }):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.groq_dev_api_key, "synthetic-legacy-key")
        self.assertEqual(Settings(_env_file=None, groq_dev_api_key="synthetic-explicit-key").groq_dev_api_key, "synthetic-explicit-key")

    def test_missing_groq_setup_is_identified_in_json(self):
        with self.assertLogs(routes.logger, level="WARNING") as captured:
            result = self.client.post("/api/v1/chat", headers=HEADERS, json={"question": "Hello there"})
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.json()["error"]["code"], "GROQ_NOT_CONFIGURED")
        self.assertIn("GROQ_MODEL", result.json()["error"]["message"])
        self.assertIn("GROQ_NOT_CONFIGURED", " ".join(captured.output))
        self.assertIn("workflow.py", " ".join(captured.output))
        self.groq.assert_not_called()

    def test_missing_groq_setup_is_identified_in_stream(self):
        result = self.client.post("/api/v1/chat/stream", headers=HEADERS, json={"question": "Hello there"})
        self.assertEqual(result.status_code, 200)
        events = parse_events(result.text)
        self.assertEqual([name for name, _ in events], ["run.started", "run.failed"])
        self.assertEqual(events[-1][1]["code"], "GROQ_NOT_CONFIGURED")
        self.assertIn("GROQ_MODEL", events[-1][1]["message"])
        self.groq.assert_not_called()

    def test_unknown_provider_error_stays_private_in_logs_and_response(self):
        self.settings.groq_dev_api_key = "synthetic-private-key"
        self.settings.groq_model = "synthetic-model"
        self.groq.side_effect = RuntimeError("provider detail synthetic-private-key")
        for path in ("/api/v1/chat", "/api/v1/chat/stream"):
            with self.subTest(path=path), self.assertLogs(routes.logger, level="WARNING") as captured:
                result = self.client.post(path, headers=HEADERS, json={"question": "Hello there"})
            self.assertIn("CHAT_FAILED", result.text)
            self.assertNotIn("synthetic-private-key", result.text + " ".join(captured.output))
            self.assertIn("workflow.py", " ".join(captured.output))


class StreamFilteringTests(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_closes_running_generator(self):
        closed = []

        async def slow_stream(question):
            try:
                await asyncio.sleep(10)
                yield "result", {}
            finally:
                closed.append(True)

        class Disconnected:
            async def is_disconnected(self):
                return True

        settings = get_settings().model_copy(update={"stream_heartbeat_seconds": 0.001})
        with patch.object(routes, "stream_question", slow_stream), patch.object(routes, "get_settings", return_value=settings):
            response = await routes.chat_stream(routes.QuestionRequest(question="Hello"), Disconnected())
            events = [event async for event in response.body_iterator]
        self.assertEqual(len(events), 1)
        self.assertTrue(closed)

    async def test_heartbeat_precedes_result_for_slow_run(self):
        async def slow_stream(question):
            await asyncio.sleep(0.015)
            yield "result", {**workflow.initial_state(question), "answer": "Hello", "source_used": "direct"}

        class Connected:
            async def is_disconnected(self):
                return False

        settings = get_settings().model_copy(update={"stream_heartbeat_seconds": 0.001})
        with patch.object(routes, "stream_question", slow_stream), patch.object(routes, "get_settings", return_value=settings), patch.object(routes, "audit_result"):
            response = await routes.chat_stream(routes.QuestionRequest(question="Hello"), Connected())
            events = [event async for event in response.body_iterator]
        self.assertTrue(any(event.startswith(": keepalive") for event in events))
        self.assertIn("run.completed", events[-1])

    async def test_real_graph_streams_final_model_tokens(self):
        class StreamingModel(FakeListChatModel):
            def with_structured_output(self, schema, **kwargs):
                return RunnableLambda(lambda messages: RouteDecision(route="direct"))

        with patch.object(workflow, "llm", return_value=StreamingModel(responses=["Hello"])):
            events = [event async for event in workflow.stream_question("Hi there")]
        self.assertEqual("".join(data["text"] for name, data in events if name == "answer.delta"), "Hello")
        self.assertEqual(events[-1][1]["answer"], "Hello")

    async def test_only_answer_node_tokens_are_exposed(self):
        state = workflow.initial_state("hello")

        async def stream(*args, **kwargs):
            yield "messages", (AIMessage(content="private grading text"), {"langgraph_node": "grade_kb"})
            yield "messages", (AIMessage(content="Hello"), {"langgraph_node": "direct_answer"})
            yield "updates", {"direct_answer": {
                "answer": "Hello", "source_used": "direct", "trace": ["General response"],
            }}

        with patch.object(workflow.agent_workflow_graph, "astream", stream):
            events = [event async for event in workflow.stream_question(state["question"])]
        deltas = [data["text"] for name, data in events if name == "answer.delta"]
        self.assertEqual(deltas, ["Hello"])
        self.assertEqual(events[-1][0], "result")


class StorageTests(unittest.TestCase):
    def test_local_env_loading_is_configured_but_disabled_in_tests(self):
        self.assertEqual(Settings.model_config["env_file"], str(config.BASE_DIR / ".env"))
        # Inspect constructor arguments without opening any environment file.
        for environment, expected_kwargs in (("development", {}), ("test", {"_env_file": None})):
            with patch.dict(os.environ, {"APP_ENV": environment}), patch.object(config, "Settings") as constructor:
                get_settings.__wrapped__()
                constructor.assert_called_once_with(**expected_kwargs)

    def test_settings_defaults_preserve_web_fallback_and_retry_budget(self):
        settings = Settings(_env_file=None)
        self.assertTrue(settings.allow_web_search)
        self.assertEqual(settings.max_retries, 3)
        self.assertEqual(Settings(_env_file=None).pinecone_namespace, "company-knowledge-test")
        with self.assertRaises(ValueError):
            Settings(_env_file=None, app_env="production", audit_database_url="")

    def test_embedding_dimensions_follow_model_or_explicit_configuration(self):
        cases = (
            ({}, 384),
            ({"embedding_provider": "openai"}, 1536),
            ({"embedding_provider": "openai", "openai_embedding_model": "text-embedding-3-large"}, 3072),
            ({"huggingface_embedding_model": "example/custom-model", "embedding_dimensions": 768}, 768),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                settings = Settings(_env_file=None, **overrides)
                with patch.object(vectorstore, "get_settings", return_value=settings):
                    self.assertEqual(vectorstore.get_embedding_dimensions(), expected)
        settings = Settings(_env_file=None, huggingface_embedding_model="example/unknown-model")
        with patch.object(vectorstore, "get_settings", return_value=settings), self.assertRaisesRegex(ServiceSetupError, "EMBEDDING_DIMENSIONS"):
            vectorstore.get_embedding_dimensions()

    def test_selected_embedding_provider_is_used_for_indexing_and_queries(self):
        for provider in ("huggingface", "openai"):
            with self.subTest(provider=provider):
                settings = Settings(_env_file=None, embedding_provider=provider, embedding_dimensions=2)
                with patch.object(vectorstore, "get_settings", return_value=settings), \
                     patch.object(vectorstore, "get_huggingface_embeddings") as huggingface, \
                     patch.object(vectorstore, "get_openai_embeddings") as openai:
                    selected, unused = (huggingface, openai) if provider == "huggingface" else (openai, huggingface)
                    selected.return_value.embed_query.return_value = [0.1, 0.2]
                    selected.return_value.embed_documents.return_value = [[0.3, 0.4]]
                    embeddings = vectorstore.get_embeddings()
                    self.assertEqual(embeddings.embed_query("Question"), [0.1, 0.2])
                    self.assertEqual(embeddings.embed_documents(["Document"]), [[0.3, 0.4]])
                    selected.assert_called_once()
                    unused.assert_not_called()

    def test_embedding_output_must_match_configured_dimensions(self):
        model = MagicMock()
        model.embed_query.return_value = [0.1, 0.2, 0.3]
        model.embed_documents.return_value = [[0.1, 0.2, 0.3]]
        embeddings = vectorstore.DimensionCheckedEmbeddings(model, dimensions=2)
        with self.assertRaisesRegex(ServiceSetupError, "Embedding output"):
            embeddings.embed_query("Question")
        with self.assertRaisesRegex(ServiceSetupError, "Embedding output"):
            embeddings.embed_documents(["Document"])

    def test_openai_constructor_receives_requested_dimensions(self):
        settings = Settings(_env_file=None, embedding_provider="openai", openai_api_key="synthetic-test-key", embedding_dimensions=512)
        with patch.object(vectorstore, "get_settings", return_value=settings), \
             patch.object(vectorstore, "_openai_embeddings", None), \
             patch("langchain_openai.OpenAIEmbeddings") as constructor:
            first = vectorstore.get_openai_embeddings()
            self.assertIs(vectorstore.get_openai_embeddings(), first)
            self.assertEqual(constructor.call_args.kwargs["dimensions"], 512)
            self.assertEqual(constructor.call_args.kwargs["model"], "text-embedding-3-small")
            constructor.assert_called_once()

    def test_postgres_url_uses_psycopg(self):
        settings = Settings(
            _env_file=None,
            audit_database_url="postgresql://demo:placeholder@localhost/db?sslmode=require&pgbouncer=true",
        )
        with patch.object(audit, "get_settings", return_value=settings):
            url = audit.database_url()
        self.assertEqual(url.drivername, "postgresql+psycopg")
        self.assertEqual(url.query["sslmode"], "require")
        self.assertNotIn("pgbouncer", url.query)

    def test_legacy_migration_is_read_only_and_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "legacy.db"
            with sqlite3.connect(source) as connection:
                connection.execute("CREATE TABLE query_audit (id INTEGER PRIMARY KEY, created_at TEXT, question TEXT, source_used TEXT, trace_json TEXT)")
                connection.execute("INSERT INTO query_audit VALUES (1, ?, ?, ?, ?)", (
                    "2026-11-17T10:00:00+00:00", "Legacy test question", "private_kb", '["Router -> kb"]',
                ))
            original = source.read_bytes()
            dry = migrate_audit(source, "test-source")
            self.assertEqual(dry["source_rows"], 1)
            self.assertEqual(dry["inserted"], 0)
            engine = create_engine("sqlite:///" + str(Path(folder) / "target.db"))
            try:
                first = migrate_audit(source, "test-source", apply=True, target_engine=engine)
                second = migrate_audit(source, "test-source", apply=True, target_engine=engine)
                self.assertEqual(first["inserted"], 1)
                self.assertEqual(second["already_imported"], 1)
                with engine.connect() as connection:
                    self.assertEqual(connection.scalar(select(func.count()).select_from(audit.query_audit)), 1)
            finally:
                engine.dispose()
            self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
