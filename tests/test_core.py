import tempfile
import unittest
from pathlib import Path

from unittest.mock import patch

from neuroprobe.engine import LLMClient, ToolExecutor, _ollama_messages, _safe_calculate
from neuroprobe.storage import Storage


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.storage = Storage(Path(self.temp.name) / "test.sqlite3")
        self.methods = {item["name"]: item for item in self.storage.get_methods()}

    def tearDown(self):
        self.storage.close()
        self.temp.cleanup()

    def test_calculator(self):
        self.assertEqual(_safe_calculate("(17 * 23) / 4"), 97.75)
        with self.assertRaises(ValueError):
            _safe_calculate("__import__('os').system('echo unsafe')")
        with self.assertRaises(ValueError):
            _safe_calculate("2 ** 100")

    def test_python_runtime(self):
        result = ToolExecutor(self.storage).run_test(
            self.methods["python_text_transform"],
            {"text": "hello", "operation": "upper"},
        )
        self.assertEqual(result["result"], "HELLO")
        self.assertEqual(result["characters"], 5)

    def test_rag_index_and_search(self):
        count = self.storage.add_document("sample.md", "RAG retrieves useful document fragments and adds them to model context.")
        self.assertGreater(count, 0)
        result = self.storage.search_rag("RAG document", 3)
        self.assertTrue(result)
        self.assertEqual(result[0]["source"], "sample.md")

    def test_ollama_tool_history_uses_native_schema(self):
        history = [
            {"role": "user", "content": "calculate"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression": "(17 * 23) / 4"}',
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "content": '{"result": 97.75}',
            },
        ]
        native = _ollama_messages(history)
        self.assertEqual(native[1]["tool_calls"][0]["function"]["arguments"], {
            "expression": "(17 * 23) / 4"
        })
        self.assertEqual(native[2]["tool_name"], "calculator")
        self.assertNotIn("tool_call_id", native[2])
        self.assertNotIn("id", native[1]["tool_calls"][0])
        self.assertNotIsInstance(native[1]["tool_calls"][0]["function"]["arguments"], str)

    def test_ollama_client_sends_native_tool_history(self):
        profile = {
            "provider": "ollama",
            "base_url": "http://localhost:11434",
            "model": "qwen3:8b",
            "temperature": 0.25,
            "top_p": 0.95,
            "num_ctx": 32768,
            "max_tokens": 4096,
            "timeout": 30,
        }
        history = [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call-2",
                "type": "function",
                "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'},
            }]},
            {"role": "tool", "tool_call_id": "call-2", "content": '{"result": 4}'},
        ]
        with patch("neuroprobe.engine._post_json", return_value={"message": {"content": "4"}}) as post:
            LLMClient(profile)._ollama_chat(history, [])
        payload = post.call_args.args[1]
        self.assertEqual(payload["messages"][0]["tool_calls"][0]["function"]["arguments"], {"expression": "2+2"})
        self.assertEqual(payload["messages"][1]["tool_name"], "calculator")
        self.assertNotIn("tool_call_id", payload["messages"][1])

    def test_default_profiles_and_methods(self):
        self.assertGreaterEqual(len(self.storage.get_profiles()), 2)
        self.assertIn("calculator", self.methods)
        self.assertIn("rag_search", self.methods)


if __name__ == "__main__":
    unittest.main()
