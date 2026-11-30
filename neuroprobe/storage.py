from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


DEFAULT_PROFILE = {
    "id": "ollama-local",
    "name": "Ollama — Qwen3 8B",
    "provider": "ollama",
    "base_url": "http://localhost:11434",
    "model": "qwen3:8b",
    "api_key": "",
    "timeout": 180,
    "temperature": 0.25,
    "top_p": 0.95,
    "top_k": 40,
    "max_tokens": 4096,
    "num_ctx": 32768,
    "num_batch": 512,
    "repeat_penalty": 1.08,
    "seed": -1,
    "num_thread": 0,
    "think": False,
    "keep_alive": "30m",
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "tool_choice": "auto",
    "parallel_tool_calls": True,
    "max_tool_rounds": 8,
    "stream": False,
    "system_prompt": "Ты — технический AI-ассистент для исследования LLM и Tool Calling. Самостоятельно выбирай доступные инструменты, когда они реально нужны. Не утверждай, что выполнил действие, если инструмент не был вызван успешно. После вызова инструмента кратко объясняй результат.",
    "extra_json": "{}",
}

DEFAULT_METHODS = [
    {
        "name": "calculator",
        "description": "Вычисляет математическое выражение. Используй для точных арифметических расчётов.",
        "mode": "builtin",
        "builtin": "calculator",
        "enabled": True,
        "require_confirmation": False,
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Математическое выражение, например (17 * 23) / 4"}},
            "required": ["expression"],
        },
        "code": "",
        "sample_input": {"expression": "(17 * 23) / 4"},
    },
    {
        "name": "get_current_time",
        "description": "Возвращает текущие дату и время локальной машины.",
        "mode": "builtin",
        "builtin": "get_current_time",
        "enabled": True,
        "require_confirmation": False,
        "parameters": {"type": "object", "properties": {"format": {"type": "string", "description": "Необязательный формат strftime"}}, "required": []},
        "code": "",
        "sample_input": {"format": "%Y-%m-%d %H:%M:%S"},
    },
    {
        "name": "text_stats",
        "description": "Анализирует текст: количество символов, слов, строк и частые слова.",
        "mode": "builtin",
        "builtin": "text_stats",
        "enabled": True,
        "require_confirmation": False,
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Текст для анализа"}, "top_n": {"type": "integer", "description": "Сколько частых слов вернуть", "default": 10}},
            "required": ["text"],
        },
        "code": "",
        "sample_input": {"text": "RAG combines retrieval and generation. Tool calling lets a model use tools.", "top_n": 5},
    },
    {
        "name": "rag_search",
        "description": "Ищет релевантные фрагменты в локальной базе знаний приложения. Используй для вопросов по добавленным документам.",
        "mode": "builtin",
        "builtin": "rag_search",
        "enabled": True,
        "require_confirmation": False,
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Поисковый запрос"}, "top_k": {"type": "integer", "description": "Максимум фрагментов", "default": 4}},
            "required": ["query"],
        },
        "code": "",
        "sample_input": {"query": "как работает RAG", "top_k": 3},
    },
    {
        "name": "rag_add_document",
        "description": "Добавляет текстовый документ или заметку в локальную базу знаний для последующего RAG-поиска.",
        "mode": "builtin",
        "builtin": "rag_add_document",
        "enabled": True,
        "require_confirmation": False,
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string", "description": "Название источника"}, "content": {"type": "string", "description": "Содержимое документа"}},
            "required": ["title", "content"],
        },
        "code": "",
        "sample_input": {"title": "Заметка о Tool Calling", "content": "Модель возвращает имя инструмента и аргументы в формате JSON. Приложение выполняет инструмент и отправляет результат обратно модели."},
    },
    {
        "name": "python_text_transform",
        "description": "Пример пользовательского Python-runtime: меняет регистр текста и считает длину.",
        "mode": "python",
        "builtin": "",
        "enabled": True,
        "require_confirmation": True,
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Входной текст"}, "operation": {"type": "string", "enum": ["upper", "lower", "title"], "description": "Преобразование"}},
            "required": ["text", "operation"],
        },
        "code": "def run(arguments, context):\n    text = str(arguments.get('text', ''))\n    operation = arguments.get('operation', 'upper')\n    if operation == 'lower':\n        result = text.lower()\n    elif operation == 'title':\n        result = text.title()\n    else:\n        result = text.upper()\n    return {'result': result, 'characters': len(text)}\n",
        "sample_input": {"text": "NeuroProbe Studio", "operation": "upper"},
    },
]

DEFAULT_FINE_TUNE = [
    {
        "system": "Ты — технический помощник. Отвечай точно и отделяй факты от предположений.",
        "user": "Что такое Tool Calling?",
        "assistant": "Tool Calling — это механизм, при котором модель формирует структурированный запрос на вызов инструмента. Само приложение исполняет функцию и передаёт результат обратно модели, после чего модель формирует ответ.",
        "tags": "tool-calling,example",
    },
    {
        "system": "Ты — технический помощник по AI-инфраструктуре.",
        "user": "Чем RAG отличается от fine-tuning?",
        "assistant": "RAG добавляет найденные сведения в контекст запроса во время выполнения. Fine-tuning изменяет параметры модели на обучающих примерах. RAG удобен для обновляемых знаний и цитируемых документов; fine-tuning — для устойчивого изменения поведения, формата и навыков модели.",
        "tags": "rag,fine-tuning,example",
    },
]


class Storage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, data TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS methods (
                    name TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                    level TEXT NOT NULL, category TEXT NOT NULL, profile TEXT, summary TEXT NOT NULL,
                    details TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ft_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, system TEXT NOT NULL, user TEXT NOT NULL,
                    assistant TEXT NOT NULL, tags TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, meta TEXT NOT NULL, created_at TEXT NOT NULL
                );
                """
            )
            self.conn.commit()
        self._seed()

    def _seed(self):
        with self.lock:
            count = self.conn.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
            if count == 0:
                self.save_profile(DEFAULT_PROFILE)
                self.save_profile({
                    **DEFAULT_PROFILE,
                    "id": "openai-compatible",
                    "name": "OpenAI API / compatible",
                    "provider": "openai_compatible",
                    "base_url": "https://api.openai.com/v1",
                    "model": "gpt-4o-mini",
                    "api_key": "",
                    "num_ctx": 16384,
                    "max_tokens": 4096,
                    "think": False,
                })
            count = self.conn.execute("SELECT COUNT(*) FROM methods").fetchone()[0]
            if count == 0:
                for method in DEFAULT_METHODS:
                    self.save_method(method)
            count = self.conn.execute("SELECT COUNT(*) FROM ft_examples").fetchone()[0]
            if count == 0:
                for example in DEFAULT_FINE_TUNE:
                    self.add_ft_example(**example)
            count = self.conn.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]
            if count == 0:
                self.add_document("NeuroProbe — Tool Calling", "Tool Calling позволяет языковой модели запрашивать выполнение функций. Модель не исполняет Python-код сама: она возвращает имя инструмента и аргументы согласно JSON Schema. Приложение проверяет вызов, выполняет локальную функцию и возвращает её результат модели. Цикл может повторяться несколько раз до финального ответа.")
                self.add_document("RAG и Fine-tuning", "RAG (Retrieval-Augmented Generation) извлекает релевантные фрагменты из внешней базы знаний и помещает их в контекст запроса. Fine-tuning дообучает веса модели на примерах. RAG обычно лучше подходит для часто обновляемых документов, а fine-tuning — для устойчивого изменения стиля, формата ответов и поведения.")

    def save_profile(self, data: dict[str, Any]):
        profile = dict(data)
        profile_id = str(profile.get("id") or profile.get("name") or "profile")
        profile["id"] = profile_id
        with self.lock:
            self.conn.execute(
                "INSERT INTO profiles(id,name,data,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET name=excluded.name,data=excluded.data,updated_at=excluded.updated_at",
                (profile_id, str(profile.get("name", profile_id)), dumps(profile), now_iso()),
            )
            self.conn.commit()

    def get_profiles(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT data FROM profiles ORDER BY name COLLATE NOCASE").fetchall()
        return [json.loads(row[0]) for row in rows]

    def delete_profile(self, profile_id: str):
        with self.lock:
            self.conn.execute("DELETE FROM profiles WHERE id=?", (profile_id,))
            self.conn.commit()

    def save_method(self, data: dict[str, Any]):
        method = dict(data)
        with self.lock:
            self.conn.execute(
                "INSERT INTO methods(name,data,updated_at) VALUES(?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET data=excluded.data,updated_at=excluded.updated_at",
                (method["name"], dumps(method), now_iso()),
            )
            self.conn.commit()

    def get_methods(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT data FROM methods ORDER BY name COLLATE NOCASE").fetchall()
        return [json.loads(row[0]) for row in rows]

    def delete_method(self, name: str):
        with self.lock:
            self.conn.execute("DELETE FROM methods WHERE name=?", (name,))
            self.conn.commit()

    def log(self, level: str, category: str, summary: str, details: Any = None, profile: str | None = None):
        with self.lock:
            self.conn.execute(
                "INSERT INTO logs(created_at,level,category,profile,summary,details) VALUES(?,?,?,?,?,?)",
                (now_iso(), level.upper(), category, profile, summary, dumps(details if details is not None else {})),
            )
            self.conn.commit()

    def get_logs(self, limit: int = 1000) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM logs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def clear_logs(self):
        with self.lock:
            self.conn.execute("DELETE FROM logs")
            self.conn.commit()

    def add_document(self, source: str, content: str, chunk_size: int = 900, overlap: int = 120) -> int:
        content = content.strip()
        if not content:
            return 0
        chunks: list[str] = []
        pos = 0
        while pos < len(content):
            end = min(len(content), pos + chunk_size)
            if end < len(content):
                boundary = content.rfind("\n", pos + int(chunk_size * 0.65), end)
                if boundary > pos:
                    end = boundary
            chunk = content[pos:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= len(content):
                break
            pos = max(end - overlap, pos + 1)
        with self.lock:
            self.conn.execute("DELETE FROM rag_chunks WHERE source=?", (source,))
            self.conn.executemany(
                "INSERT INTO rag_chunks(source,chunk_index,content,created_at) VALUES(?,?,?,?)",
                [(source, i, chunk, now_iso()) for i, chunk in enumerate(chunks)],
            )
            self.conn.commit()
        return len(chunks)

    def search_rag(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        import re
        terms = [t.lower() for t in re.findall(r"[\wА-Яа-яЁё-]{2,}", query)]
        with self.lock:
            rows = self.conn.execute("SELECT id,source,chunk_index,content FROM rag_chunks").fetchall()
        scored = []
        for row in rows:
            text = row["content"].lower()
            score = sum(text.count(term) for term in terms)
            if score:
                scored.append((score, dict(row)))
        scored.sort(key=lambda item: (-item[0], item[1]["source"], item[1]["chunk_index"]))
        return [{**item, "score": score} for score, item in scored[:max(1, min(int(top_k), 20))]]

    def list_rag_sources(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT source,COUNT(*) AS chunks,MIN(created_at) AS created_at FROM rag_chunks GROUP BY source ORDER BY source"
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_rag_source(self, source: str):
        with self.lock:
            self.conn.execute("DELETE FROM rag_chunks WHERE source=?", (source,))
            self.conn.commit()

    def add_ft_example(self, system: str, user: str, assistant: str, tags: str = ""):
        with self.lock:
            self.conn.execute(
                "INSERT INTO ft_examples(system,user,assistant,tags,created_at) VALUES(?,?,?,?,?)",
                (system, user, assistant, tags, now_iso()),
            )
            self.conn.commit()

    def get_ft_examples(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM ft_examples ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]

    def delete_ft_example(self, example_id: int):
        with self.lock:
            self.conn.execute("DELETE FROM ft_examples WHERE id=?", (example_id,))
            self.conn.commit()

    def save_chat_message(self, session: str, role: str, content: str, meta: Any = None):
        with self.lock:
            self.conn.execute(
                "INSERT INTO chat_messages(session,role,content,meta,created_at) VALUES(?,?,?,?,?)",
                (session, role, content, dumps(meta if meta is not None else {}), now_iso()),
            )
            self.conn.commit()

    def get_chat_messages(self, session: str, limit: int = 100):
        with self.lock:
            rows = self.conn.execute(
                "SELECT role,content,meta,created_at FROM chat_messages WHERE session=? ORDER BY id DESC LIMIT ?",
                (session, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def clear_chat(self, session: str):
        with self.lock:
            self.conn.execute("DELETE FROM chat_messages WHERE session=?", (session,))
            self.conn.commit()

    def close(self):
        with self.lock:
            self.conn.close()
