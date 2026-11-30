from __future__ import annotations

import csv
import json
import queue
import re
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from .engine import Agent, LLMClient, ToolExecutor
from .storage import Storage, dumps


BG = "#111827"
PANEL = "#182234"
PANEL_2 = "#202d42"
TEXT = "#e6edf7"
MUTED = "#9aa9bd"
ACCENT = "#63a7ff"
GREEN = "#50c991"
RED = "#ff7777"

PRESETS = {
    "Лёгкая": {
        "temperature": 0.25, "top_p": 0.90, "top_k": 30, "max_tokens": 1024,
        "num_ctx": 4096, "num_batch": 128, "repeat_penalty": 1.05,
        "max_tool_rounds": 3, "timeout": 90,
    },
    "Средняя": {
        "temperature": 0.25, "top_p": 0.95, "top_k": 40, "max_tokens": 4096,
        "num_ctx": 16384, "num_batch": 512, "repeat_penalty": 1.08,
        "max_tool_rounds": 8, "timeout": 180,
    },
    "Тяжёлая": {
        "temperature": 0.20, "top_p": 0.95, "top_k": 50, "max_tokens": 8192,
        "num_ctx": 32768, "num_batch": 1024, "repeat_penalty": 1.08,
        "max_tool_rounds": 12, "timeout": 300,
    },
}


def _scrolled(parent: tk.Widget, background: str = BG) -> tuple[ttk.Frame, tk.Canvas, ttk.Frame]:
    outer = ttk.Frame(parent)
    canvas = tk.Canvas(outer, bg=background, highlightthickness=0, borderwidth=0)
    scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    inner = ttk.Frame(canvas)
    window = canvas.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    return outer, canvas, inner


def _json_text(widget: tk.Text) -> Any:
    raw = widget.get("1.0", "end-1c").strip()
    return json.loads(raw or "{}")


class NeuroProbeApp:
    def __init__(self, root: tk.Tk, storage: Storage):
        self.root = root
        self.storage = storage
        self.agent = Agent(storage)
        self.root.title("NeuroProbe Studio — LLM Tool Calling Lab")
        self.root.geometry("1450x920")
        self.root.minsize(1100, 720)
        self.root.configure(bg=BG)
        self._setup_style()
        self.events: queue.Queue = queue.Queue()
        profiles = self.storage.get_profiles()
        self.active_profile: dict[str, Any] = next((p for p in profiles if p.get("id") == "ollama-local"), profiles[0])
        self.history: list[dict[str, str]] = []
        self.session_id = "main"
        self.busy = False
        self.current_page = "chat"
        self.auto_rag_var = tk.BooleanVar(value=False)
        self._build_shell()
        self._load_chat()
        self.show_page("chat")
        self.root.after(100, self._poll_events)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _setup_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 19, "bold"))
        style.configure("Section.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 11, "bold"))
        style.configure("TButton", padding=(10, 7), background=PANEL_2, foreground=TEXT, borderwidth=0)
        style.map("TButton", background=[("active", "#31445f"), ("disabled", "#263247")], foreground=[("disabled", "#708098")])
        style.configure("Accent.TButton", background="#2364b4", foreground="white", padding=(13, 8), font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#347bd4")])
        style.configure("Danger.TButton", background="#6d2d3a", foreground="white")
        style.configure("TEntry", fieldbackground="#0d1523", foreground=TEXT, insertcolor=TEXT, padding=6)
        style.configure("TCombobox", fieldbackground="#0d1523", background=PANEL_2, foreground=TEXT, arrowcolor=TEXT, padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#0d1523")], foreground=[("readonly", TEXT)])
        style.configure("Treeview", background="#101a2a", fieldbackground="#101a2a", foreground=TEXT, rowheight=27, borderwidth=0)
        style.configure("Treeview.Heading", background=PANEL_2, foreground=TEXT, font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("Treeview", background=[("selected", "#24568d")])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=PANEL_2, foreground=TEXT, padding=(12, 8))
        style.map("TNotebook.Tab", background=[("selected", "#31517a")])
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        style.configure("TRadiobutton", background=BG, foreground=TEXT)

    def _build_shell(self):
        top = ttk.Frame(self.root, padding=(18, 12, 18, 10))
        top.pack(fill="x")
        ttk.Label(top, text="NeuroProbe Studio", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="LLM • TOOLS • RAG • EXPERIMENTS", style="Muted.TLabel").pack(side="left", padx=(14, 0), pady=(7, 0))
        self.profile_var = tk.StringVar()
        self.profile_combo = ttk.Combobox(top, textvariable=self.profile_var, state="readonly", width=27)
        self.profile_combo.pack(side="right", padx=(8, 0))
        self.profile_combo.bind("<<ComboboxSelected>>", self._on_profile_selected)
        ttk.Label(top, text="Профиль:", style="Muted.TLabel").pack(side="right", padx=(12, 4))
        self._refresh_profile_combo()
        ttk.Label(top, text="Нагрузка:", style="Muted.TLabel").pack(side="right", padx=(10, 4))
        for name in ("Лёгкая", "Средняя", "Тяжёлая"):
            ttk.Button(top, text=name, command=lambda n=name: self.apply_preset(n)).pack(side="right", padx=2)

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        sidebar = ttk.Frame(body, style="Panel.TFrame", padding=10)
        sidebar.pack(side="left", fill="y", padx=(0, 10))
        ttk.Label(sidebar, text="РАБОЧЕЕ МЕСТО", style="Section.TLabel").pack(anchor="w", padx=7, pady=(7, 16))
        self.nav_buttons = {}
        nav = [
            ("chat", "Чат и эксперименты"),
            ("methods", "Методы / Tools"),
            ("research", "RAG / Fine-tuning"),
            ("logs", "Общий журнал"),
            ("settings", "Настройки подключений"),
        ]
        for key, label in nav:
            button = ttk.Button(sidebar, text=label, command=lambda k=key: self.show_page(k), width=25)
            button.pack(fill="x", pady=3)
            self.nav_buttons[key] = button
        ttk.Separator(sidebar).pack(fill="x", pady=14)
        ttk.Label(sidebar, text="ПОДСКАЗКА", style="Section.TLabel").pack(anchor="w", padx=7, pady=(0, 5))
        ttk.Label(sidebar, text="Сначала проверьте\nподключение и модель,\nзатем отправьте запрос\nс активными инструментами.", style="Muted.TLabel", justify="left").pack(anchor="w", padx=7)
        self.connection_label = ttk.Label(sidebar, text="● Не проверено", foreground=MUTED, background=PANEL)
        self.connection_label.pack(anchor="w", padx=7, pady=(18, 2))
        ttk.Label(sidebar, text="Локальные данные:\nSQLite · история · методы", style="Muted.TLabel", justify="left").pack(anchor="w", padx=7, pady=(14, 0))
        self.content = ttk.Frame(body, style="Panel.TFrame", padding=14)
        self.content.pack(side="left", fill="both", expand=True)

    def _refresh_profile_combo(self):
        profiles = self.storage.get_profiles()
        self.profile_names = {p["name"]: p for p in profiles}
        self.profile_combo["values"] = list(self.profile_names)
        if self.active_profile.get("name") in self.profile_names:
            self.profile_var.set(self.active_profile["name"])
        elif profiles:
            self.active_profile = profiles[0]
            self.profile_var.set(self.active_profile["name"])

    def _on_profile_selected(self, _event=None):
        profile = self.profile_names.get(self.profile_var.get())
        if profile:
            self.active_profile = profile
            self.connection_label.configure(text="● Профиль выбран", foreground=MUTED)
            if self.current_page == "settings":
                self._load_settings_fields()

    def show_page(self, page: str):
        self.current_page = page
        for child in self.content.winfo_children():
            child.destroy()
        for key, button in self.nav_buttons.items():
            button.state(["pressed"] if key == page else ["!pressed"])
        if page == "chat":
            self._build_chat_page()
        elif page == "methods":
            self._build_methods_page()
        elif page == "research":
            self._build_research_page()
        elif page == "logs":
            self._build_logs_page()
        elif page == "settings":
            self._build_settings_page()

    def _section_header(self, parent, title: str, subtitle: str = ""):
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="x", pady=(0, 12))
        ttk.Label(frame, text=title, style="Title.TLabel").pack(anchor="w")
        if subtitle:
            ttk.Label(frame, text=subtitle, style="Muted.TLabel").pack(anchor="w", pady=(3, 0))
        return frame

    # ------------------------------ CHAT ------------------------------
    def _load_chat(self):
        self.history = []
        for item in self.storage.get_chat_messages(self.session_id, 200):
            if item.get("role") in ("user", "assistant"):
                self.history.append({"role": item["role"], "content": item.get("content", "")})

    def _build_chat_page(self):
        self._section_header(self.content, "Чат и эксперименты", "Сравнивайте модели, настройки генерации и поведение инструментов в одном диалоге.")
        toolbar = ttk.Frame(self.content, style="Panel.TFrame")
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(toolbar, text="Автоматически добавлять контекст из RAG", variable=self.auto_rag_var).pack(side="left")
        ttk.Button(toolbar, text="Очистить диалог", command=self.clear_chat).pack(side="right")
        ttk.Button(toolbar, text="Экспорт диалога", command=self.export_chat).pack(side="right", padx=6)
        transcript_frame = ttk.Frame(self.content, style="Panel.TFrame")
        transcript_frame.pack(fill="both", expand=True)
        self.chat_text = tk.Text(transcript_frame, wrap="word", bg="#0c1421", fg=TEXT, insertbackground=TEXT,
                                 selectbackground="#31517a", relief="flat", padx=15, pady=12,
                                 font=("Segoe UI", 10), state="disabled")
        chat_scroll = ttk.Scrollbar(transcript_frame, orient="vertical", command=self.chat_text.yview)
        self.chat_text.configure(yscrollcommand=chat_scroll.set)
        self.chat_text.pack(side="left", fill="both", expand=True)
        chat_scroll.pack(side="right", fill="y")
        self.chat_text.tag_configure("user", foreground="#8fc2ff", font=("Segoe UI", 10, "bold"))
        self.chat_text.tag_configure("assistant", foreground="#75d9a8", font=("Segoe UI", 10, "bold"))
        self.chat_text.tag_configure("meta", foreground="#8799b2", font=("Segoe UI", 8))
        self.chat_text.tag_configure("tool", foreground="#f0c77b", font=("Consolas", 9))
        self.chat_text.tag_configure("error", foreground="#ff8585", font=("Segoe UI", 9))
        self.chat_text.tag_configure("body", foreground=TEXT, font=("Segoe UI", 10))
        composer = ttk.Frame(self.content, style="Panel.TFrame")
        composer.pack(fill="x", pady=(9, 0))
        self.prompt_entry = tk.Text(composer, height=4, wrap="word", bg="#0c1421", fg=TEXT, insertbackground=TEXT,
                                    relief="flat", padx=10, pady=8, font=("Segoe UI", 10))
        self.prompt_entry.pack(side="left", fill="both", expand=True)
        self.prompt_entry.bind("<Control-Return>", lambda _e: self.send_prompt())
        right = ttk.Frame(composer, style="Panel.TFrame")
        right.pack(side="left", padx=(8, 0), fill="y")
        self.send_button = ttk.Button(right, text="Отправить", style="Accent.TButton", command=self.send_prompt)
        self.send_button.pack(fill="x", pady=(0, 6))
        self.busy_label = ttk.Label(right, text="Готов", style="Muted.TLabel")
        self.busy_label.pack()
        self._render_history()

    def _render_history(self):
        if not hasattr(self, "chat_text"):
            return
        self.chat_text.configure(state="normal")
        self.chat_text.delete("1.0", "end")
        records = self.storage.get_chat_messages(self.session_id, 200)
        if not records:
            self.chat_text.insert("end", "NeuroProbe Studio готов к экспериментам.\n", "meta")
            self.chat_text.insert("end", "Попробуйте: «Посчитай (17 * 23) / 4 и объясни, какой инструмент использовал».\n\n", "body")
        for item in records:
            meta = {}
            try:
                meta = json.loads(item.get("meta") or "{}")
            except Exception:
                pass
            if item["role"] == "user":
                self.chat_text.insert("end", f"ВЫ · {item['created_at']}\n", "user")
                if meta.get("profile"):
                    self.chat_text.insert("end", f"Модель: {meta.get('profile')} · {meta.get('settings_label', 'параметры запроса')}\n", "meta")
            else:
                self.chat_text.insert("end", f"NEUROPROBE · {item['created_at']}\n", "assistant")
                if meta.get("profile"):
                    self.chat_text.insert("end", f"Модель: {meta.get('profile')}\n", "meta")
            self.chat_text.insert("end", item["content"] + "\n\n", "body")
        self.chat_text.configure(state="disabled")
        self.chat_text.see("end")

    def _chat_append(self, text: str, tag: str = "body"):
        self.chat_text.configure(state="normal")
        self.chat_text.insert("end", text, tag)
        self.chat_text.configure(state="disabled")
        self.chat_text.see("end")

    def _profile_summary(self, profile: dict[str, Any]) -> str:
        return (f"{profile.get('provider')} · {profile.get('model')} · temp={profile.get('temperature')} · "
                f"top_p={profile.get('top_p')} · ctx={profile.get('num_ctx')} · max_out={profile.get('max_tokens')} · "
                f"tool_rounds={profile.get('max_tool_rounds')}")

    def send_prompt(self):
        if self.busy:
            return
        prompt = self.prompt_entry.get("1.0", "end-1c").strip()
        if not prompt:
            return
        if not self.active_profile.get("base_url") or not self.active_profile.get("model"):
            messagebox.showwarning("Нет подключения", "Заполните Base URL и имя модели в настройках подключения.")
            return
        self.prompt_entry.delete("1.0", "end")
        profile = dict(self.active_profile)
        self.history.append({"role": "user", "content": prompt})
        self.storage.save_chat_message(self.session_id, "user", prompt, {
            "profile": profile.get("name"), "settings_label": self._profile_summary(profile),
        })
        self._chat_append(f"ВЫ · {datetime.now().astimezone().strftime('%H:%M:%S')}\n", "user")
        self._chat_append(f"{self._profile_summary(profile)}\n", "meta")
        self._chat_append(prompt + "\n\n", "body")
        self.busy = True
        self.send_button.state(["disabled"])
        self.busy_label.configure(text="Модель отвечает…")
        history = list(self.history[:-1])
        methods = self.storage.get_methods()
        auto_rag = self.auto_rag_var.get()
        thread = threading.Thread(target=self._agent_worker, args=(profile, prompt, history, methods, auto_rag), daemon=True)
        thread.start()

    def _agent_worker(self, profile, prompt, history, methods, auto_rag):
        def emit(kind, payload):
            self.events.put(("agent_event", kind, payload))

        def approval(method, arguments):
            event = threading.Event()
            result = {"approved": False}
            self.events.put(("approval_request", method, arguments, event, result))
            event.wait(timeout=240)
            return bool(result.get("approved"))

        try:
            result = self.agent.run(profile, prompt, history, methods, auto_rag, emit, approval)
            self.events.put(("agent_complete", profile, result))
        except Exception as exc:
            self.events.put(("agent_error", profile, str(exc)))

    def _poll_events(self):
        try:
            while True:
                item = self.events.get_nowait()
                kind = item[0]
                if kind == "agent_event":
                    self._handle_agent_event(item[1], item[2])
                elif kind == "approval_request":
                    _, method, arguments, event, result = item
                    approved = messagebox.askyesno(
                        "Разрешить Python-runtime?",
                        f"Модель запросила выполнение пользовательского Python-метода:\n\n{method.get('name')}\n\n"
                        f"Аргументы:\n{json.dumps(arguments, ensure_ascii=False, indent=2)}\n\n"
                        "Код выполняется с правами текущего пользователя ОС. Отдельная песочница не используется. Разрешить?",
                    )
                    result["approved"] = approved
                    event.set()
                elif kind == "agent_complete":
                    _, profile, result = item
                    self.busy = False
                    self.send_button.state(["!disabled"])
                    self.busy_label.configure(text="Готов")
                    answer = result.get("answer", "")
                    self.history.append({"role": "assistant", "content": answer})
                    self.storage.save_chat_message(self.session_id, "assistant", answer, {"profile": profile.get("name")})
                    self._chat_append(f"NEUROPROBE · {datetime.now().astimezone().strftime('%H:%M:%S')}\n", "assistant")
                    self._chat_append(f"Модель: {profile.get('name')} · {profile.get('model')}\n", "meta")
                    self._chat_append(answer + "\n\n", "body")
                    self.connection_label.configure(text="● Запрос выполнен", foreground=GREEN)
                elif kind == "agent_error":
                    _, profile, error = item
                    self.busy = False
                    self.send_button.state(["!disabled"])
                    self.busy_label.configure(text="Ошибка")
                    self._chat_append(f"ОШИБКА · {profile.get('name')}\n{error}\n\n", "error")
                    self.connection_label.configure(text="● Ошибка запроса", foreground=RED)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _handle_agent_event(self, kind: str, payload: dict[str, Any]):
        if kind == "model_request":
            self.busy_label.configure(text=f"Раунд модели {payload.get('round')}…")
        elif kind == "rag":
            self._chat_append(f"RAG · найдено фрагментов: {len(payload.get('matches', []))}\n", "meta")
        elif kind == "tool_call":
            self._chat_append(f"TOOL CALL · {payload.get('name')}\n{json.dumps(payload.get('arguments'), ensure_ascii=False)}\n", "tool")
        elif kind == "tool_result":
            tag = "error" if payload.get("error") else "tool"
            self._chat_append(f"TOOL RESULT · {payload.get('name')}\n{json.dumps(payload.get('result'), ensure_ascii=False, indent=2, default=str)}\n\n", tag)

    def clear_chat(self):
        if messagebox.askyesno("Очистить диалог", "Удалить историю текущего диалога?"):
            self.history.clear()
            self.storage.clear_chat(self.session_id)
            self._render_history()

    def export_chat(self):
        path = filedialog.asksaveasfilename(defaultextension=".md", initialfile="neuroprobe_chat.md", filetypes=[("Markdown", "*.md"), ("Text", "*.txt")])
        if not path:
            return
        records = self.storage.get_chat_messages(self.session_id, 1000)
        with open(path, "w", encoding="utf-8") as f:
            for item in records:
                f.write(f"## {item['role']} — {item['created_at']}\n\n{item['content']}\n\n")
        messagebox.showinfo("Экспорт", f"Диалог сохранён:\n{path}")

    # ------------------------------ METHODS ------------------------------
    def _build_methods_page(self):
        self._section_header(self.content, "Методы / Tools", "Определите JSON Schema, включайте и отключайте инструменты, проверяйте вызовы вручную или передавайте их модели.")
        split = ttk.Panedwindow(self.content, orient="horizontal")
        split.pack(fill="both", expand=True)
        left = ttk.Frame(split, style="Panel.TFrame", padding=(0, 0, 10, 0))
        right = ttk.Frame(split, style="Panel.TFrame", padding=(10, 0, 0, 0))
        split.add(left, weight=1)
        split.add(right, weight=3)
        buttons = ttk.Frame(left, style="Panel.TFrame")
        buttons.pack(fill="x", pady=(0, 8))
        ttk.Button(buttons, text="Добавить", style="Accent.TButton", command=self.add_method).pack(side="left", padx=(0, 4))
        ttk.Button(buttons, text="Обновить", command=self._refresh_methods_tree).pack(side="left")
        self.methods_tree = ttk.Treeview(left, columns=("mode", "enabled"), show="tree headings", selectmode="browse")
        self.methods_tree.heading("#0", text="Метод")
        self.methods_tree.heading("mode", text="Тип")
        self.methods_tree.heading("enabled", text="Активен")
        self.methods_tree.column("#0", width=190)
        self.methods_tree.column("mode", width=75, anchor="center")
        self.methods_tree.column("enabled", width=65, anchor="center")
        self.methods_tree.pack(fill="both", expand=True)
        self.methods_tree.bind("<<TreeviewSelect>>", self._on_method_select)
        ttk.Label(left, text="Модель видит только активные методы.", style="Muted.TLabel", wraplength=250).pack(anchor="w", pady=8)

        self.method_vars = {}
        editor_header = ttk.Frame(right, style="Panel.TFrame")
        editor_header.pack(fill="x", pady=(0, 8))
        ttk.Label(editor_header, text="Редактор метода", style="Section.TLabel").pack(side="left")
        self.method_enabled_var = tk.BooleanVar(value=True)
        self.method_confirm_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(editor_header, text="Активен", variable=self.method_enabled_var).pack(side="right", padx=5)
        ttk.Checkbutton(editor_header, text="Подтверждать Python", variable=self.method_confirm_var).pack(side="right", padx=5)

        form = ttk.Frame(right, style="Panel.TFrame")
        form.pack(fill="x")
        ttk.Label(form, text="Имя (латиница, цифры, _)").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.method_name_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.method_name_var, width=34).grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        ttk.Label(form, text="Тип реализации").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.method_mode_var = tk.StringVar(value="python")
        ttk.Combobox(form, textvariable=self.method_mode_var, values=["builtin", "python"], state="readonly", width=15).grid(row=0, column=3, sticky="ew", padx=4, pady=4)
        ttk.Label(form, text="Описание для модели").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.method_desc_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.method_desc_var).grid(row=1, column=1, columnspan=3, sticky="ew", padx=4, pady=4)
        ttk.Label(form, text="Встроенная функция").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        self.method_builtin_var = tk.StringVar()
        ttk.Entry(form, textvariable=self.method_builtin_var).grid(row=2, column=1, columnspan=3, sticky="ew", padx=4, pady=4)
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)

        editors = ttk.Panedwindow(right, orient="horizontal")
        editors.pack(fill="both", expand=True, pady=(8, 8))
        schema_frame = ttk.Frame(editors, style="Panel.TFrame")
        code_frame = ttk.Frame(editors, style="Panel.TFrame")
        editors.add(schema_frame, weight=1)
        editors.add(code_frame, weight=2)
        ttk.Label(schema_frame, text="JSON Schema параметров", style="Section.TLabel").pack(anchor="w", pady=(0, 5))
        self.method_schema_text = tk.Text(schema_frame, height=14, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Consolas", 9), wrap="none")
        self.method_schema_text.pack(fill="both", expand=True)
        ttk.Label(code_frame, text="Python-runtime: функция run(arguments, context)", style="Section.TLabel").pack(anchor="w", pady=(0, 5))
        self.method_code_text = tk.Text(code_frame, height=14, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Consolas", 9), wrap="none")
        self.method_code_text.pack(fill="both", expand=True)
        sample_frame = ttk.Frame(right, style="Panel.TFrame")
        sample_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(sample_frame, text="Тестовые аргументы JSON").pack(anchor="w")
        self.method_sample_text = tk.Text(sample_frame, height=3, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Consolas", 9))
        self.method_sample_text.pack(fill="x", pady=(3, 0))
        actions = ttk.Frame(right, style="Panel.TFrame")
        actions.pack(fill="x")
        ttk.Button(actions, text="Сохранить", style="Accent.TButton", command=self.save_method).pack(side="left", padx=(0, 5))
        ttk.Button(actions, text="Запустить / проверить", command=self.test_method).pack(side="left", padx=5)
        ttk.Button(actions, text="Удалить", style="Danger.TButton", command=self.delete_method).pack(side="left", padx=5)
        ttk.Label(actions, text="Python-код выполняется локально от имени пользователя ОС.", style="Muted.TLabel").pack(side="right")
        self._refresh_methods_tree()

    def _refresh_methods_tree(self):
        if not hasattr(self, "methods_tree"):
            return
        self.methods_cache = {m["name"]: m for m in self.storage.get_methods()}
        for iid in self.methods_tree.get_children():
            self.methods_tree.delete(iid)
        for name, method in self.methods_cache.items():
            self.methods_tree.insert("", "end", iid=name, text=name, values=(method.get("mode", "builtin"), "Да" if method.get("enabled", True) else "Нет"))

    def _on_method_select(self, _event=None):
        selected = self.methods_tree.selection()
        if not selected:
            return
        method = self.methods_cache.get(selected[0])
        if not method:
            return
        self._set_text(self.method_schema_text, dumps(method.get("parameters", {})))
        self._set_text(self.method_code_text, method.get("code", ""))
        self._set_text(self.method_sample_text, dumps(method.get("sample_input", {})))
        self.method_name_var.set(method.get("name", ""))
        self.method_desc_var.set(method.get("description", ""))
        self.method_mode_var.set(method.get("mode", "builtin"))
        self.method_builtin_var.set(method.get("builtin", ""))
        self.method_enabled_var.set(bool(method.get("enabled", True)))
        self.method_confirm_var.set(bool(method.get("require_confirmation", True)))

    def _set_text(self, widget: tk.Text, value: str):
        widget.delete("1.0", "end")
        widget.insert("1.0", value)

    def add_method(self):
        self.methods_tree.selection_remove(self.methods_tree.selection())
        self.method_name_var.set("my_new_tool")
        self.method_desc_var.set("Кратко опиши модели, когда и зачем вызывать этот инструмент.")
        self.method_mode_var.set("python")
        self.method_builtin_var.set("")
        self.method_enabled_var.set(True)
        self.method_confirm_var.set(True)
        self._set_text(self.method_schema_text, dumps({"type": "object", "properties": {"text": {"type": "string", "description": "Входной текст"}}, "required": ["text"]}))
        self._set_text(self.method_code_text, "def run(arguments, context):\n    text = str(arguments.get('text', ''))\n    return {'result': text.upper(), 'length': len(text)}\n")
        self._set_text(self.method_sample_text, dumps({"text": "hello world"}))

    def _collect_method(self) -> dict[str, Any]:
        name = self.method_name_var.get().strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name):
            raise ValueError("Имя метода: латиница, цифры и _, первый символ — буква или _; максимум 64 символа")
        schema = _json_text(self.method_schema_text)
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError("JSON Schema должна быть объектом с type='object'")
        sample = _json_text(self.method_sample_text)
        if not isinstance(sample, dict):
            raise ValueError("Тестовые аргументы должны быть JSON-объектом")
        mode = self.method_mode_var.get()
        if mode == "python" and "def run(arguments, context)" not in self.method_code_text.get("1.0", "end-1c"):
            raise ValueError("Python-код должен содержать def run(arguments, context)")
        return {
            "name": name,
            "description": self.method_desc_var.get().strip(),
            "mode": mode,
            "builtin": self.method_builtin_var.get().strip(),
            "enabled": self.method_enabled_var.get(),
            "require_confirmation": self.method_confirm_var.get(),
            "parameters": schema,
            "code": self.method_code_text.get("1.0", "end-1c"),
            "sample_input": sample,
        }

    def save_method(self):
        try:
            method = self._collect_method()
            self.storage.save_method(method)
            self._refresh_methods_tree()
            self.methods_tree.selection_set(method["name"])
            self.storage.log("INFO", "METHOD_SAVED", f"Сохранён метод {method['name']}", {"method": method})
            messagebox.showinfo("Методы", f"Метод '{method['name']}' сохранён.")
        except Exception as exc:
            messagebox.showerror("Ошибка метода", str(exc))

    def test_method(self):
        try:
            method = self._collect_method()
            executor = ToolExecutor(self.storage)
            result = executor.run_test(method, method.get("sample_input", {}))
            self.storage.log("INFO", "METHOD_TEST", f"Тест метода {method['name']}", {"arguments": method["sample_input"], "result": result})
            messagebox.showinfo("Результат проверки", json.dumps(result, ensure_ascii=False, indent=2, default=str))
        except Exception as exc:
            self.storage.log("ERROR", "METHOD_TEST", f"Ошибка теста: {exc}")
            messagebox.showerror("Проверка метода", str(exc))

    def delete_method(self):
        name = self.method_name_var.get().strip()
        if not name:
            return
        if not messagebox.askyesno("Удалить метод", f"Удалить '{name}'?"):
            return
        self.storage.delete_method(name)
        self._refresh_methods_tree()
        self.add_method()

    # ------------------------------ RAG / FINE TUNING ------------------------------
    def _build_research_page(self):
        self._section_header(self.content, "RAG и Fine-tuning", "Два экспериментальных контура: локальная база знаний для retrieval и набор обучающих примеров для экспорта в JSONL.")
        notebook = ttk.Notebook(self.content)
        notebook.pack(fill="both", expand=True)
        rag_tab = ttk.Frame(notebook, style="Panel.TFrame", padding=12)
        ft_tab = ttk.Frame(notebook, style="Panel.TFrame", padding=12)
        notebook.add(rag_tab, text="RAG — база знаний")
        notebook.add(ft_tab, text="Fine-tuning — датасет")
        self._build_rag_tab(rag_tab)
        self._build_ft_tab(ft_tab)

    def _build_rag_tab(self, parent):
        left = ttk.Frame(parent, style="Panel.TFrame")
        left.pack(side="left", fill="y", padx=(0, 12))
        ttk.Label(left, text="Источники знаний", style="Section.TLabel").pack(anchor="w")
        self.rag_tree = ttk.Treeview(left, columns=("chunks",), show="tree headings", height=12)
        self.rag_tree.heading("#0", text="Источник")
        self.rag_tree.heading("chunks", text="Фрагменты")
        self.rag_tree.column("#0", width=230)
        self.rag_tree.column("chunks", width=75, anchor="center")
        self.rag_tree.pack(fill="y", expand=True, pady=6)
        ttk.Button(left, text="Добавить файл…", command=self.import_rag_file).pack(fill="x", pady=3)
        ttk.Button(left, text="Удалить источник", command=self.delete_rag_source).pack(fill="x", pady=3)
        ttk.Label(left, text="Поддерживаются TXT, MD, PY, LOG, JSON, CSV.\nРазбиение: около 900 символов, overlap 120.", style="Muted.TLabel", wraplength=250).pack(anchor="w", pady=8)

        right = ttk.Frame(parent, style="Panel.TFrame")
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="Добавить заметку / документ", style="Section.TLabel").pack(anchor="w")
        self.rag_title_var = tk.StringVar(value="Новая заметка")
        ttk.Entry(right, textvariable=self.rag_title_var).pack(fill="x", pady=(5, 6))
        self.rag_content_text = tk.Text(right, height=8, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Segoe UI", 9), wrap="word")
        self.rag_content_text.pack(fill="x")
        actions = ttk.Frame(right, style="Panel.TFrame")
        actions.pack(fill="x", pady=6)
        ttk.Button(actions, text="Добавить в базу", style="Accent.TButton", command=self.add_rag_document).pack(side="left")
        ttk.Label(actions, text="Поиск по базе (keyword overlap)", style="Section.TLabel").pack(side="left", padx=(25, 5))
        self.rag_query_var = tk.StringVar(value="Tool Calling и RAG")
        ttk.Entry(actions, textvariable=self.rag_query_var, width=30).pack(side="left")
        ttk.Button(actions, text="Найти", command=self.search_rag).pack(side="left", padx=5)
        self.rag_results = tk.Text(right, height=11, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Consolas", 9), wrap="word", state="disabled")
        self.rag_results.pack(fill="both", expand=True, pady=(5, 0))
        self._refresh_rag_tree()

    def _refresh_rag_tree(self):
        if not hasattr(self, "rag_tree"):
            return
        for iid in self.rag_tree.get_children():
            self.rag_tree.delete(iid)
        for item in self.storage.list_rag_sources():
            self.rag_tree.insert("", "end", iid=item["source"], text=item["source"], values=(item["chunks"],))

    def add_rag_document(self):
        title = self.rag_title_var.get().strip() or "Новая заметка"
        content = self.rag_content_text.get("1.0", "end-1c").strip()
        if not content:
            messagebox.showwarning("RAG", "Добавьте содержимое документа.")
            return
        count = self.storage.add_document(title, content)
        self.storage.log("INFO", "RAG_INGEST", f"Добавлен источник {title}", {"chunks": count, "characters": len(content)})
        self._refresh_rag_tree()
        messagebox.showinfo("RAG", f"Источник добавлен. Фрагментов: {count}")

    def import_rag_file(self):
        path = filedialog.askopenfilename(filetypes=[("Текстовые файлы", "*.txt *.md *.py *.log *.json *.csv"), ("Все файлы", "*.*")])
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            count = self.storage.add_document(Path(path).name, text)
            self.storage.log("INFO", "RAG_IMPORT", f"Импортирован файл {path}", {"chunks": count, "characters": len(text)})
            self._refresh_rag_tree()
            messagebox.showinfo("Импорт RAG", f"Загружен {Path(path).name}\nФрагментов: {count}")
        except Exception as exc:
            messagebox.showerror("Импорт RAG", str(exc))

    def delete_rag_source(self):
        selected = self.rag_tree.selection()
        if not selected:
            return
        source = selected[0]
        if messagebox.askyesno("Удалить источник", f"Удалить источник '{source}' из базы знаний?"):
            self.storage.delete_rag_source(source)
            self._refresh_rag_tree()

    def search_rag(self):
        results = self.storage.search_rag(self.rag_query_var.get(), 8)
        lines = [f"Найдено фрагментов: {len(results)}", "Метод поиска: keyword overlap (без embeddings)", "=" * 70]
        for item in results:
            lines.append(f"[{item['score']}] {item['source']} · chunk {item['chunk_index']}")
            lines.append(item["content"])
            lines.append("-" * 70)
        self.rag_results.configure(state="normal")
        self.rag_results.delete("1.0", "end")
        self.rag_results.insert("1.0", "\n".join(lines))
        self.rag_results.configure(state="disabled")

    def _build_ft_tab(self, parent):
        ttk.Label(parent, text="Примеры для supervised fine-tuning", style="Section.TLabel").pack(anchor="w")
        ttk.Label(parent, text="Редактор хранит пары system/user/assistant и экспортирует JSONL в формате messages. Само обучение зависит от выбранного провайдера и здесь не запускается.", style="Muted.TLabel", wraplength=900).pack(anchor="w", pady=(3, 8))
        columns = ("id", "tags", "user")
        self.ft_tree = ttk.Treeview(parent, columns=columns, show="headings", height=9)
        self.ft_tree.heading("id", text="ID")
        self.ft_tree.heading("tags", text="Теги")
        self.ft_tree.heading("user", text="Запрос пользователя")
        self.ft_tree.column("id", width=55, anchor="center")
        self.ft_tree.column("tags", width=170)
        self.ft_tree.column("user", width=650)
        self.ft_tree.pack(fill="both", expand=True, pady=(0, 8))
        self.ft_tree.bind("<<TreeviewSelect>>", self._on_ft_select)
        form = ttk.Frame(parent, style="Panel.TFrame")
        form.pack(fill="x")
        ttk.Label(form, text="System").grid(row=0, column=0, sticky="nw", padx=4, pady=3)
        self.ft_system = tk.Text(form, height=2, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Segoe UI", 9))
        self.ft_system.grid(row=0, column=1, sticky="ew", padx=4, pady=3)
        ttk.Label(form, text="User").grid(row=1, column=0, sticky="nw", padx=4, pady=3)
        self.ft_user = tk.Text(form, height=2, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Segoe UI", 9))
        self.ft_user.grid(row=1, column=1, sticky="ew", padx=4, pady=3)
        ttk.Label(form, text="Assistant").grid(row=2, column=0, sticky="nw", padx=4, pady=3)
        self.ft_assistant = tk.Text(form, height=3, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Segoe UI", 9))
        self.ft_assistant.grid(row=2, column=1, sticky="ew", padx=4, pady=3)
        ttk.Label(form, text="Теги").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        self.ft_tags_var = tk.StringVar(value="custom")
        ttk.Entry(form, textvariable=self.ft_tags_var).grid(row=3, column=1, sticky="ew", padx=4, pady=3)
        form.columnconfigure(1, weight=1)
        actions = ttk.Frame(parent, style="Panel.TFrame")
        actions.pack(fill="x", pady=8)
        ttk.Button(actions, text="Добавить пример", style="Accent.TButton", command=self.add_ft_example).pack(side="left")
        ttk.Button(actions, text="Удалить выбранный", style="Danger.TButton", command=self.delete_ft_example).pack(side="left", padx=5)
        ttk.Button(actions, text="Экспорт JSONL…", command=self.export_ft_dataset).pack(side="right")
        self._refresh_ft_tree()

    def _refresh_ft_tree(self):
        if not hasattr(self, "ft_tree"):
            return
        self.ft_records = {str(item["id"]): item for item in self.storage.get_ft_examples()}
        for iid in self.ft_tree.get_children():
            self.ft_tree.delete(iid)
        for key, item in self.ft_records.items():
            self.ft_tree.insert("", "end", iid=key, values=(key, item.get("tags", ""), item.get("user", "")[:110]))

    def _on_ft_select(self, _event=None):
        selected = self.ft_tree.selection()
        if not selected:
            return
        item = self.ft_records.get(selected[0])
        if not item:
            return
        self._set_text(self.ft_system, item["system"])
        self._set_text(self.ft_user, item["user"])
        self._set_text(self.ft_assistant, item["assistant"])
        self.ft_tags_var.set(item["tags"])

    def add_ft_example(self):
        system = self.ft_system.get("1.0", "end-1c").strip()
        user = self.ft_user.get("1.0", "end-1c").strip()
        assistant = self.ft_assistant.get("1.0", "end-1c").strip()
        if not user or not assistant:
            messagebox.showwarning("Fine-tuning", "Поля User и Assistant обязательны.")
            return
        self.storage.add_ft_example(system, user, assistant, self.ft_tags_var.get().strip())
        self._refresh_ft_tree()
        messagebox.showinfo("Fine-tuning", "Пример добавлен в датасет.")

    def delete_ft_example(self):
        selected = self.ft_tree.selection()
        if not selected:
            return
        self.storage.delete_ft_example(int(selected[0]))
        self._refresh_ft_tree()

    def export_ft_dataset(self):
        examples = self.storage.get_ft_examples()
        if not examples:
            messagebox.showwarning("Fine-tuning", "Датасет пуст.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".jsonl", initialfile="neuroprobe_finetune.jsonl", filetypes=[("JSON Lines", "*.jsonl")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            for item in reversed(examples):
                row = {"messages": []}
                if item["system"]:
                    row["messages"].append({"role": "system", "content": item["system"]})
                row["messages"].append({"role": "user", "content": item["user"]})
                row["messages"].append({"role": "assistant", "content": item["assistant"]})
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.storage.log("INFO", "FT_EXPORT", "Экспортирован датасет fine-tuning", {"path": path, "examples": len(examples)})
        messagebox.showinfo("Экспорт", f"Экспортировано примеров: {len(examples)}\n{path}")

    # ------------------------------ LOGS ------------------------------
    def _build_logs_page(self):
        self._section_header(self.content, "Общий журнал приложения", "Сохраняются промпты, параметры генерации, профили (без API-ключей), запросы/ответы API, вызовы методов, результаты и ошибки.")
        toolbar = ttk.Frame(self.content, style="Panel.TFrame")
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Button(toolbar, text="Обновить", command=self._refresh_logs).pack(side="left")
        ttk.Button(toolbar, text="Экспорт JSON…", command=self.export_logs).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Очистить журнал", style="Danger.TButton", command=self.clear_logs).pack(side="right")
        split = ttk.Panedwindow(self.content, orient="vertical")
        split.pack(fill="both", expand=True)
        upper = ttk.Frame(split, style="Panel.TFrame")
        lower = ttk.Frame(split, style="Panel.TFrame")
        split.add(upper, weight=3)
        split.add(lower, weight=2)
        columns = ("time", "level", "category", "profile", "summary")
        self.logs_tree = ttk.Treeview(upper, columns=columns, show="headings")
        for col, label, width in [("time", "Время", 150), ("level", "Уровень", 70), ("category", "Категория", 140), ("profile", "Профиль", 180), ("summary", "Событие", 420)]:
            self.logs_tree.heading(col, text=label)
            self.logs_tree.column(col, width=width, stretch=(col == "summary"))
        scroll = ttk.Scrollbar(upper, orient="vertical", command=self.logs_tree.yview)
        self.logs_tree.configure(yscrollcommand=scroll.set)
        self.logs_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.logs_tree.bind("<<TreeviewSelect>>", self._on_log_select)
        ttk.Label(lower, text="Детали события (включая настройки и текст запроса)", style="Section.TLabel").pack(anchor="w", pady=(5, 4))
        self.log_detail = tk.Text(lower, height=9, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Consolas", 9), wrap="word")
        self.log_detail.pack(fill="both", expand=True)
        self._refresh_logs()

    def _refresh_logs(self):
        if not hasattr(self, "logs_tree"):
            return
        self.log_records = {str(row["id"]): row for row in self.storage.get_logs(2000)}
        for iid in self.logs_tree.get_children():
            self.logs_tree.delete(iid)
        for key, row in self.log_records.items():
            self.logs_tree.insert("", "end", iid=key, values=(row["created_at"], row["level"], row["category"], row["profile"] or "", row["summary"]))

    def _on_log_select(self, _event=None):
        selected = self.logs_tree.selection()
        if not selected:
            return
        row = self.log_records.get(selected[0])
        if not row:
            return
        details = row["details"]
        try:
            details = json.dumps(json.loads(details), ensure_ascii=False, indent=2)
        except Exception:
            pass
        text = f"ID: {row['id']}\nВремя: {row['created_at']}\nУровень: {row['level']}\nКатегория: {row['category']}\nПрофиль: {row['profile']}\nСобытие: {row['summary']}\n\n{details}"
        self._set_text(self.log_detail, text)

    def export_logs(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="neuroprobe_logs.json", filetypes=[("JSON", "*.json")])
        if not path:
            return
        records = self.storage.get_logs(10000)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("Журнал", f"Экспортировано событий: {len(records)}")

    def clear_logs(self):
        if messagebox.askyesno("Очистить журнал", "Удалить все записи общего журнала?"):
            self.storage.clear_logs()
            self._refresh_logs()

    # ------------------------------ SETTINGS ------------------------------
    def _build_settings_page(self):
        self._section_header(self.content, "Настройки подключений и модели", "Создавайте отдельные профили для Ollama, OpenAI и любого OpenAI-compatible сервера. Каждый профиль хранит собственные параметры генерации и Tool Calling.")
        bar = ttk.Frame(self.content, style="Panel.TFrame")
        bar.pack(fill="x", pady=(0, 8))
        ttk.Button(bar, text="Новый профиль", style="Accent.TButton", command=self.new_profile).pack(side="left")
        ttk.Button(bar, text="Сохранить профиль", command=self.save_profile).pack(side="left", padx=5)
        ttk.Button(bar, text="Дублировать", command=self.clone_profile).pack(side="left", padx=5)
        ttk.Button(bar, text="Удалить", style="Danger.TButton", command=self.delete_profile).pack(side="left", padx=5)
        ttk.Button(bar, text="Проверить подключение", command=self.test_connection).pack(side="right")

        self.settings_notebook = ttk.Notebook(self.content)
        self.settings_notebook.pack(fill="both", expand=True)
        self.settings_tabs = {}
        for key, label in [("connection", "Подключение"), ("generation", "Генерация"), ("tools", "Tool Calling"), ("prompt", "Промпт / Дополнительно")]:
            tab = ttk.Frame(self.settings_notebook, style="Panel.TFrame", padding=12)
            self.settings_notebook.add(tab, text=label)
            self.settings_tabs[key] = tab
        self._create_setting_vars()
        self._build_connection_tab(self.settings_tabs["connection"])
        self._build_generation_tab(self.settings_tabs["generation"])
        self._build_tools_tab(self.settings_tabs["tools"])
        self._build_prompt_tab(self.settings_tabs["prompt"])
        self._load_settings_fields()

    def _create_setting_vars(self):
        keys = ["id", "name", "provider", "base_url", "model", "api_key", "timeout", "temperature", "top_p", "top_k", "max_tokens", "num_ctx", "num_batch", "repeat_penalty", "seed", "num_thread", "think", "keep_alive", "frequency_penalty", "presence_penalty", "tool_choice", "parallel_tool_calls", "max_tool_rounds", "stream"]
        self.setting_vars = {key: tk.StringVar() for key in keys if key not in ("think", "parallel_tool_calls", "stream")}
        self.setting_vars["think"] = tk.BooleanVar()
        self.setting_vars["parallel_tool_calls"] = tk.BooleanVar()
        self.setting_vars["stream"] = tk.BooleanVar()

    def _build_connection_tab(self, parent):
        grid = ttk.Frame(parent, style="Panel.TFrame")
        grid.pack(anchor="nw", fill="x")
        self._entry_row(grid, 0, "Название профиля", "name")
        ttk.Label(grid, text="Провайдер").grid(row=1, column=0, sticky="w", padx=5, pady=6)
        ttk.Combobox(grid, textvariable=self.setting_vars["provider"], values=["ollama", "openai_compatible"], state="readonly", width=35).grid(row=1, column=1, sticky="ew", padx=5, pady=6)
        self._entry_row(grid, 2, "Base URL", "base_url", hint="Ollama: http://localhost:11434 · OpenAI: https://api.openai.com/v1")
        self._entry_row(grid, 3, "Имя модели", "model", hint="Например qwen3:8b, gpt-4o-mini, llama-3.1-8b-instruct")
        self._entry_row(grid, 4, "API key", "api_key", show="•", hint="Для локального Ollama обычно не нужен")
        self._entry_row(grid, 5, "Тайм-аут, секунд", "timeout")
        grid.columnconfigure(1, weight=1)
        ttk.Label(parent, text="Совместимые серверы: vLLM, LM Studio, llama.cpp server, SGLang, LiteLLM и другие, если у них включён endpoint /v1/chat/completions.", style="Muted.TLabel", wraplength=900).pack(anchor="w", pady=(18, 0))
        ttk.Label(parent, text="Ollama использует native /api/chat и /api/tags. Токены API хранятся локально в SQLite в открытом виде — ограничьте доступ к каталогу данных.", style="Muted.TLabel", wraplength=900).pack(anchor="w", pady=(8, 0))

    def _build_generation_tab(self, parent):
        note = ttk.Label(parent, text="Профиль нагрузки можно быстро применить кнопками сверху. Параметры зависят от backend и модели; неизвестные ей поля могут игнорироваться.", style="Muted.TLabel", wraplength=950)
        note.pack(anchor="w", pady=(0, 8))
        grid = ttk.Frame(parent, style="Panel.TFrame")
        grid.pack(anchor="nw", fill="x")
        fields = [
            ("temperature", "Temperature", "0.0–2.0"), ("top_p", "Top P", "0.0–1.0"),
            ("top_k", "Top K (Ollama)", "целое число"), ("max_tokens", "Максимум выходных токенов", "max output"),
            ("num_ctx", "Контекст, токенов (Ollama)", "num_ctx"), ("num_batch", "Batch (Ollama)", "num_batch"),
            ("repeat_penalty", "Repeat penalty (Ollama)", "повторы"), ("seed", "Seed", "-1 = случайный"),
            ("num_thread", "CPU threads (Ollama)", "0 = авто"), ("keep_alive", "Keep alive (Ollama)", "например 30m / 2h"),
            ("frequency_penalty", "Frequency penalty (API)", "-2.0–2.0"), ("presence_penalty", "Presence penalty (API)", "-2.0–2.0"),
        ]
        for i, (key, label, hint) in enumerate(fields):
            row, col = divmod(i, 2)
            frame = ttk.Frame(grid, style="Panel.TFrame")
            frame.grid(row=row, column=col, sticky="ew", padx=8, pady=6)
            ttk.Label(frame, text=label).pack(anchor="w")
            ttk.Entry(frame, textvariable=self.setting_vars[key], width=22).pack(side="left", fill="x", expand=True)
            ttk.Label(frame, text=hint, style="Muted.TLabel").pack(side="left", padx=7)
            grid.columnconfigure(col, weight=1)
        checks = ttk.Frame(parent, style="Panel.TFrame")
        checks.pack(fill="x", pady=(8, 0))
        self._check_row(checks, "think", "Thinking / reasoning (если поддерживается Ollama-моделью)", row=0)
        self._check_row(checks, "stream", "Streaming (зарезервировано; в текущей версии запросы обрабатываются целиком)", row=1)

    def _build_tools_tab(self, parent):
        grid = ttk.Frame(parent, style="Panel.TFrame")
        grid.pack(anchor="nw", fill="x")
        ttk.Label(grid, text="Режим выбора tool_choice").grid(row=0, column=0, sticky="w", padx=5, pady=7)
        ttk.Combobox(grid, textvariable=self.setting_vars["tool_choice"], values=["auto", "none", "required"], state="readonly", width=20).grid(row=0, column=1, sticky="w", padx=5, pady=7)
        self._check_row(grid, "parallel_tool_calls", "Разрешить несколько параллельных вызовов (OpenAI-compatible)", row=1)
        self._entry_row(grid, 2, "Максимум циклов Tool Calling", "max_tool_rounds")
        ttk.Label(parent, text="Логика цикла: модель получает список активных методов и JSON Schema → возвращает tool_calls → приложение проверяет аргументы и исполняет метод → результат возвращается модели в сообщении role=tool → модель формирует следующий ответ или вызывает следующий инструмент.", style="Muted.TLabel", wraplength=950).pack(anchor="w", pady=(25, 0))
        ttk.Label(parent, text="Совет: начинайте с tool_choice=auto, небольшого числа методов и max_tool_rounds=4–8. Режим required принуждает модель вызвать минимум один tool и может мешать обычным ответам.", style="Muted.TLabel", wraplength=950).pack(anchor="w", pady=(10, 0))

    def _build_prompt_tab(self, parent):
        ttk.Label(parent, text="System prompt для выбранного профиля", style="Section.TLabel").pack(anchor="w")
        self.system_prompt_text = tk.Text(parent, height=12, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Segoe UI", 10), wrap="word")
        self.system_prompt_text.pack(fill="both", expand=True, pady=(5, 12))
        ttk.Label(parent, text="Дополнительные параметры backend (JSON object). Они добавляются к телу запроса и могут переопределять стандартные поля.", style="Section.TLabel").pack(anchor="w")
        self.extra_json_text = tk.Text(parent, height=7, bg="#0c1421", fg=TEXT, insertbackground=TEXT, relief="flat", font=("Consolas", 9), wrap="none")
        self.extra_json_text.pack(fill="x", pady=(5, 0))

    def _entry_row(self, parent, row: int, label: str, key: str, hint: str = "", show: str | None = None, ):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=5, pady=6)
        entry = ttk.Entry(parent, textvariable=self.setting_vars[key], width=40, show=show)
        entry.grid(row=row, column=1, sticky="ew", padx=5, pady=6)
        if hint:
            ttk.Label(parent, text=hint, style="Muted.TLabel").grid(row=row, column=2, sticky="w", padx=5, pady=6)
        parent.columnconfigure(1, weight=1)

    def _check_row(self, parent, key: str, label: str, row: int | None = None):
        if row is None:
            row = 10 + len(parent.winfo_children())
        ttk.Checkbutton(parent, text=label, variable=self.setting_vars[key]).grid(row=row, column=0, columnspan=3, sticky="w", padx=5, pady=6)

    def _load_settings_fields(self):
        profile = self.active_profile
        for key, var in self.setting_vars.items():
            if key in profile:
                var.set(profile[key])
            elif key in ("think", "parallel_tool_calls", "stream"):
                var.set(False)
            else:
                var.set("")
        if hasattr(self, "system_prompt_text"):
            self._set_text(self.system_prompt_text, profile.get("system_prompt", ""))
            self._set_text(self.extra_json_text, profile.get("extra_json", "{}"))

    def _collect_profile(self) -> dict[str, Any]:
        profile = dict(self.active_profile)
        for key, var in self.setting_vars.items():
            value = var.get()
            if key in ("think", "parallel_tool_calls", "stream"):
                profile[key] = bool(value)
            elif key in ("timeout", "top_k", "max_tokens", "num_ctx", "num_batch", "seed", "num_thread", "max_tool_rounds"):
                profile[key] = int(value)
            elif key in ("temperature", "top_p", "repeat_penalty", "frequency_penalty", "presence_penalty"):
                profile[key] = float(value)
            else:
                profile[key] = str(value)
        profile["system_prompt"] = self.system_prompt_text.get("1.0", "end-1c").strip()
        extra = _json_text(self.extra_json_text)
        if not isinstance(extra, dict):
            raise ValueError("Дополнительные параметры должны быть JSON-объектом")
        profile["extra_json"] = dumps(extra)
        if not profile.get("name"):
            raise ValueError("Укажите название профиля")
        if profile.get("provider") == "ollama" and not profile.get("base_url", "").strip():
            raise ValueError("Для Ollama укажите Base URL")
        if not profile.get("model"):
            raise ValueError("Укажите имя модели")
        return profile

    def save_profile(self):
        try:
            profile = self._collect_profile()
            self.active_profile = profile
            self.storage.save_profile(profile)
            self._refresh_profile_combo()
            self.profile_var.set(profile["name"])
            self.connection_label.configure(text="● Профиль сохранён", foreground=GREEN)
            messagebox.showinfo("Настройки", f"Профиль '{profile['name']}' сохранён.")
        except Exception as exc:
            messagebox.showerror("Настройки", str(exc))

    def new_profile(self):
        base = dict(self.active_profile)
        base.update({"id": f"profile-{datetime.now().strftime('%Y%m%d%H%M%S')}", "name": "Новый профиль", "api_key": ""})
        self.active_profile = base
        self._load_settings_fields()
        self.setting_vars["name"].set("Новый профиль")

    def clone_profile(self):
        try:
            profile = self._collect_profile()
            profile["id"] = f"profile-{datetime.now().strftime('%Y%m%d%H%M%S')}"
            profile["name"] = f"{profile['name']} — копия"
            self.storage.save_profile(profile)
            self.active_profile = profile
            self._refresh_profile_combo()
            self._load_settings_fields()
            messagebox.showinfo("Профили", "Профиль скопирован.")
        except Exception as exc:
            messagebox.showerror("Профили", str(exc))

    def delete_profile(self):
        profiles = self.storage.get_profiles()
        if len(profiles) <= 1:
            messagebox.showwarning("Профили", "Нельзя удалить последний профиль.")
            return
        if not messagebox.askyesno("Удалить профиль", f"Удалить профиль '{self.active_profile.get('name')}'?"):
            return
        self.storage.delete_profile(self.active_profile["id"])
        self.active_profile = self.storage.get_profiles()[0]
        self._refresh_profile_combo()
        self._load_settings_fields()

    def apply_preset(self, name: str):
        preset = PRESETS[name]
        self.active_profile = {**self.active_profile, **preset}
        self.storage.save_profile(self.active_profile)
        self._refresh_profile_combo()
        if self.current_page == "settings":
            self._load_settings_fields()
        self.storage.log("INFO", "PRESET", f"Применён профиль нагрузки: {name}", {"preset": preset, "profile": self.active_profile.get("name")})
        self.connection_label.configure(text=f"● Пресет: {name}", foreground=GREEN)
        messagebox.showinfo("Профиль нагрузки", f"Применён пресет «{name}».\n\nОн меняет компромисс между ресурсами и лимитами вывода/контекста. Более тяжёлый пресет не гарантирует более качественный ответ: результат зависит от модели, задачи и backend.")

    def test_connection(self):
        try:
            profile = self._collect_profile() if self.current_page == "settings" else dict(self.active_profile)
            result = LLMClient(profile).test_connection()
            self.connection_label.configure(text="● Подключение OK", foreground=GREEN)
            self.storage.log("INFO", "CONNECTION_TEST", result["message"], {"profile": {k: ("***" if k == "api_key" and v else v) for k, v in profile.items()}, "models": result.get("models", [])}, profile.get("name"))
            messagebox.showinfo("Проверка подключения", result["message"] + ("\n\n" + "\n".join(result.get("models", [])[:50]) if result.get("models") else ""))
        except Exception as exc:
            self.connection_label.configure(text="● Ошибка подключения", foreground=RED)
            self.storage.log("ERROR", "CONNECTION_TEST", str(exc), {"profile": self.active_profile.get("name")}, self.active_profile.get("name"))
            messagebox.showerror("Проверка подключения", str(exc))

    def close(self):
        try:
            self.storage.close()
        finally:
            self.root.destroy()
