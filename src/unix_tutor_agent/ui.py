import queue
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext
from urllib import error as urlerror
from urllib import request as urlrequest

from agents import SQLiteSession

from .agent import build_agent, run_turn
from .config import Settings, load_settings
from .db import HistoryStore
from .guardrails import GuardrailStore
from .tools import ToolContext, configure_tool_context


class AgentBackend:
    def __init__(
        self,
        settings: Settings,
        workspace_root: Path,
        guardrail_store: GuardrailStore,
        confirmation_callback,
        event_callback,
    ) -> None:
        self.settings = settings
        self.workspace_root = workspace_root
        self._event_callback = event_callback

        history_store = HistoryStore(settings.history_db_path)
        configure_tool_context(
            ToolContext(
                workspace_root=workspace_root,
                history_store=history_store,
                confirmation_callback=confirmation_callback,
                event_callback=event_callback,
                blocked_paths_provider=guardrail_store.blocked_paths,
            )
        )

        self.agent = build_agent(
            model=settings.model,
            api_key=settings.api_key,
            base_url=settings.base_url,
            soft_constraints=guardrail_store.soft_constraints(),
        )
        self.session = SQLiteSession(
            session_id="unix-tutor-ui",
            db_path=str(settings.history_db_path),
        )

    def refresh_soft_constraints(self, soft_constraints: list[str]) -> None:
        self.agent = build_agent(
            model=self.settings.model,
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            soft_constraints=soft_constraints,
        )

    def send_message(self, user_text: str, on_result, on_error) -> None:
        def worker() -> None:
            try:
                self._event_callback(f"Running turn for input: {user_text}")
                response = run_turn(self.agent, user_text, self.session)
                on_result(response)
            except Exception as exc:  # noqa: BLE001
                on_error(str(exc))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()


class UnixAgentUI:
    def __init__(self, root: tk.Tk, settings: Settings) -> None:
        self.root = root
        self.settings = settings
        self.workspace_root = Path.cwd().resolve()
        self.guardrail_store = GuardrailStore(settings.app_support_dir, self.workspace_root)
        self._ui_queue: queue.Queue = queue.Queue()
        self._confirmation_lock = threading.Lock()
        self._ollama_reachable = False
        self._busy = False
        self._shown_setup_hint = False
        self._backend_ready = False
        self._backend_error: str | None = None

        self.root.title("UNIX Agent")
        self.root.geometry("980x680")

        self.status_var = tk.StringVar(value="Starting...")
        self.model_var = tk.StringVar(value=f"Model: {settings.model}")
        self.endpoint_var = tk.StringVar(value=f"Endpoint: {settings.base_url}")

        self._build_layout()
        self.backend: AgentBackend | None = None

        self._append_system("UNIX Agent UI ready.")
        self._append_system(f"Workspace: {self.workspace_root}")
        self._append_system(f"Config file: {settings.env_path}")
        self._append_system(
            f"Hard guardrails enabled for {len(self.guardrail_store.blocked_paths())} blocked path(s)."
        )
        self._append_system("Initializing backend and checking local model service in the background...")
        self._set_busy(True)
        self._refresh_input_controls()
        self.root.after(0, self._initialize_background_services)
        self.root.after(60, self._drain_ui_queue)

    def _build_layout(self) -> None:
        header = tk.Frame(self.root, padx=10, pady=8)
        header.pack(fill=tk.X)

        tk.Label(header, textvariable=self.model_var, anchor="w").pack(fill=tk.X)
        tk.Label(header, textvariable=self.endpoint_var, anchor="w").pack(fill=tk.X)

        status_row = tk.Frame(header)
        status_row.pack(fill=tk.X, pady=(6, 0))
        self.status_label = tk.Label(status_row, textvariable=self.status_var, fg="#885500")
        self.status_label.pack(side=tk.LEFT)
        tk.Button(status_row, text="Setup Ollama", command=self._show_ollama_setup).pack(
            side=tk.RIGHT, padx=(8, 0)
        )
        tk.Button(status_row, text="Guardrails", command=self._open_guardrails_manager).pack(
            side=tk.RIGHT, padx=(8, 0)
        )
        tk.Button(status_row, text="Check Ollama", command=self._check_ollama_status).pack(
            side=tk.RIGHT
        )

        body = tk.Frame(self.root, padx=10, pady=8)
        body.pack(fill=tk.BOTH, expand=True)

        self.chat = scrolledtext.ScrolledText(body, wrap=tk.WORD, state=tk.DISABLED)
        self.chat.pack(fill=tk.BOTH, expand=True)

        controls = tk.Frame(self.root, padx=10, pady=8)
        controls.pack(fill=tk.X)

        self.input_var = tk.StringVar()
        self.input_entry = tk.Entry(controls, textvariable=self.input_var)
        self.input_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.input_entry.bind("<Return>", lambda _: self._on_send())

        self.send_button = tk.Button(controls, text="Send", command=self._on_send)
        self.send_button.pack(side=tk.LEFT, padx=(8, 0))

        self.show_debug = tk.BooleanVar(value=False)
        tk.Checkbutton(
            controls,
            text="Developer Log",
            variable=self.show_debug,
            command=self._toggle_debug,
        ).pack(side=tk.LEFT, padx=(10, 0))

        self.debug = scrolledtext.ScrolledText(
            self.root,
            wrap=tk.WORD,
            height=10,
            state=tk.DISABLED,
            bg="#f6f6f6",
        )

    def _toggle_debug(self) -> None:
        if self.show_debug.get():
            self.debug.pack(fill=tk.BOTH, padx=10, pady=(0, 10))
        else:
            self.debug.pack_forget()

    def _append_chat(self, prefix: str, message: str) -> None:
        self.chat.configure(state=tk.NORMAL)
        self.chat.insert(tk.END, f"{prefix}: {message}\n\n")
        self.chat.see(tk.END)
        self.chat.configure(state=tk.DISABLED)

    def _append_debug(self, message: str) -> None:
        if not self.show_debug.get():
            return
        self.debug.configure(state=tk.NORMAL)
        self.debug.insert(tk.END, f"{message}\n")
        self.debug.see(tk.END)
        self.debug.configure(state=tk.DISABLED)

    def _append_system(self, message: str) -> None:
        self._append_chat("System", message)

    def _append_user(self, message: str) -> None:
        self._append_chat("You", message)

    def _append_agent(self, message: str) -> None:
        self._append_chat("Agent", message)

    def _on_send(self) -> None:
        if not self._backend_ready:
            messagebox.showinfo("Still starting", "The app is still initializing. Please wait a moment and try again.")
            return

        if not self._ollama_reachable:
            self._show_ollama_setup()
            return

        user_text = self.input_var.get().strip()
        if not user_text:
            return

        self.input_var.set("")
        self._append_user(user_text)
        self._set_busy(True)

        assert self.backend is not None
        self.backend.send_message(
            user_text=user_text,
            on_result=lambda text: self._enqueue_ui(self._handle_agent_response, text),
            on_error=lambda err: self._enqueue_ui(self._handle_agent_error, err),
        )

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh_input_controls()
        if not busy and self._ollama_reachable and self._backend_ready:
            self.input_entry.focus_set()

    def _refresh_input_controls(self) -> None:
        enabled = self._ollama_reachable and not self._busy and self._backend_ready
        state = tk.NORMAL if enabled else tk.DISABLED
        self.send_button.configure(state=state)
        self.input_entry.configure(state=state)

    def _initialize_background_services(self) -> None:
        def worker() -> None:
            try:
                backend = AgentBackend(
                    settings=self.settings,
                    workspace_root=self.workspace_root,
                    guardrail_store=self.guardrail_store,
                    confirmation_callback=self._confirm_from_ui,
                    event_callback=self._on_backend_event,
                )
                self._enqueue_ui(self._finish_backend_initialization, backend)
            except Exception as exc:  # noqa: BLE001
                self._enqueue_ui(self._handle_backend_initialization_error, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_backend_initialization(self, backend: AgentBackend) -> None:
        self.backend = backend
        self._backend_ready = True
        self._append_system("Backend ready.")
        self._append_system("Checking local model service availability...")
        self._check_ollama_status()
        self._set_busy(False)

    def _handle_backend_initialization_error(self, message: str) -> None:
        self._backend_error = message
        self._append_chat("Error", f"Failed to initialize backend: {message}")
        self.status_var.set("Initialization failed.")
        self.status_label.configure(fg="#b00")
        self._set_busy(False)

    def _handle_agent_response(self, text: str) -> None:
        self._append_agent(text)
        self._set_busy(False)

    def _handle_agent_error(self, message: str) -> None:
        self._append_chat("Error", message)
        self._set_busy(False)

    def _check_ollama_status(self) -> None:
        tags_url = self.settings.base_url.rstrip("/")
        if tags_url.endswith("/v1"):
            tags_url = tags_url[:-3]
        tags_url = f"{tags_url}/api/tags"

        try:
            with urlrequest.urlopen(tags_url, timeout=3) as resp:
                if resp.status == 200:
                    self._ollama_reachable = True
                    self.status_var.set("Ollama reachable. You can start chatting.")
                    self.status_label.configure(fg="#0b5")
                else:
                    self._ollama_reachable = False
                    self.status_var.set(f"Ollama check returned status {resp.status}")
                    self.status_label.configure(fg="#885500")
        except (urlerror.URLError, TimeoutError):
            self._ollama_reachable = False
            self.status_var.set("Ollama not reachable. Click Setup Ollama.")
            self.status_label.configure(fg="#885500")
            if not self._shown_setup_hint:
                self._append_system(
                    "Ollama is required for local LLM responses. Click 'Setup Ollama' for a quick setup guide."
                )
                self._shown_setup_hint = True

        self._refresh_input_controls()

    def _show_ollama_setup(self) -> None:
        instructions = (
            "Ollama setup (about 2-3 minutes):\n\n"
            "1. Install Ollama for macOS from ollama.com/download/mac\n"
            "2. Start Ollama app once from Applications\n"
            "3. In Terminal run: ollama pull qwen2.5:7b\n"
            "4. Keep Ollama running and click 'Check Ollama'\n\n"
            "Tip: if 'ollama' command is not found, restart Terminal after installing."
        )
        open_download = messagebox.askyesno(
            "Setup Ollama",
            f"{instructions}\n\nOpen Ollama download page now?",
        )
        if open_download:
            webbrowser.open("https://ollama.com/download/mac")

    def _refresh_blocked_paths_list(self, listbox: tk.Listbox) -> None:
        listbox.delete(0, tk.END)
        for path in self.guardrail_store.blocked_paths_as_strings():
            listbox.insert(tk.END, path)

    def _add_blocked_folder(self, listbox: tk.Listbox) -> None:
        selected = filedialog.askdirectory(initialdir=str(self.workspace_root))
        if not selected:
            return
        ok, msg = self.guardrail_store.add_blocked_path(selected)
        if ok:
            self._append_system(msg)
            self._refresh_blocked_paths_list(listbox)
            return
        messagebox.showwarning("Guardrails", msg)

    def _add_blocked_file(self, listbox: tk.Listbox) -> None:
        selected = filedialog.askopenfilename(initialdir=str(self.workspace_root))
        if not selected:
            return
        ok, msg = self.guardrail_store.add_blocked_path(selected)
        if ok:
            self._append_system(msg)
            self._refresh_blocked_paths_list(listbox)
            return
        messagebox.showwarning("Guardrails", msg)

    def _remove_selected_blocked_path(self, listbox: tk.Listbox) -> None:
        selection = listbox.curselection()
        if not selection:
            messagebox.showinfo("Guardrails", "Select a blocked path to remove.")
            return

        selected_path = str(listbox.get(selection[0]))
        ok, msg = self.guardrail_store.remove_blocked_path(selected_path)
        if ok:
            self._append_system(msg)
            self._refresh_blocked_paths_list(listbox)
            return
        messagebox.showwarning("Guardrails", msg)

    def _save_soft_constraints(self, widget: scrolledtext.ScrolledText) -> None:
        content = widget.get("1.0", tk.END)
        self.guardrail_store.save_soft_constraints_from_text(content)
        if self.backend is not None:
            self.backend.refresh_soft_constraints(self.guardrail_store.soft_constraints())
        self._append_system("Saved soft guardrails and refreshed agent guidance.")
        messagebox.showinfo("Guardrails", "Soft guardrails saved.")

    def _open_guardrails_manager(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Guardrails Manager")
        window.geometry("760x520")
        window.transient(self.root)

        intro = (
            "Hard constraints are always enforced by tools and cannot be bypassed by prompts.\n"
            "Soft constraints are guidance notes for the assistant and may still require your review."
        )
        tk.Label(window, text=intro, justify=tk.LEFT, anchor="w").pack(
            fill=tk.X, padx=12, pady=(12, 8)
        )

        hard_frame = tk.LabelFrame(window, text="Hard Constraints: Blocked Paths", padx=10, pady=10)
        hard_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))

        blocked_list = tk.Listbox(hard_frame, height=10)
        blocked_list.pack(fill=tk.BOTH, expand=True)
        self._refresh_blocked_paths_list(blocked_list)

        hard_buttons = tk.Frame(hard_frame)
        hard_buttons.pack(fill=tk.X, pady=(8, 0))
        tk.Button(
            hard_buttons,
            text="Add Folder",
            command=lambda: self._add_blocked_folder(blocked_list),
        ).pack(side=tk.LEFT)
        tk.Button(
            hard_buttons,
            text="Add File",
            command=lambda: self._add_blocked_file(blocked_list),
        ).pack(side=tk.LEFT, padx=(8, 0))
        tk.Button(
            hard_buttons,
            text="Remove Selected",
            command=lambda: self._remove_selected_blocked_path(blocked_list),
        ).pack(side=tk.LEFT, padx=(8, 0))

        soft_frame = tk.LabelFrame(window, text="Soft Constraints (Guidance)", padx=10, pady=10)
        soft_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        soft_editor = scrolledtext.ScrolledText(soft_frame, height=7, wrap=tk.WORD)
        soft_editor.pack(fill=tk.BOTH, expand=True)
        soft_editor.insert(tk.END, "\n".join(self.guardrail_store.soft_constraints()))

        tk.Button(
            soft_frame,
            text="Save Soft Constraints",
            command=lambda: self._save_soft_constraints(soft_editor),
        ).pack(anchor="e", pady=(8, 0))

    def _confirm_from_ui(self, prompt: str, default_no: bool) -> bool:
        result = {"value": not default_no}
        event = threading.Event()

        def ask_user() -> None:
            self._append_debug(f"Confirmation requested: {prompt}")
            answer = messagebox.askyesno("Confirmation Required", prompt)
            result["value"] = bool(answer)
            self._append_debug(f"Confirmation response: {result['value']}")
            event.set()

        # Ensure only one modal prompt can be shown at a time.
        with self._confirmation_lock:
            self._enqueue_ui(ask_user)
            event.wait()
            return bool(result["value"])

    def _on_backend_event(self, message: str) -> None:
        if message.startswith("[history] "):
            self._enqueue_ui(self._append_system, message[len("[history] "):])
        self._enqueue_ui(self._append_debug, message)

    def _enqueue_ui(self, fn, *args) -> None:
        self._ui_queue.put((fn, args))

    def _drain_ui_queue(self) -> None:
        while True:
            try:
                fn, args = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            fn(*args)
        self.root.after(60, self._drain_ui_queue)


def run_ui() -> None:
    settings = load_settings()

    root = tk.Tk()
    app = UnixAgentUI(root, settings)
    app._set_busy(False)
    root.mainloop()
