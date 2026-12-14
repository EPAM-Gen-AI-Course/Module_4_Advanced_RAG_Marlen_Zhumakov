import tkinter as tk
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from dotenv import load_dotenv

from .rag import answer_question
from .store import SEARCH_LIMIT


class FairytaleWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.question = tk.StringVar()
        self.status = tk.StringVar(value="Введи вопрос на русском или английском.")
        self.scenes: dict[str, dict] = {}
        self.pending: SimpleQueue | None = None

        root.title("Aldar Kose RAG — вопросы по сказке")
        root.geometry("1040x680")
        root.minsize(760, 500)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f3efe1")
        style.configure("TLabel", background="#f3efe1", foreground="#22322a", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Georgia", 25, "bold"), foreground="#234a3b")
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Ask.TButton", background="#234a3b", foreground="#ffffff", padding=(14, 7))
        style.map("Ask.TButton", background=[("active", "#30634f"), ("disabled", "#aab6ae")])
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9))

        content = ttk.Frame(root, padding=(24, 18))
        content.pack(fill="both", expand=True)
        ttk.Label(content, text="Aldar Kose’s Magic Coat", style="Title.TLabel").pack(anchor="w", pady=(0, 16))
        ttk.Label(content, text="Вопрос по сказке", style="Section.TLabel").pack(anchor="w", pady=(0, 5))

        form = ttk.Frame(content)
        form.pack(fill="x", pady=(0, 16))
        self.entry = ttk.Entry(form, textvariable=self.question, font=("Segoe UI", 12))
        self.entry.pack(side="left", fill="x", expand=True, ipady=5)
        self.ask_button = ttk.Button(form, text="Ответить", style="Ask.TButton", command=self.ask)
        self.ask_button.pack(side="left", padx=(8, 0))
        self.entry.bind("<Return>", lambda _event: self.ask())
        self.entry.focus_set()

        panels = ttk.Panedwindow(content, orient="horizontal")
        panels.pack(fill="both", expand=True)
        response = ttk.Frame(panels, padding=(0, 0, 10, 0))
        evidence = ttk.Frame(panels, padding=(10, 0, 0, 0))
        panels.add(response, weight=3)
        panels.add(evidence, weight=2)
        ttk.Label(response, text="Ответ", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        self.response = self.text_panel(response)
        ttk.Label(evidence, text="Найденные сцены", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        self.sources = ttk.Treeview(
            evidence, columns=("scene", "score"), show="headings", height=SEARCH_LIMIT, selectmode="browse"
        )
        self.sources.heading("scene", text="Сцена")
        self.sources.heading("score", text="Близость")
        self.sources.column("scene", width=255, minwidth=145)
        self.sources.column("score", width=78, minwidth=72, anchor="e", stretch=False)
        self.sources.pack(fill="x", pady=(0, 8))
        self.sources.bind("<<TreeviewSelect>>", self.show_excerpt)
        self.excerpt = self.text_panel(evidence)
        ttk.Label(content, textvariable=self.status, wraplength=690).pack(anchor="w", fill="x", pady=(10, 0))

    @staticmethod
    def text_panel(parent: ttk.Frame) -> ScrolledText:
        panel = ScrolledText(
            parent, height=4, width=30, padx=12, pady=10, wrap="word", relief="flat",
            state="disabled", background="#fffdf6", foreground="#22322a", font=("Segoe UI", 11),
        )
        panel.pack(fill="both", expand=True)
        return panel

    @staticmethod
    def display(panel: ScrolledText, value: str) -> None:
        panel.configure(state="normal")
        panel.delete("1.0", "end")
        panel.insert("1.0", value)
        panel.configure(state="disabled")

    def ask(self) -> None:
        if self.pending is not None:
            return
        question = self.question.get().strip()
        if not question:
            self.status.set("Введи вопрос по сказке.")
            self.entry.focus_set()
            return
        self.entry.state(["disabled"])
        self.ask_button.state(["disabled"])
        self.status.set("Ищу сцены и готовлю ответ…")
        self.display(self.response, "")
        self.display(self.excerpt, "")
        self.sources.delete(*self.sources.get_children())
        result = SimpleQueue()
        self.pending = result

        def work() -> None:
            try:
                result.put((answer_question(question), None))
            except Exception as error:
                result.put((None, error))

        Thread(target=work, daemon=True).start()
        self.root.after(80, self.show_result)

    def show_result(self) -> None:
        if self.pending is None:
            return
        try:
            result, error = self.pending.get_nowait()
        except Empty:
            self.root.after(80, self.show_result)
            return
        self.pending = None
        self.entry.state(["!disabled"])
        self.ask_button.state(["!disabled"])
        if error is not None:
            self.status.set(str(error))
            return

        response, scenes = result
        self.display(self.response, response)
        self.scenes = {scene["id"]: scene for scene in scenes}
        for scene in scenes:
            title = f"[{scene['id']}] {scene['title']}"
            self.sources.insert("", "end", iid=scene["id"], values=(title, f"{scene['score']:.3f}"))
        selected = next((scene_id for scene_id in self.scenes if f"[{scene_id}]" in response), scenes[0]["id"])
        self.sources.selection_set(selected)
        self.show_excerpt()
        self.status.set("Выбери сцену, чтобы прочитать отрывок из сказки.")

    def show_excerpt(self, _event=None) -> None:
        selection = self.sources.selection()
        if selection:
            scene = self.scenes[selection[0]]
            reference = f"{scene['source']}, абзацы {scene['paragraph_start']}–{scene['paragraph_end']}"
            self.display(self.excerpt, f"[{scene['id']}] {scene['title']}\n{reference}\n\n{scene['text']}")


def main() -> None:
    load_dotenv()
    root = tk.Tk()
    FairytaleWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
