#!/usr/bin/env python3
"""Simple desktop GUI (Tkinter) for the YouTube Vietnamese ASR Data Collection Pipeline.

Allows pasting YouTube URLs (videos, playlists, channels), picking basic options,
running pipeline.py automatically in the background, and viewing live logs.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk


APP_DIR = Path(__file__).resolve().parent
PIPELINE_SCRIPT = APP_DIR / "pipeline.py"


def _resolve_python_exe() -> str:
    """Prefer project .venv Python if present, otherwise fall back to sys.executable."""
    venv_py = APP_DIR / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


class DataCollectApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("YouTube Vietnamese ASR Data Collector → Lhotse")
        self.geometry("860x680")
        self.minsize(720, 560)

        self._proc: subprocess.Popen | None = None
        self._log_queue: queue.Queue[tuple[str, str]] = queue.Queue()
        self._temp_urls_file: Path | None = None

        self._setup_style()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll_logs)

    def _setup_style(self) -> None:
        style = ttk.Style(self)
        for theme in ("vista", "xpnative", "clam", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("Title.TLabel", font=("Segoe UI", 13, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 9), foreground="#555555")
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 6))

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=14)
        root.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(root)
        header.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            header,
            text="Thu thập & Chuẩn hóa Dữ liệu ASR Tiếng Việt",
            style="Title.TLabel",
        ).pack(anchor=tk.W)
        ttk.Label(
            header,
            text="YouTube → Demucs (tách vocals) → Silero VAD (<20s) → Verify CER → Lhotse CutSet (train/dev/test)",
            style="Subtitle.TLabel",
        ).pack(anchor=tk.W, pady=(2, 0))

        # URL input section
        url_frame = ttk.LabelFrame(root, text="Danh sách URL YouTube (mỗi dòng 1 link video / playlist / channel)", padding=10)
        url_frame.pack(fill=tk.BOTH, expand=False, pady=(0, 10))

        self.url_text = scrolledtext.ScrolledText(
            url_frame,
            height=6,
            font=("Consolas", 10),
            wrap=tk.NONE,
        )
        self.url_text.pack(fill=tk.BOTH, expand=True)

        url_btns = ttk.Frame(url_frame)
        url_btns.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(url_btns, text="Tải từ file .txt...", command=self._load_urls_file).pack(side=tk.LEFT)
        ttk.Button(url_btns, text="Dán từ Clipboard", command=self._paste_clipboard).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(url_btns, text="Xóa trắng", command=lambda: self.url_text.delete("1.0", tk.END)).pack(side=tk.RIGHT)

        # Settings section
        cfg_frame = ttk.LabelFrame(root, text="Cấu hình nhanh", padding=10)
        cfg_frame.pack(fill=tk.X, pady=(0, 10))
        cfg_frame.columnconfigure(1, weight=1)

        # Row 0: Output dir
        ttk.Label(cfg_frame, text="Thư mục đầu ra:").grid(row=0, column=0, sticky=tk.W, pady=4, padx=(0, 8))
        self.output_dir_var = tk.StringVar(value=str(APP_DIR / "dataset_out"))
        ttk.Entry(cfg_frame, textvariable=self.output_dir_var).grid(row=0, column=1, columnspan=3, sticky=tk.EW, pady=4)
        ttk.Button(cfg_frame, text="Chọn...", command=self._browse_output_dir).grid(row=0, column=4, padx=(6, 0), pady=4)

        # Row 1: Verifier backend & Max CER
        ttk.Label(cfg_frame, text="Model đối chiếu:").grid(row=1, column=0, sticky=tk.W, pady=4, padx=(0, 8))
        self.backend_var = tk.StringVar(value="sherpa_onnx")
        backend_cb = ttk.Combobox(
            cfg_frame,
            textvariable=self.backend_var,
            values=["sherpa_onnx", "faster_whisper"],
            state="readonly",
            width=18,
        )
        backend_cb.grid(row=1, column=1, sticky=tk.W, pady=4)

        ttk.Label(cfg_frame, text="Ngưỡng CER tối đa:").grid(row=1, column=2, sticky=tk.E, pady=4, padx=(16, 6))
        self.max_cer_var = tk.StringVar(value="0.15")
        ttk.Entry(cfg_frame, textvariable=self.max_cer_var, width=8).grid(row=1, column=3, sticky=tk.W, pady=4)

        # Row 2: Checkboxes
        opts_row = ttk.Frame(cfg_frame)
        opts_row.grid(row=2, column=0, columnspan=5, sticky=tk.W, pady=(6, 0))

        self.use_demucs_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            opts_row,
            text="Tách nhạc nền BGM/SFX bằng Demucs (htdemucs)",
            variable=self.use_demucs_var,
        ).pack(side=tk.LEFT, padx=(0, 16))

        self.allow_auto_sub_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            opts_row,
            text="Cho phép phụ đề tự động gốc (Auto-caption)",
            variable=self.allow_auto_sub_var,
        ).pack(side=tk.LEFT)

        opts_row2 = ttk.Frame(cfg_frame)
        opts_row2.grid(row=3, column=0, columnspan=5, sticky=tk.W, pady=(4, 0))
        self.asr_fallback_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            opts_row2,
            text="Tự dùng model ASR tạo transcript nếu video không có phụ đề",
            variable=self.asr_fallback_var,
        ).pack(side=tk.LEFT)

        # Action bar
        action_bar = ttk.Frame(root)
        action_bar.pack(fill=tk.X, pady=(0, 8))

        self.start_btn = ttk.Button(
            action_bar,
            text="▶ Bắt đầu xử lý",
            style="Primary.TButton",
            command=self._start_pipeline,
        )
        self.start_btn.pack(side=tk.LEFT)

        self.stop_btn = ttk.Button(
            action_bar,
            text="■ Dừng",
            command=self._stop_pipeline,
            state=tk.DISABLED,
        )
        self.stop_btn.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Button(
            action_bar,
            text="📂 Mở thư mục kết quả",
            command=self._open_output_dir,
        ).pack(side=tk.RIGHT)

        # Status & progress bar
        status_frame = ttk.Frame(root)
        status_frame.pack(fill=tk.X, pady=(0, 8))
        self.status_var = tk.StringVar(value="Sẵn sàng — nhập link YouTube và bấm Bắt đầu xử lý.")
        ttk.Label(status_frame, textvariable=self.status_var).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_frame, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT)

        # Log console
        log_frame = ttk.LabelFrame(root, text="Nhật ký xử lý trực tiếp", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            font=("Consolas", 9),
            bg="#1e1e1e",
            fg="#e6e6e6",
            insertbackground="#ffffff",
            state=tk.DISABLED,
            wrap=tk.WORD,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _load_urls_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn file danh sách URL (.txt)",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        content = Path(path).read_text(encoding="utf-8", errors="replace").strip()
        if content:
            existing = self.url_text.get("1.0", tk.END).strip()
            prefix = "\n" if existing else ""
            self.url_text.insert(tk.END, f"{prefix}{content}\n")

    def _paste_clipboard(self) -> None:
        try:
            clip = self.clipboard_get().strip()
        except tk.TclError:
            return
        if clip:
            existing = self.url_text.get("1.0", tk.END).strip()
            prefix = "\n" if existing else ""
            self.url_text.insert(tk.END, f"{prefix}{clip}\n")

    def _browse_output_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Chọn thư mục lưu kết quả")
        if chosen:
            self.output_dir_var.set(chosen)

    def _open_output_dir(self) -> None:
        out_dir = Path(self.output_dir_var.get().strip() or (APP_DIR / "dataset_out"))
        target = out_dir / "05_lhotse" if (out_dir / "05_lhotse").exists() else out_dir
        target.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(target))
        else:
            subprocess.Popen(["xdg-open", str(target)])

    # ------------------------------------------------------------------
    # Pipeline execution
    # ------------------------------------------------------------------

    def _start_pipeline(self) -> None:
        if self._proc is not None:
            return

        raw_lines = self.url_text.get("1.0", tk.END).splitlines()
        urls = [line.strip() for line in raw_lines if line.strip() and not line.strip().startswith("#")]
        if not urls:
            messagebox.showwarning("Thiếu URL", "Vui lòng nhập ít nhất 1 đường link YouTube.")
            return

        try:
            max_cer = float(self.max_cer_var.get().strip())
            if not (0.0 < max_cer <= 1.0):
                raise ValueError
        except ValueError:
            messagebox.showerror("Giá trị không hợp lệ", "Ngưỡng CER tối đa phải là số trong khoảng (0, 1], ví dụ 0.15.")
            return

        out_dir = self.output_dir_var.get().strip() or str(APP_DIR / "dataset_out")

        # Write URLs to a temporary file so long lists never hit Windows command-line limits
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            prefix="yt_urls_",
            encoding="utf-8",
            delete=False,
        )
        tmp.write("\n".join(urls) + "\n")
        tmp.close()
        self._temp_urls_file = Path(tmp.name)

        cmd = [
            _resolve_python_exe(),
            "-u",
            str(PIPELINE_SCRIPT),
            "--urls-file",
            str(self._temp_urls_file),
            "--output-dir",
            out_dir,
            "--verifier-backend",
            self.backend_var.get(),
            "--max-cer",
            str(max_cer),
        ]
        if not self.use_demucs_var.get():
            cmd.append("--no-demucs")
        if self.allow_auto_sub_var.get():
            cmd.append("--allow-auto-captions")
        if not self.asr_fallback_var.get():
            cmd.append("--no-asr-fallback")

        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

        self._append_log(f"Lệnh thực thi: {' '.join(cmd)}\n" + "=" * 72 + "\n")
        self.status_var.set(f"Đang xử lý {len(urls)} URL...")
        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.progress.start(12)

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        def _worker() -> None:
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=str(APP_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    creationflags=creationflags,
                )
                assert self._proc.stdout is not None
                for line in self._proc.stdout:
                    self._log_queue.put(("log", line))
                rc = self._proc.wait()
                self._log_queue.put(("done", str(rc)))
            except Exception as exc:
                self._log_queue.put(("log", f"\n[LỖI] {exc}\n"))
                self._log_queue.put(("done", "1"))

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_pipeline(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._append_log("\n>>> Đang dừng tiến trình theo yêu cầu người dùng...\n")
            try:
                self._proc.terminate()
            except Exception:
                pass

    def _poll_logs(self) -> None:
        try:
            while True:
                kind, payload = self._log_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "done":
                    self._on_finished(int(payload))
        except queue.Empty:
            pass
        self.after(100, self._poll_logs)

    def _on_finished(self, return_code: int) -> None:
        self._proc = None
        self.progress.stop()
        self.start_btn.configure(state=tk.NORMAL)
        self.stop_btn.configure(state=tk.DISABLED)

        if self._temp_urls_file and self._temp_urls_file.exists():
            try:
                self._temp_urls_file.unlink()
            except OSError:
                pass
            self._temp_urls_file = None

        if return_code == 0:
            self.status_var.set("Hoàn tất! Đã xuất Lhotse CutSets (cuts_train/dev/test.jsonl.gz).")
            self._append_log("\n=== HOÀN TẤT THÀNH CÔNG ===\n")
            messagebox.showinfo(
                "Hoàn tất",
                "Đã xử lý và chuẩn hóa dữ liệu xong!\nBạn có thể bấm 'Mở thư mục kết quả' để xem các file CutSet.",
            )
        else:
            self.status_var.set(f"Kết thúc với mã lỗi {return_code}. Kiểm tra nhật ký bên dưới.")
            self._append_log(f"\n=== KẾT THÚC (exit code = {return_code}) ===\n")

    def _on_close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            if not messagebox.askyesno("Đang xử lý", "Pipeline đang chạy. Bạn có chắc muốn dừng và thoát?"):
                return
            self._stop_pipeline()
        self.destroy()


if __name__ == "__main__":
    app = DataCollectApp()
    app.mainloop()
