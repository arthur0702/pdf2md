"""Tkinter GUI for converting PDF files or folders to Markdown using PaddleOCR."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from converter import (
    ConvertConfig,
    ConvertSummary,
    PaddlePdfConverter,
    collect_pdf_files,
    detect_gpu_available,
)

MODE_OPTIONS = {
    "版面結構解析 (PPStructureV3 - 含表格/排版)": "structure",
    "快速純文字辨識 (PaddleOCR - 較快/模型小)": "ocr",
}

LANG_OPTIONS = {
    "中英文混合 (ch)": "ch",
    "簡體中文 (ch)": "ch",
    "繁體中文 (chinese_cht)": "chinese_cht",
    "英文 (en)": "en",
    "日文 (japan)": "japan",
}

DEVICE_OPTIONS = {
    "CPU（相容所有電腦）": "cpu",
    "GPU (CUDA，需 NVIDIA 顯卡與 GPU 版套件)": "gpu:0",
    "自動偵測 (Auto)": "auto",
}


class Pdf2MdApp:
    """Main GUI application window."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("PDF 轉 Markdown 工具 (PaddleOCR)")
        self.root.geometry("760x640")
        self.root.minsize(680, 560)

        self._queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._converter: PaddlePdfConverter | None = None
        self._last_engine_key: tuple[str, str, str, bool, bool] | None = None

        self._build_vars()
        self._build_ui()
        self._poll_queue()

    def _build_vars(self) -> None:
        self.input_path_var = tk.StringVar()
        self.output_dir_var = tk.StringVar()
        self.recursive_var = tk.BooleanVar(value=False)

        self.mode_label_var = tk.StringVar(value=next(iter(MODE_OPTIONS)))
        self.lang_label_var = tk.StringVar(value=next(iter(LANG_OPTIONS)))
        self.device_label_var = tk.StringVar(value=next(iter(DEVICE_OPTIONS)))
        self.dpi_var = tk.IntVar(value=150)

        self.separator_var = tk.BooleanVar(value=True)
        self.overwrite_var = tk.BooleanVar(value=True)
        self.table_rec_var = tk.BooleanVar(value=True)
        self.formula_rec_var = tk.BooleanVar(value=False)

        self.status_var = tk.StringVar(value="就緒，請選擇輸入的 PDF 檔案或資料夾與輸出資料夾。")
        self.file_progress_var = tk.DoubleVar(value=0.0)
        self.page_progress_var = tk.DoubleVar(value=0.0)

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        # --- 1. 輸入與輸出路徑 ---
        io_frame = ttk.LabelFrame(main, text="檔案與資料夾設定", padding=10)
        io_frame.pack(fill=tk.X, pady=(0, 10))
        io_frame.columnconfigure(1, weight=1)

        ttk.Label(io_frame, text="輸入來源：").grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(io_frame, textvariable=self.input_path_var).grid(
            row=0, column=1, sticky=tk.EW, padx=(4, 6), pady=4
        )
        btn_in_box = ttk.Frame(io_frame)
        btn_in_box.grid(row=0, column=2, sticky=tk.E, pady=4)
        ttk.Button(btn_in_box, text="選擇檔案...", command=self._browse_input_file).pack(
            side=tk.LEFT, padx=(0, 4)
        )
        ttk.Button(btn_in_box, text="選擇資料夾...", command=self._browse_input_dir).pack(
            side=tk.LEFT
        )

        ttk.Checkbutton(
            io_frame,
            text="包含子資料夾中的 PDF（輸入為資料夾時適用）",
            variable=self.recursive_var,
        ).grid(row=1, column=1, columnspan=2, sticky=tk.W, padx=4, pady=(0, 6))

        ttk.Label(io_frame, text="輸出資料夾：").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Entry(io_frame, textvariable=self.output_dir_var).grid(
            row=2, column=1, sticky=tk.EW, padx=(4, 6), pady=4
        )
        ttk.Button(io_frame, text="瀏覽資料夾...", command=self._browse_output_dir).grid(
            row=2, column=2, sticky=tk.EW, pady=4
        )

        # --- 2. OCR 參數設定 ---
        opt_frame = ttk.LabelFrame(main, text="OCR 與輸出選項", padding=10)
        opt_frame.pack(fill=tk.X, pady=(0, 10))
        opt_frame.columnconfigure(1, weight=1)
        opt_frame.columnconfigure(3, weight=1)

        ttk.Label(opt_frame, text="辨識模式：").grid(row=0, column=0, sticky=tk.W, pady=4)
        mode_combo = ttk.Combobox(
            opt_frame,
            textvariable=self.mode_label_var,
            values=list(MODE_OPTIONS.keys()),
            state="readonly",
        )
        mode_combo.grid(row=0, column=1, columnspan=3, sticky=tk.EW, padx=4, pady=4)
        mode_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_mode_widgets())

        ttk.Label(opt_frame, text="辨識語言：").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Combobox(
            opt_frame,
            textvariable=self.lang_label_var,
            values=list(LANG_OPTIONS.keys()),
            state="readonly",
        ).grid(row=1, column=1, sticky=tk.EW, padx=(4, 12), pady=4)

        ttk.Label(opt_frame, text="渲染 DPI：").grid(row=1, column=2, sticky=tk.W, pady=4)
        ttk.Combobox(
            opt_frame,
            textvariable=self.dpi_var,
            values=[100, 150, 200, 300],
            state="readonly",
            width=10,
        ).grid(row=1, column=3, sticky=tk.W, padx=4, pady=4)

        ttk.Label(opt_frame, text="運算裝置：").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Combobox(
            opt_frame,
            textvariable=self.device_label_var,
            values=list(DEVICE_OPTIONS.keys()),
            state="readonly",
        ).grid(row=2, column=1, columnspan=3, sticky=tk.EW, padx=4, pady=4)

        chk_row = ttk.Frame(opt_frame)
        chk_row.grid(row=3, column=0, columnspan=4, sticky=tk.W, pady=(6, 0))
        ttk.Checkbutton(chk_row, text="每頁加入分隔線 (---)", variable=self.separator_var).pack(
            side=tk.LEFT, padx=(0, 14)
        )
        ttk.Checkbutton(chk_row, text="覆蓋已存在的 MD 檔", variable=self.overwrite_var).pack(
            side=tk.LEFT, padx=(0, 14)
        )
        self.table_chk = ttk.Checkbutton(
            chk_row, text="辨識表格", variable=self.table_rec_var
        )
        self.table_chk.pack(side=tk.LEFT, padx=(0, 14))
        self.formula_chk = ttk.Checkbutton(
            chk_row, text="辨識數學公式", variable=self.formula_rec_var
        )
        self.formula_chk.pack(side=tk.LEFT)

        # --- 3. 操作按鈕 ---
        action_frame = ttk.Frame(main)
        action_frame.pack(fill=tk.X, pady=(0, 10))

        self.start_btn = ttk.Button(
            action_frame, text="開始轉換", command=self._start_conversion
        )
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.stop_btn = ttk.Button(
            action_frame, text="停止轉換", command=self._stop_conversion, state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(
            action_frame, text="開啟輸出資料夾", command=self._open_output_dir
        ).pack(side=tk.RIGHT)

        # --- 4. 進度條 ---
        prog_frame = ttk.LabelFrame(main, text="轉換進度", padding=10)
        prog_frame.pack(fill=tk.X, pady=(0, 10))
        prog_frame.columnconfigure(1, weight=1)

        ttk.Label(prog_frame, textvariable=self.status_var).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 6)
        )

        ttk.Label(prog_frame, text="整體檔案進度：").grid(row=1, column=0, sticky=tk.W, pady=2)
        ttk.Progressbar(
            prog_frame, variable=self.file_progress_var, maximum=100.0
        ).grid(row=1, column=1, sticky=tk.EW, padx=(6, 0), pady=2)

        ttk.Label(prog_frame, text="目前頁面進度：").grid(row=2, column=0, sticky=tk.W, pady=2)
        ttk.Progressbar(
            prog_frame, variable=self.page_progress_var, maximum=100.0
        ).grid(row=2, column=1, sticky=tk.EW, padx=(6, 0), pady=2)

        # --- 5. 執行日誌 ---
        log_frame = ttk.LabelFrame(main, text="執行日誌", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = ScrolledText(log_frame, height=12, state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        self._sync_mode_widgets()

    def _sync_mode_widgets(self) -> None:
        mode = MODE_OPTIONS[self.mode_label_var.get()]
        state = tk.NORMAL if mode == "structure" else tk.DISABLED
        self.table_chk.config(state=state)
        self.formula_chk.config(state=state)

    def _browse_input_file(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇要轉換的 PDF 檔案",
            filetypes=[("PDF 檔案", "*.pdf"), ("所有檔案", "*.*")],
        )
        if path:
            self.input_path_var.set(path)
            if not self.output_dir_var.get().strip():
                self.output_dir_var.set(str(Path(path).parent / "md_output"))

    def _browse_input_dir(self) -> None:
        path = filedialog.askdirectory(title="選擇包含 PDF 檔案的資料夾")
        if path:
            self.input_path_var.set(path)
            if not self.output_dir_var.get().strip():
                self.output_dir_var.set(str(Path(path) / "md_output"))

    def _browse_output_dir(self) -> None:
        path = filedialog.askdirectory(title="選擇輸出 Markdown 的資料夾")
        if path:
            self.output_dir_var.set(path)

    def _open_output_dir(self) -> None:
        out_str = self.output_dir_var.get().strip()
        if not out_str:
            messagebox.showinfo("提示", "尚未設定輸出資料夾。")
            return
        out_path = Path(out_str)
        out_path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(out_path))

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _set_running_state(self, running: bool) -> None:
        self.start_btn.config(state=tk.DISABLED if running else tk.NORMAL)
        self.stop_btn.config(state=tk.NORMAL if running else tk.DISABLED)

    def _start_conversion(self) -> None:
        in_str = self.input_path_var.get().strip()
        out_str = self.output_dir_var.get().strip()

        if not in_str:
            messagebox.showwarning("缺少輸入", "請先選擇輸入的 PDF 檔案或資料夾。")
            return
        if not out_str:
            messagebox.showwarning("缺少輸出", "請先指定輸出資料夾。")
            return

        input_path = Path(in_str)
        output_dir = Path(out_str)

        try:
            pdfs = collect_pdf_files(input_path, recursive=self.recursive_var.get())
        except Exception as exc:
            messagebox.showerror("輸入路徑錯誤", str(exc))
            return

        if not pdfs:
            messagebox.showinfo("找不到檔案", "在指定的輸入路徑中找不到任何 PDF 檔案。")
            return

        selected_device = DEVICE_OPTIONS[self.device_label_var.get()]
        if selected_device.startswith("gpu"):
            gpu_ok, gpu_reason = detect_gpu_available()
            if not gpu_ok:
                messagebox.showwarning(
                    "GPU 無法使用",
                    f"{gpu_reason}。\n\n請將「運算裝置」改選為「CPU」或「自動偵測 (Auto)」，"
                    "或在具備 NVIDIA 顯示卡的電腦上安裝 paddlepaddle-gpu。",
                )
                return

        config = ConvertConfig(
            mode=MODE_OPTIONS[self.mode_label_var.get()],  # type: ignore[arg-type]
            lang=LANG_OPTIONS[self.lang_label_var.get()],
            dpi=int(self.dpi_var.get()),
            device=selected_device,
            recursive=self.recursive_var.get(),
            add_page_separator=self.separator_var.get(),
            overwrite=self.overwrite_var.get(),
            use_table_recognition=self.table_rec_var.get(),
            use_formula_recognition=self.formula_rec_var.get(),
        )

        engine_key = (
            config.mode,
            config.lang,
            config.device,
            config.use_table_recognition,
            config.use_formula_recognition,
        )
        if self._converter is None or self._last_engine_key != engine_key:
            self._converter = PaddlePdfConverter(
                config, log_fn=lambda m: self._queue.put(("log", m))
            )
            self._last_engine_key = engine_key
        else:
            self._converter.config = config

        self._cancel_event.clear()
        self.file_progress_var.set(0.0)
        self.page_progress_var.set(0.0)
        self._set_running_state(True)
        self._append_log(f"準備轉換 {len(pdfs)} 個 PDF 檔案，輸出至：{output_dir}")

        self._worker_thread = threading.Thread(
            target=self._run_worker,
            args=(self._converter, input_path, output_dir),
            daemon=True,
        )
        self._worker_thread.start()

    def _stop_conversion(self) -> None:
        self._cancel_event.set()
        self.status_var.set("正在停止轉換（等待目前頁面完成）...")
        self.stop_btn.config(state=tk.DISABLED)

    def _run_worker(
        self, converter: PaddlePdfConverter, input_path: Path, output_dir: Path
    ) -> None:
        def on_progress(
            file_idx: int, total_files: int, page_idx: int, total_pages: int, msg: str
        ) -> None:
            self._queue.put(("progress", (file_idx, total_files, page_idx, total_pages, msg)))

        try:
            summary = converter.convert_batch(
                input_path=input_path,
                output_dir=output_dir,
                progress_fn=on_progress,
                cancel_event=self._cancel_event,
            )
            self._queue.put(("done", summary))
        except Exception as exc:
            self._queue.put(("error", str(exc)))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._queue.get_nowait()
                if kind == "log":
                    self._append_log(str(payload))
                elif kind == "progress":
                    file_idx, total_files, page_idx, total_pages, msg = payload  # type: ignore[misc]
                    self.status_var.set(f"[{file_idx}/{total_files}] {msg}")
                    page_pct = (page_idx / max(total_pages, 1)) * 100.0
                    file_pct = (((file_idx - 1) + (page_idx / max(total_pages, 1))) / max(total_files, 1)) * 100.0
                    self.page_progress_var.set(page_pct)
                    self.file_progress_var.set(file_pct)
                elif kind == "done":
                    summary: ConvertSummary = payload  # type: ignore[assignment]
                    self._set_running_state(False)
                    if summary.cancelled:
                        self.status_var.set("已取消轉換。")
                        self._append_log("轉換已由使用者取消。")
                    else:
                        self.file_progress_var.set(100.0)
                        self.page_progress_var.set(100.0)
                        msg = (
                            f"轉換完成：共 {summary.total_files} 個，"
                            f"成功 {summary.succeeded}、略過 {summary.skipped}、失敗 {summary.failed}"
                        )
                        self.status_var.set(msg)
                        self._append_log(msg)
                        messagebox.showinfo("完成", msg)
                elif kind == "error":
                    self._set_running_state(False)
                    err = str(payload)
                    self.status_var.set(f"發生錯誤：{err}")
                    self._append_log(f"錯誤：{err}")
                    messagebox.showerror("轉換失敗", err)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._poll_queue)


def main() -> None:
    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except tk.TclError:
        pass
    Pdf2MdApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
