"""PDF to Markdown converter powered by PaddleOCR and PyMuPDF."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Literal

import pymupdf
import numpy as np
from PIL import Image

# Reduce noisy PaddleX/PaddleOCR startup logs and store models on an ASCII path on the project's drive.
# PaddleInference's C++ JSON loader on Windows fails on non-ASCII paths (e.g. Chinese folder names).
_PROJECT_DIR = Path(__file__).resolve().parent
_DEFAULT_MODEL_CACHE = (
    _PROJECT_DIR / ".paddlex_cache"
    if str(_PROJECT_DIR).isascii()
    else Path(_PROJECT_DIR.anchor) / "paddlex_cache"
)
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(_DEFAULT_MODEL_CACHE))
os.environ.setdefault("MODELSCOPE_CACHE", str(_DEFAULT_MODEL_CACHE / "modelscope"))
os.environ.setdefault("HF_HOME", str(_DEFAULT_MODEL_CACHE / "huggingface"))

OcrMode = Literal["structure", "ocr"]

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, int, int, str], None]
# ProgressCallback(file_idx, total_files, page_idx, total_pages, message)


@dataclass
class ConvertConfig:
    """Configuration for PDF to Markdown conversion."""

    mode: OcrMode = "structure"
    lang: str = "ch"
    dpi: int = 150
    device: str = "cpu"  # "auto", "cpu", or "gpu:0"
    recursive: bool = False
    add_page_separator: bool = True
    overwrite: bool = True
    use_table_recognition: bool = True
    use_formula_recognition: bool = False


def detect_gpu_available() -> tuple[bool, str]:
    """Check whether PaddlePaddle was compiled with CUDA and at least one GPU is visible."""
    try:
        import paddle

        if not paddle.device.is_compiled_with_cuda():
            return False, "目前安裝的是 CPU 版 PaddlePaddle（未含 CUDA 支援）"
        count = paddle.device.cuda.device_count()
        if count <= 0:
            return False, "未偵測到可用的 NVIDIA CUDA GPU"
        return True, f"偵測到 {count} 個 CUDA GPU"
    except Exception as exc:
        return False, f"GPU 偵測失敗：{exc}"


@dataclass
class ConvertSummary:
    """Summary of a batch conversion run."""

    total_files: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    cancelled: bool = False
    output_files: list[Path] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)


def collect_pdf_files(input_path: Path, recursive: bool = False) -> list[Path]:
    """Collect PDF files from a single file path or a directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"找不到輸入路徑：{input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"輸入檔案不是 PDF 格式：{input_path}")
        return [input_path]

    pattern = "**/*.pdf" if recursive else "*.pdf"
    files = sorted(
        p for p in input_path.glob(pattern) if p.is_file() and p.suffix.lower() == ".pdf"
    )
    return files


def _render_page_rgb(page: pymupdf.Page, dpi: int) -> np.ndarray:
    """Render a PyMuPDF page to an RGB numpy array."""
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return np.ascontiguousarray(img)


class PaddlePdfConverter:
    """Reusable converter that caches the initialized PaddleOCR pipeline."""

    def __init__(self, config: ConvertConfig, log_fn: LogCallback | None = None) -> None:
        self.config = config
        self.log = log_fn or (lambda msg: None)
        self._engine = None

    def _resolve_device(self) -> str:
        """Resolve 'auto', 'cpu', or 'gpu:0' and validate GPU availability."""
        req = (self.config.device or "cpu").lower()
        if req == "auto":
            ok, reason = detect_gpu_available()
            resolved = "gpu:0" if ok else "cpu"
            self.log(f"自動偵測運算裝置：{resolved.upper()}（{reason}）")
            return resolved
        if req.startswith("gpu"):
            ok, reason = detect_gpu_available()
            if not ok:
                raise RuntimeError(
                    f"無法啟用 GPU 模式：{reason}。\n"
                    "請改選「CPU」，或在具備 NVIDIA 顯示卡的電腦上安裝 paddlepaddle-gpu。"
                )
            return req
        return "cpu"

    def _ensure_engine(self) -> None:
        """Lazily initialize PaddleOCR or PPStructureV3."""
        if self._engine is not None:
            return

        target_device = self._resolve_device()

        if self.config.mode == "structure":
            self.log(
                f"正在初始化 PPStructureV3（裝置: {target_device}, 語言: {self.config.lang}），首次執行會自動下載模型，請稍候..."
            )
            from paddleocr import PPStructureV3

            structure_kwargs: dict = {
                "device": target_device,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
                "use_table_recognition": self.config.use_table_recognition,
                "use_formula_recognition": self.config.use_formula_recognition,
                "use_seal_recognition": False,
                "use_chart_recognition": False,
            }
            if target_device == "cpu":
                structure_kwargs["enable_mkldnn"] = False
            if self.config.lang in ("ch", "chinese_cht"):
                # Use mobile OCR models on Windows CPU to avoid server_det access violations
                structure_kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
                structure_kwargs["text_recognition_model_name"] = "PP-OCRv5_mobile_rec"
            else:
                structure_kwargs["lang"] = self.config.lang

            self._engine = PPStructureV3(**structure_kwargs)
        else:
            self.log(
                f"正在初始化 PaddleOCR（裝置: {target_device}, 語言: {self.config.lang}），首次執行會自動下載模型，請稍候..."
            )
            from paddleocr import PaddleOCR

            ocr_kwargs: dict = {
                "device": target_device,
                "lang": self.config.lang,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
            }
            if target_device == "cpu":
                ocr_kwargs["enable_mkldnn"] = False
            self._engine = PaddleOCR(**ocr_kwargs)
        self.log("模型初始化完成。")

    def _ocr_page_structure(
        self, img_rgb: np.ndarray, page_num: int, assets_dir: Path, assets_rel: str
    ) -> str:
        """Run PPStructureV3 on a single page image and return Markdown text."""
        assert self._engine is not None
        # PPStructureV3 expects BGR or image path; convert RGB -> BGR for OpenCV compatibility
        img_bgr = img_rgb[:, :, ::-1].copy()
        results = list(self._engine.predict(img_bgr))
        if not results:
            return ""

        page_chunks: list[str] = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            for idx, res in enumerate(results):
                md_file = tmp_path / f"page_{page_num}_{idx}.md"
                res.save_to_markdown(save_path=str(md_file))
                if md_file.exists():
                    text = md_file.read_text(encoding="utf-8", errors="replace").strip()
                    text = self._relocate_markdown_images(
                        text=text,
                        src_root=tmp_path,
                        dest_assets_dir=assets_dir,
                        dest_rel_prefix=assets_rel,
                        page_prefix=f"p{page_num}_",
                    )
                    if text:
                        page_chunks.append(text)

        return "\n\n".join(page_chunks)

    @staticmethod
    def _relocate_markdown_images(
        text: str,
        src_root: Path,
        dest_assets_dir: Path,
        dest_rel_prefix: str,
        page_prefix: str,
    ) -> str:
        """Copy generated images from temp folder to assets_dir and rewrite Markdown links."""
        img_pattern = re.compile(r'(!\[[^\]]*\]\()([^)]+)(\))')
        html_img_pattern = re.compile(r'(<img\b[^>]*\bsrc=["\'])([^"\']+)(["\'])', re.IGNORECASE)

        def _copy_and_rewrite(rel_or_path: str) -> str:
            cleaned = rel_or_path.strip().strip('"').strip("'")
            if cleaned.startswith(("http://", "https://", "data:")):
                return rel_or_path

            candidate = (src_root / cleaned).resolve()
            if not candidate.exists() or not candidate.is_file():
                return rel_or_path

            dest_assets_dir.mkdir(parents=True, exist_ok=True)
            dest_name = f"{page_prefix}{candidate.name}"
            dest_file = dest_assets_dir / dest_name
            shutil.copy2(candidate, dest_file)
            return f"{dest_rel_prefix}/{dest_name}"

        text = img_pattern.sub(
            lambda m: f"{m.group(1)}{_copy_and_rewrite(m.group(2))}{m.group(3)}",
            text,
        )
        text = html_img_pattern.sub(
            lambda m: f"{m.group(1)}{_copy_and_rewrite(m.group(2))}{m.group(3)}",
            text,
        )
        return text

    def _ocr_page_plain(self, img_rgb: np.ndarray) -> str:
        """Run standard PaddleOCR on a single page image and return plain Markdown text."""
        assert self._engine is not None
        img_bgr = img_rgb[:, :, ::-1].copy()
        results = list(self._engine.predict(img_bgr))
        if not results:
            return ""

        lines: list[str] = []
        for res in results:
            rec_texts = res.get("rec_texts") if isinstance(res, dict) else getattr(res, "rec_texts", None)
            if rec_texts is None and hasattr(res, "__getitem__"):
                try:
                    rec_texts = res["rec_texts"]
                except Exception:
                    rec_texts = []
            if rec_texts:
                lines.extend(str(t).strip() for t in rec_texts if str(t).strip())

        return "\n\n".join(lines)

    def convert_file(
        self,
        pdf_path: Path,
        output_md_path: Path,
        file_idx: int = 1,
        total_files: int = 1,
        progress_fn: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Convert a single PDF file to a Markdown file. Returns True if completed."""
        self._ensure_engine()

        if output_md_path.exists() and not self.config.overwrite:
            self.log(f"略過已存在檔案：{output_md_path}")
            return False

        output_md_path.parent.mkdir(parents=True, exist_ok=True)
        assets_rel = f"{output_md_path.stem}_assets"
        assets_dir = output_md_path.parent / assets_rel

        doc = pymupdf.open(str(pdf_path))
        total_pages = len(doc)
        page_markdowns: list[str] = []

        try:
            for page_idx in range(total_pages):
                if cancel_event and cancel_event.is_set():
                    self.log("使用者已取消轉換。")
                    return False

                page_num = page_idx + 1
                msg = f"處理中：{pdf_path.name}（第 {page_num}/{total_pages} 頁）"
                if progress_fn:
                    progress_fn(file_idx, total_files, page_num, total_pages, msg)

                page = doc.load_page(page_idx)
                img_rgb = _render_page_rgb(page, self.config.dpi)

                if self.config.mode == "structure":
                    md_text = self._ocr_page_structure(
                        img_rgb=img_rgb,
                        page_num=page_num,
                        assets_dir=assets_dir,
                        assets_rel=assets_rel,
                    )
                else:
                    md_text = self._ocr_page_plain(img_rgb=img_rgb)

                if md_text:
                    if self.config.add_page_separator and total_pages > 1:
                        page_markdowns.append(f"<!-- Page {page_num} -->\n\n{md_text}")
                    else:
                        page_markdowns.append(md_text)
                else:
                    page_markdowns.append(f"<!-- Page {page_num}: (無辨識文字) -->")
        finally:
            doc.close()

        separator = "\n\n---\n\n" if self.config.add_page_separator else "\n\n"
        final_md = separator.join(page_markdowns).strip() + "\n"
        output_md_path.write_text(final_md, encoding="utf-8")
        self.log(f"完成：{output_md_path}")
        return True

    def convert_batch(
        self,
        input_path: Path,
        output_dir: Path,
        progress_fn: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ConvertSummary:
        """Convert a PDF file or a directory of PDFs into output_dir."""
        pdf_files = collect_pdf_files(input_path, recursive=self.config.recursive)
        summary = ConvertSummary(total_files=len(pdf_files))

        if not pdf_files:
            self.log("在指定路徑中找不到任何 PDF 檔案。")
            return summary

        output_dir.mkdir(parents=True, exist_ok=True)
        base_input_dir = input_path if input_path.is_dir() else input_path.parent

        for idx, pdf_file in enumerate(pdf_files, start=1):
            if cancel_event and cancel_event.is_set():
                summary.cancelled = True
                break

            rel_path = pdf_file.relative_to(base_input_dir)
            out_md = (output_dir / rel_path).with_suffix(".md")

            try:
                if out_md.exists() and not self.config.overwrite:
                    self.log(f"[{idx}/{len(pdf_files)}] 略過（檔案已存在）：{out_md.name}")
                    summary.skipped += 1
                    continue

                self.log(f"[{idx}/{len(pdf_files)}] 開始轉換：{pdf_file}")
                done = self.convert_file(
                    pdf_path=pdf_file,
                    output_md_path=out_md,
                    file_idx=idx,
                    total_files=len(pdf_files),
                    progress_fn=progress_fn,
                    cancel_event=cancel_event,
                )
                if cancel_event and cancel_event.is_set():
                    summary.cancelled = True
                    break
                if done:
                    summary.succeeded += 1
                    summary.output_files.append(out_md)
                else:
                    summary.skipped += 1
            except Exception as exc:
                self.log(f"[{idx}/{len(pdf_files)}] 失敗 {pdf_file.name}：{exc}")
                summary.failed += 1
                summary.errors.append((pdf_file, str(exc)))

        return summary


def main(argv: Iterable[str] | None = None) -> int:
    """CLI entry point for batch PDF to Markdown conversion."""
    parser = argparse.ArgumentParser(description="使用 PaddleOCR 將 PDF 轉換為 Markdown")
    parser.add_argument("input", type=Path, help="輸入 PDF 檔案或包含 PDF 的資料夾")
    parser.add_argument("output", type=Path, help="輸出 Markdown 的資料夾")
    parser.add_argument(
        "--mode",
        choices=["structure", "ocr"],
        default="structure",
        help="structure=版面分析+表格 (預設), ocr=快速純文字辨識",
    )
    parser.add_argument("--lang", default="ch", help="OCR 語言 (ch, chinese_cht, en, japan)")
    parser.add_argument("--dpi", type=int, default=150, help="PDF 轉圖片解析度 DPI (預設 150)")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu:0"],
        default="cpu",
        help="運算裝置 (auto, cpu, gpu:0，預設 cpu)",
    )
    parser.add_argument("--recursive", action="store_true", help="遞迴搜尋子資料夾")
    parser.add_argument("--no-overwrite", action="store_true", help="若輸出檔案已存在則略過")
    args = parser.parse_args(list(argv) if argv is not None else None)

    cfg = ConvertConfig(
        mode=args.mode,
        lang=args.lang,
        dpi=args.dpi,
        device=args.device,
        recursive=args.recursive,
        overwrite=not args.no_overwrite,
    )
    converter = PaddlePdfConverter(cfg, log_fn=print)
    summary = converter.convert_batch(args.input, args.output)
    print(
        f"\n轉換結束：共 {summary.total_files} 個，"
        f"成功 {summary.succeeded}、略過 {summary.skipped}、失敗 {summary.failed}"
    )
    return 0 if summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
