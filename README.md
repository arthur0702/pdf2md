# PDF2MD — PaddleOCR PDF 轉 Markdown 工具（含 GUI 介面）

使用 **PaddleOCR 3.x (`PPStructureV3` / `PaddleOCR`) + PyMuPDF + Tkinter** 打造的 PDF 轉 Markdown 桌面工具，支援單一 PDF 檔案或整個資料夾批次轉換，並可自由指定輸出資料夾與 CPU / GPU 運算裝置。

## 功能特色

- **圖形介面 (GUI) 與命令列 (CLI) 雙模式**
  - 透過 Tkinter 建立原生桌面介面，支援選擇**單一 PDF 檔案**或**整個資料夾**（可遞迴搜尋子資料夾並保留目錄結構）。
  - 可自訂**輸出資料夾**，支援雙進度條（整體檔案進度 / 單頁進度）、即時執行日誌與隨時中斷轉換。
- **兩種 OCR 辨識引擎模式**
  - **版面結構解析 (`PPStructureV3`)**：保留標題層級、表格辨識（Markdown / HTML）、圖片自動擷取至 `<檔名>_assets/` 並重寫相對路徑，亦可選配數學公式辨識。
  - **快速純文字辨識 (`PaddleOCR`)**：模型較輕量、速度快，適合純文字掃描文件。
- **多語言與運算裝置切換**
  - 支援中英文混合 / 簡體中文 (`ch`)、繁體中文 (`chinese_cht`)、英文 (`en`)、日文 (`japan`)。
  - GUI 支援切換 **CPU**、**GPU (CUDA)** 與 **自動偵測 (Auto)**，並在啟動時自動檢查 CUDA / GPU 可用性。
- **Windows 相容性最佳化**
  - 針對 Windows CPU 環境預設停用 MKL-DNN (`enable_mkldnn=False`) 以避免 PaddlePaddle 3.x PIR 相容性錯誤。
  - 當專案路徑包含非 ASCII 字元（例如中文資料夾）時，自動將模型快取導向同磁碟的純英文路徑（`X:\paddlex_cache`），避免 PaddleInference C++ 引擎載入失敗。

## 專案結構

```text
pdf2md/
├── converter.py       # 核心 PDF 轉 Markdown 模組與 CLI 入口
├── gui.py             # Tkinter 圖形介面程式
├── run_gui.bat        # Windows 一鍵啟動 GUI 腳本
├── requirements.txt   # Python 套件相依清單
└── README.md
```

## 環境需求與安裝

建議使用 **Python 3.10 – 3.12**（Windows 64 位元）。

```bash
# 1. 建立虛擬環境（建議使用 uv 或 venv）
uv venv --python 3.12
.venv\Scripts\activate

# 2. 安裝相依套件（CPU 版本）
uv pip install -r requirements.txt
```

> 若要在具備 NVIDIA 顯示卡的電腦上使用 **GPU (CUDA)** 模式，請依下方「GPU (CUDA) 加速安裝步驟」安裝 `paddlepaddle-gpu`。

### GPU (CUDA) 加速安裝步驟

1. **前置需求**
   - 具備 **NVIDIA 顯示卡**（建議 VRAM ≥ 4 GB）。
   - 已安裝對應版本的 **NVIDIA 驅動程式**（CUDA 11.8 需驅動 ≥ `452.39`；CUDA 12.6 需驅動 ≥ `550.54.14`）。
   - 可在終端機執行 `nvidia-smi` 確認驅動與支援的 CUDA 版本。

2. **移除 CPU 版並安裝 GPU 版 `paddlepaddle-gpu`**
   > 注意：`paddlepaddle` 與 `paddlepaddle-gpu` 不可同時存在，請先移除 CPU 版再安裝 GPU 版。

   ```bash
   # 先移除 CPU 版本（若原本有安裝）
   uv pip uninstall paddlepaddle

   # 依您的 CUDA 版本二選一安裝（以下以 PaddlePaddle 3.x 官方套件庫為例）：
   # 選項 A：CUDA 11.8
   uv pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu118/

   # 選項 B：CUDA 12.6
   uv pip install paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
   ```
   *(若使用一般 `pip`，將上述 `uv pip` 改為 `python -m pip` 即可。)*

3. **驗證 GPU 是否可用**
   ```bash
   python -c "import paddle; print(paddle.__version__, paddle.device.is_compiled_with_cuda(), paddle.device.cuda.device_count())"
   ```
   若輸出顯示 `True` 且 GPU 數量 `>= 1`，代表安裝成功。接著在 GUI 的「運算裝置」選擇 **GPU (CUDA)** 或 **自動偵測 (Auto)**（CLI 加上 `--device gpu:0` 或 `--device auto`）即可啟用 GPU 加速。

## 使用方式

### 1. 圖形介面 (GUI)

在 Windows 上直接雙擊 `run_gui.bat`，或執行：

```bash
python gui.py
```

1. 點擊 **選擇檔案...** 或 **選擇資料夾...** 指定輸入 PDF。
2. 指定 **輸出資料夾**。
3. 選擇辨識模式（`PPStructureV3` / `PaddleOCR`）、語言、DPI 與運算裝置（`CPU` / `GPU` / `Auto`）。
4. 點擊 **開始轉換**，完成後可點擊 **開啟輸出資料夾** 查看結果。

### 2. 命令列 (CLI)

```bash
python converter.py <輸入PDF檔案或資料夾> <輸出資料夾> [選項]
```

常用選項：
- `--mode {structure,ocr}`：辨識模式（預設 `structure`）
- `--lang {ch,chinese_cht,en,japan}`：辨識語言（預設 `ch`）
- `--dpi 150`：PDF 頁面渲染解析度（預設 `150`）
- `--device {cpu,gpu:0,auto}`：運算裝置（預設 `cpu`）
- `--recursive`：遞迴搜尋子資料夾中的 PDF
- `--no-overwrite`：若輸出 `.md` 檔案已存在則略過

範例：
```bash
python converter.py "D:\docs\catalog.pdf" "D:\docs\md_output" --mode structure --lang ch --dpi 150 --device auto
```

## 授權

MIT License
