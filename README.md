# RIME 繁體中文語料處理工具

這個 repository 整理三條可獨立使用的流程：

1. 從公開資料集下載繁體中文語料並預處理成 UTF-8 純文字。
2. 以 Aho–Corasick 單次掃描大型語料，重整指定 Rime 詞典內任意字數詞語的詞頻。
3. 將語料統計成字符 2–6 gram，輸出 librime-octagram 可使用的 `.gram` 模型。
4. 從粵語語料挖掘現有 Rime 詞典尚未收錄的候選詞語。

Repository **不包含語料、索引、模型、憑證或本機 Rime 詞典**。大型輸出預設寫入 `work/` 或 `out/`，並由 `.gitignore` 排除。

## 需求

- Python 3.10 或以上
- Rust stable toolchain（`cargo`）
- Git（下載清單若加入 GitHub repository 時才需要）
- 建立 Rime `.gram` 時，另需 [rime-build-grammar](https://github.com/gaboolic/rime-build-grammar) 的 `build_grammar` executable

在 repository 根目錄建立 Python virtual environment 並安裝依賴：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
```

編譯兩個 Rust 工具：

```powershell
cargo build --release --manifest-path .\frequency\Cargo.toml
cargo build --release --manifest-path .\rime-gram\Cargo.toml
```

## 1. 下載及預處理語料

預設資料來源列於 [`data/sources.txt`](data/sources.txt)。執行：

```powershell
python .\corpus\build_corpus.py
```

預設輸出：

- `work/corpus/raw/`：下載的原始資料
- `work/corpus/processed/corpus.txt`：每行一筆的清理後 UTF-8 語料
- `work/corpus/processed/manifest.json`：來源檔與處理統計

指定工作目錄或來源清單：

```powershell
python .\corpus\build_corpus.py --work-dir <WORK_DIR> --links <SOURCES_FILE>
python .\corpus\build_corpus.py --download-only --work-dir <WORK_DIR>
python .\corpus\build_corpus.py --preprocess-only --work-dir <WORK_DIR>
```

清理會正規化空白、移除 URL、email 與控制字元，並略過中文字數不足的內容。可用 `--min-chinese-chars` 調整最低中文字數。重新執行下載流程時，Hugging Face Hub 會沿用已下載內容；使用前請自行確認資料集的授權與使用條款。

## 2. 單次掃描語料並重整任意字數詞頻

來源可以是含 YAML header 的 Rime dictionary，或每行為 `詞語<TAB>編碼<TAB>詞頻` 的純文字檔：

```powershell
.\frequency\target\release\rime-frequency.exe `
  --corpus .\work\corpus\processed\corpus.txt `
  --source <RIME_DICT_OR_TXT> `
  --output .\work\base.reprocessed.txt `
  --filtered-output .\work\base.filtered.txt
```

工具把來源詞典內不重複的非空 CJK 詞語全部放入 Aho–Corasick matcher，不限制字數，再以 memory map 順序掃描整份語料一次。它會計算所有重疊匹配，例如「香港香港」包含兩次「香港」；不會建立巨大的完整 n-gram 索引，也不提供任意詞的後續互動查詢。

`--low-frequency-threshold` 控制一般低頻過濾，`--same-code-filter-threshold` 則處理編碼由同一字元重複組成的詞條。加上 `--keep-filtered` 可把被過濾詞條以詞頻 1 放回主要輸出。

## 3. 建立 Rime 2–6 gram

先用小型語料或 `--skip-build` 驗證統計流程：

```powershell
.\rime-gram\target\release\rime-char-gram-builder.exe `
  --corpus .\tests\sample_corpus.txt `
  --work-dir .\work\rime-gram-smoke `
  --output-dir .\out\smoke `
  --min-count-2 1 `
  --min-count-3 1 `
  --min-count-4 1 `
  --min-count-5 1 `
  --min-count-6 1 `
  --shards 16 `
  --skip-build
```

正式建立 `.gram` 時傳入清理後語料及另行取得的 `build_grammar`：

```powershell
.\rime-gram\target\release\rime-char-gram-builder.exe `
  --corpus .\work\corpus\processed\corpus.txt `
  --work-dir <LARGE_WORK_DIR> `
  --output-dir <OUTPUT_DIR> `
  --build-grammar <BUILD_GRAMMAR_EXECUTABLE>
```

輸出包括 `zh-hant-cantonese.2_6gram.tsv` 與 `zh-hant-cantonese.gram`。預設語言名稱為 `zh-hant-cantonese`，各長度的最低詞頻可用 `--min-count-2` 至 `--min-count-6` 調整。大型語料會產生大量暫存分片，建議把 `--work-dir` 放在空間充足的 SSD；中斷後以相同參數重跑即可重用完成的分片，只有確定要清除 checkpoint 時才使用 `--restart`。

### 在 Rime 使用語法模型

此設定取自 [Rime-Quick5-Setup](https://github.com/JACKCHAN000/Rime-Quick5-Setup) 的粵語語法模型配置：

1. 把建好的 `zh-hant-cantonese.gram` 複製到 Rime 使用者資料夾根目錄。
2. 把 [`rime-gram/examples/grammar.yaml`](rime-gram/examples/grammar.yaml) 複製到同一資料夾；其中 `grammar/language` 必須是 `zh-hant-cantonese`，與 `.gram` 檔名一致。
3. 在要啟用模型的方案自訂檔加入以下設定；速成方案可直接參考 [`rime-gram/examples/quick5.custom.yaml`](rime-gram/examples/quick5.custom.yaml)：

   ```yaml
   patch:
     __include: grammar:/hant-cantonese
   ```

4. 執行 Rime「重新部署」。部署後，模型會依已輸入的上下文調整候選排序；`collocation_min_length: 2` 與 `collocation_max_length: 6` 對應此工具建立的 2–6 gram。

如方案的 `.custom.yaml` 已經有 `patch:`，只需把 `__include: grammar:/hant-cantonese` 合併到既有 `patch`，不要建立第二個同名 YAML key。

## 4. 提取 Rime 詞典未收錄的粵語詞語

`phrase-mining/process_yue_datasets.py` 會先清理及近似去重粵語 CSV 語料，載入指定資料夾內所有 Rime YAML 詞條作為「已知詞」，再由 Rust backend 斷詞、統計候選片段及左右語境。只有未出現在已知詞集合、並通過詞頻、PMI、左右 entropy 與邊緣碎片檢查的候選詞才會輸出。

```powershell
python .\phrase-mining\process_yue_datasets.py `
  --dataset-dir <YUE_CSV_DIRECTORY> `
  --rime-dictionary-dir <RIME_YAML_DIRECTORY> `
  --work-dir <LARGE_WORK_DIRECTORY> `
  --output-dir .\out\phrase-mining
```

如有不屬於 Rime YAML 的額外已知詞表，可重複使用 `--dictionary`；檔案每行第一個 tab 欄位會視為詞語：

```powershell
python .\phrase-mining\process_yue_datasets.py `
  --dataset-dir <YUE_CSV_DIRECTORY> `
  --rime-dictionary-dir <RIME_YAML_DIRECTORY> `
  --dictionary <EXTRA_DICTIONARY_1> `
  --dictionary <EXTRA_DICTIONARY_2>
```

預設輸出條件為詞頻 `>=100`、PMI `>=4`、左右 entropy 均 `>=1.5`，候選字數預設為 2–10。主要輸出：

- `yue.unknown_ngrams.f_ge_100.txt`：最終未收錄候選詞及詞頻。
- `yue.unknown_ngrams.scored.tsv`：候選詞的詞頻、PMI 與左右 entropy，方便檢查。
- `yue.processing_report.json`：資料量、過濾條件及執行統計。
- `yue.deduplicated.preprocessed.txt`：去重後語料；檔案可能很大，不應提交 Git。

Rust backend 會在第一次執行時自動以 release mode 編譯。中斷後使用相同參數重跑會沿用完成的 token cache、分片和 checkpoint；只有確定要捨棄進度時才加 `--restart`。預設會以 OpenCC `STCharacters` 排除簡體專用字；若無法自動找到 OpenCC，可傳入 `--opencc-character-dictionary <PATH>`，或以 `--no-filter-simplified` 停用此過濾。

大型語料的暫存資料可能遠大於輸出，建議把 `--work-dir` 放在空間充足的 SSD。預設要求至少 64 GiB 可用空間，可用 `--min-free-gib` 調整。

## 驗證

```powershell
python -m py_compile .\corpus\build_corpus.py
python -m py_compile .\phrase-mining\process_yue_datasets.py
python .\corpus\build_corpus.py --help
cargo test --manifest-path .\frequency\Cargo.toml
cargo test --manifest-path .\rime-gram\Cargo.toml
cargo test --manifest-path .\phrase-mining\yue-phrase-miner\Cargo.toml
```

## 語法模型效果

以下效果圖取自 [Rime-Quick5-Setup](https://github.com/JACKCHAN000/Rime-Quick5-Setup)。`zh-hant-cantonese.gram` 會根據上下文調整候選排序，改善粵語連續輸入與整句組詞。

<img width="705" height="120" alt="zh-hant-cantonese 語法模型候選效果示例一" src="https://github.com/user-attachments/assets/d8435d8c-5ac4-4fb5-bfe8-9d1a97341ca8" />

<img width="1002" height="144" alt="zh-hant-cantonese 語法模型候選效果示例二" src="https://github.com/user-attachments/assets/5e84cfe0-0862-4c6b-a01d-193dc8f02a0e" />
