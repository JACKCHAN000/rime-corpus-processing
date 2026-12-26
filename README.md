# RIME 粵語／繁體中文語料處理工具

由公開語料製作 Rime 用的**詞頻**和**語法模型**（`.gram`），目標是一個模型同時照顧粵語口語和書面中文，並且小到可以在手機使用。

技術細節（演算法、流程、參數、benchmark）見 **[docs/TECHNICAL.md](docs/TECHNICAL.md)**。

## 直接使用模型

到 [Releases](https://github.com/JACKCHAN000/rime-corpus-processing/releases/tag/grammar) 下載 `zh-hant-cantonese.gram`（36 MB），然後：

1. 備份 Rime 使用者資料夾內的同名檔案，再把 `.gram` 放進去。
2. 把 [`rime-gram/examples/grammar.yaml`](rime-gram/examples/grammar.yaml) 放到同一資料夾。**舊版設定不適用於新模型，要一起更換**；如果你的 `grammar.yaml` 還有其他設定，只更新 `hant-cantonese` 一段。
3. 在方案的自訂檔（例如 [`quick5.custom.yaml`](rime-gram/examples/quick5.custom.yaml)）啟用：

   ```yaml
   patch:
     __include: grammar:/hant-cantonese
   ```

   如果檔案已有 `patch:`，把 `__include` 一行合併進去，不要寫第二個 `patch:`。
4. 重新部署。

你的 Rime 需要包含 [librime-octagram](https://github.com/lotem/librime-octagram) 外掛。

## 效果

以速成（Quick5）連續輸入整句、不選字，第一候選與原句完全相同的比率：

| | 粵語 | 書面中文 |
|---|---|---|
| 上一版模型及詞頻 | 24.0% | 53.5% |
| **新模型＋新詞頻** | **42.6%** | **66.1%** |
| 新模型，詞頻不變 | 33.9% | 67.9% |

各 1,000 句，測試句已從本專案的訓練語料剔除。Release 只包含 `.gram`；新詞頻可用本 repository 的工具產生。測試方法、更多結果和限制見 [benchmark](docs/TECHNICAL.md#6-benchmark)。

<img width="705" height="120" alt="zh-hant-cantonese 語法模型候選效果示例一" src="https://github.com/user-attachments/assets/d8435d8c-5ac4-4fb5-bfe8-9d1a97341ca8" />

<img width="1002" height="144" alt="zh-hant-cantonese 語法模型候選效果示例二" src="https://github.com/user-attachments/assets/5e84cfe0-0862-4c6b-a01d-193dc8f02a0e" />

（示例圖為上一版模型的畫面。）

## Repository 內容

| 資料夾 | 用途 |
|---|---|
| `corpus/` | 下載語料並清理成純文字 |
| `frequency/` | 掃描語料，重算 Rime 詞典的詞頻（Rust） |
| `rime-gram/` | 統計字符 2–6 gram，輸出 `.gram`（Rust）；附設定範例 |
| `phrase-mining/` | 從粵語語料找出詞典未收錄的詞 |
| `model/` | 製作目前 release 的完整流程：混合語料、合併模型、改良詞頻、評測 |
| `docs/` | 技術文件 |

Repository 不包含語料、模型或 Rime 詞典。大型輸出預設寫入 `work/` 或 `out/`，不會提交到 Git。

## 快速開始

需要 Python 3.10 以上和 Rust stable。`model/` 內的流程需要 Linux 或 Colab。

```bash
python -m venv .venv && . .venv/bin/activate      # Windows：.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
cargo build --release --manifest-path frequency/Cargo.toml
cargo build --release --manifest-path rime-gram/Cargo.toml
```

- 處理自己的語料、重算詞頻或挖掘新詞：見[各工具用法](docs/TECHNICAL.md#7-各工具用法)。
- 重建 release 的模型：見[重建步驟](docs/TECHNICAL.md#5-重建步驟)。

## 來源與授權

- `zh-hant-cantonese.gram` 以 [lotem/rime-octagram-data](https://github.com/lotem/rime-octagram-data) 的 `zh-hant-t-essay-bgw.gram`（release 20260712）為底本，修改並加入本專案的粵語統計，依 **LGPL-3.0** 發布，授權全文見 [`model/LICENSE.rime-octagram-data`](model/LICENSE.rime-octagram-data)。
- 語料來源及其授權狀態見[技術文件](docs/TECHNICAL.md#2-語料)。部分資料集沒有聲明授權，再利用前請自行確認。
- 分詞資源的來源與授權見 [`data/segmentation/README.md`](data/segmentation/README.md)。評測句取自 [Tatoeba](https://tatoeba.org)（CC BY 2.0 FR）。
