# RIME 粵語／繁體中文語料處理工具

由公開語料製作 Rime 用的**詞頻**和**語法模型**（`.gram`），目標是一個模型同時照顧粵語口語和書面中文，並且小到可以在手機使用。

技術細節（演算法、流程、參數、benchmark）見 **[docs/TECHNICAL.md](docs/TECHNICAL.md)**。

## 直接使用模型

到 [Releases](https://github.com/JACKCHAN000/rime-corpus-processing/releases/tag/grammar) 下載：

- `zh-hant-cantonese.gram`：語法模型，36 MB
- `essay-cantonese.txt`：詞頻，6.5 MB

然後：

1. 備份 Rime 使用者資料夾內的同名檔案，再把兩個檔案放進去。詞頻檔供 [Rime-Quick5-Setup](https://github.com/JACKCHAN000/Rime-Quick5-Setup) 使用；其他方案的詞典要設定 `vocabulary: essay-cantonese` 才會讀取。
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

| 方案 | 語法模型 | 粵語 | 書面中文 |
|---|---|---|---|
| [rime-quick](https://github.com/rime/rime-quick) | 無 | 0.7% | 21.8% |
| [Rime-Quick5-Setup](https://github.com/JACKCHAN000/Rime-Quick5-Setup) | 無 | 26.6% | 53.4% |
| Rime-Quick5-Setup | 官方 `zh-hant-t-essay-bgw-compact`（41 MB） | 21.5% | 65.2% |
| Rime-Quick5-Setup | 官方 `zh-hant-t-essay-bgw`（209 MB） | 22.6% | **67.1%** |
| **Rime-Quick5-Setup** | **本模型（36 MB）** | **42.6%** | 66.1% |

各 1,000 句，測試句已從本專案的訓練語料剔除。rime-quick 使用自帶詞頻，其餘四項都使用 release 的 `essay-cantonese.txt`，只更換語法模型。測試方法、更多結果和限制見 [benchmark](docs/TECHNICAL.md#6-benchmark)。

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

## 授權

- **程式碼：** [MIT License](LICENSE)。
- **數據和產出（語法模型、詞頻、分詞資源、評測句）：** 不屬於 MIT 範圍，沿用各上游授權，並按「現狀」提供。使用前請閱讀[授權及免責聲明](DISCLAIMER.md)。

語法模型以 [rime-octagram-data](https://github.com/lotem/rime-octagram-data) 為底本，詞頻檔的詞表主要來自 [rime-essay](https://github.com/rime/rime-essay)，兩者均為 LGPL-3.0。
