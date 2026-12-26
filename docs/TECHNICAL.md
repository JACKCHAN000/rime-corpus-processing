# 技術文件

說明 `zh-hant-cantonese.gram` 和配套詞頻的製作方法、參數、評測結果和限制。安裝方法見 [README](../README.md)。

1. [Rime 如何選出整句](#1-rime-如何選出整句)
2. [語料](#2-語料)
3. [語法模型](#3-語法模型)
4. [詞頻](#4-詞頻)
5. [重建步驟](#5-重建步驟)
6. [Benchmark](#6-benchmark)
7. [各工具用法](#7-各工具用法)
8. [限制](#8-限制)

## 1. Rime 如何選出整句

速成每字最多兩碼，同碼字很多。連續輸入整句時，Rime 會列出各種切分和候選詞，選總分最高的一句：

$$\text{score} = \sum_i \big[\log w(\text{詞}_i) + Q(\text{上文}, \text{詞}_i)\big]$$

- $w$ 是詞的權重。詞典條目自帶權重時用該數值，否則取自 `essay-cantonese.txt`；兩邊都沒有就等同零，很難在整句中勝出。
- $Q$ 由 librime-octagram 查 `.gram` 得出。`.gram` 儲存「字串 → log 權重」。octagram 用上文結尾加目前的詞查詢，取所有匹配中「log 權重＋罰分」的最大值。

罰分有四種：

| 設定 | 何時使用 | octagram 預設 | 本模型 |
|---|---|---|---|
| `collocation_penalty` | 匹配長度達到 `collocation_min_length`，或上文與詞全部匹配 | -12 | -12 |
| `weak_collocation_penalty` | 有匹配，但較短 | -24 | **-18** |
| `non_collocation_penalty` | 沒有匹配 | -12 | **-13** |
| `rear_penalty` | 句尾匹配（`詞$`） | -18 | **-20** |

`collocation_min_length` 為 3，`collocation_max_length` 為 4。

兩點經驗：

- **最短長度不要設成 2。** 兩字片段會拿到完整加分，蓋過正確的詞。上一版用了 2，是整句準確率偏低的主要原因之一。
- **權重和罰分要一起調。** 語料越大，log 權重越高，效果等同放寬罰分。換模型而不換 `grammar.yaml`，結果會不同。

## 2. 語料

| 名稱 | 資料集 | 類別 | 保留漢字 | 授權 |
|---|---|---|---|---|
| `cantonese_web` | [jed351/Cantonese-Web-Data](https://huggingface.co/datasets/jed351/Cantonese-Web-Data) | 粵語 | 3.25 億 | 未聲明 |
| `cantonese_sentences` | [raptorkwok/cantonese_sentences](https://huggingface.co/datasets/raptorkwok/cantonese_sentences) | 粵語 | 5.50 億 | 未聲明 |
| `hk_colloquial` | [SolarisCipher/hk_content_corpus](https://huggingface.co/datasets/SolarisCipher/hk_content_corpus)：討論區、食評 | 粵語 | 10.14 億 | CC BY 4.0 |
| `hk_written` | 同上：新聞、香港相關維基條目 | 書面中文 | 12.25 億 | CC BY 4.0 |
| `trad_mandarin` | [agentlans/traditional-chinese](https://huggingface.co/datasets/agentlans/traditional-chinese) | 書面中文 | 2.99 億 | ODC-By |

合計粵語 18.9 億字，書面中文 15.2 億字。

`model/prep_corpus.py` 逐行清理：

1. 移除網址、電郵和控制字元，統一空白。
2. 捨棄少於 4 個漢字的行。
3. 以 64-bit BLAKE2b 雜湊在每個來源內去重。
4. 捨棄含 2 個或以上簡體專用字的行。
5. 把評測句從文字中切走，保留同一行的其餘內容。

每 10 萬篇寫入一個 checkpoint，中斷後可續跑。下載檔案會核對大小和 SHA-256。

## 3. 語法模型

```mermaid
flowchart LR
  A[粵語語料] --> C[字符 2–6 gram]
  B[書面中文語料] --> C
  C --> D[粵語 0.7 混合]
  C --> E[粵語 0.3 混合]
  D --> F[估計每個字串的粵語佔比]
  E --> F
  G[底本：書面中文詞模型] --> H[轉換字形]
  F --> I[合併、去碎片、裁剪]
  H --> I
  I --> J[zh-hant-cantonese.gram]
```

### 3.1 字符 n-gram 與混合

`rime-char-gram-builder` 對每個來源統計 2–6 字的連續漢字，`$` 代表句尾。兩類語料大小不同，先各自按字數正規化，再按粵語比重 λ 混合：

$$c = \lambda \frac{c_\text{yue}}{N_\text{yue}} N + (1-\lambda)\frac{c_\text{zh}}{N_\text{zh}} N,\qquad N = N_\text{yue}+N_\text{zh}$$

混合後，2 至 6 字的最低次數分別是 750、500、200、100、50。我們各製作一份 λ = 0.7 和 λ = 0.3，每份約 390 萬條。

### 3.2 估計粵語佔比

同一字串在兩份混合模型的權重為 $v_{0.7}$、$v_{0.3}$，聯立即可解出粵語和書面中文的正規化次數 $a$、$b$：

$$a = \frac{0.7v_{0.7}-0.3v_{0.3}}{0.4},\quad b = \frac{0.7v_{0.3}-0.3v_{0.7}}{0.4},\quad s = \frac{a}{a+b}$$

$s$ 越接近 1，字串越偏粵語。負值當作 0；只在 0.7 版本出現的字串當作 $s = 1$。

### 3.3 底本與字形

書面中文以 [rime-octagram-data](https://github.com/lotem/rime-octagram-data) 的 `zh-hant-t-essay-bgw.gram` 為底本，約 2,890 萬條。`dump_gram` 走遍檔案內的 double array，還原所有字串和權重。

底本使用的部分字形與速成詞典不同，不轉換的話相關搭配全部查不到。`normalize_glyphs.py` 的做法：

- **取代：** 爲→為、衆→眾、啓→啟、綫→線。
- **複製：** 裏／裡、着／著、羣／群、牀／床等，兩種寫法都保留。候選以 OpenCC 的香港和台灣標準為準，並要求目標字形在本專案詞頻中較常用。

### 3.4 合併

長度上限為 4，因為 octagram 在目前設定下用不到更長的字串。

**選入粵語字串**

- $s \ge 0.80$ 的全部選入；$0.60 \le s < 0.80$ 的，只選底本沒有的。
- 所有字必須能用速成打出。
- **去碎片：** 不在詞頻表內的字串，如果有一個多一字的字串達到它 80% 或以上的次數，便視為後者的碎片而刪除。

**調整底本權重**（單位為 nat，即自然對數）

| 類型 | 句首 `$詞` | 句尾 `詞$` | 2 字 | 3 字 | 4 字 |
|---|---|---|---|---|---|
| 減去 | 1.5 | 4.0 | 6.5 | 3.5 | 3.5 |

減去後不大於 0 的捨棄。

**合併同一字串**

- 兩邊都有，而且 $s \ge 0.80$：權重相加，$\log(e^{x}+e^{y})$。
- 只有粵語一邊有：加 1.5，句尾字串除外。

### 3.5 裁剪

總數定為 415 萬條。粵語字串全部保留，餘下名額按底本的原始權重由高至低分配；排序時 2 字字串減 2.5，句首句尾字串加 1.0。成品有 4,171,250 條，35,963,948 bytes。

保留 575 萬條時，檔案為 48 MB，調參句子的平均準確率只高約 0.1 個百分點，所以採用較小的版本。

## 4. 詞頻

`mix.py essay` 以 λ = 0.5 混合各來源的詞頻，公式與 3.1 相同。`build_essay.py` 再做以下處理：

1. **補漏詞。** 「我哋」「咁樣」「諗住」等詞在詞典沒有權重，詞頻表也沒有收錄，等同零。用字符統計為 `cantonese.dict.yaml` 中最常用的 35,000 個補回詞頻，再加入 7,734 個詞典沒有的詞（2–4 字、PMI ≥ 3、左右延伸比 < 0.35、首尾不是虛字）。
2. **修正重複計算。** 原始統計會把長詞內的短詞也算一次。由長至短扣除已被長詞解釋的次數 $e$，單字改為 $\left(\dfrac{c}{1+2e/c}\right)^{0.8}$，再縮放回原來的單字總和。
3. **調整尺度。** 多字詞乘以 6，拉近與詞典自帶權重的差距。
4. **保留零次詞。** 只存在於詞頻表的詞，一旦刪除便無法打出。

詞典條目自帶的權重優先於詞頻表。詞頻表有 29 萬個詞因此不受以上處理影響；直接改寫詞典權重的試驗平均只提升約 0.6 個百分點，沒有採用。

## 5. 重建步驟

需要 Linux 或 Colab、約 5 GB 可用記憶體（只限合併一步；語料統計建議用高 RAM 機器）和 [Rime-Quick5-Setup](https://github.com/JACKCHAN000/Rime-Quick5-Setup) 的詞典。以下在 `model/` 執行，`$Q5` 是該 repository 的路徑，`$W` 是工作目錄。

```bash
# 1. 編譯 librime 1.10.0、librime-octagram 和 build_grammar
PREFIX=/opt/rime bash build_rime.sh
g++ -O2 -std=c++17 -o dump_gram dump_gram.cc

# 2. 下載及清理語料、統計、建立 λ = 0.3／0.5／0.7 的詞頻和字符模型
python pipeline.py --drive "$W" --local /tmp/rime-work --rime /opt/rime

# 3. 下載底本並核對
curl -L -o base.gram https://github.com/lotem/rime-octagram-data/releases/download/20260712/zh-hant-t-essay-bgw.gram
echo "6dedb7c7a3d223a397a100ddecacebe073ba8ba655145b747b63a18d1e215cc9  base.gram" | sha256sum -c

# 4. 轉成文字
./dump_gram "$W/builds/gram_0.7/zh-hant-cantonese.gram" yue.tsv
./dump_gram "$W/builds/gram_0.3/zh-hant-cantonese.gram" zh.tsv
./dump_gram base.gram base.raw.tsv
python normalize_glyphs.py --base-tsv base.raw.tsv --essay "$W/builds/essay_0.5/essay-cantonese.txt" --out base.tsv

# 5. 合併模型、改良詞頻
export LD_LIBRARY_PATH=/opt/rime/lib
python build_merged_gram.py --base-tsv base.tsv --yue-tsv yue.tsv --zh-tsv zh.tsv \
    --essay "$W/builds/essay_0.5/essay-cantonese.txt" \
    --quick5-dict "$Q5/cn_dicts/quick5.dict.yaml" --out-dir out
python build_essay.py --essay "$W/builds/essay_0.5/essay-cantonese.txt" --gram-tsv yue.tsv \
    --dict-dir "$Q5/cn_dicts" --out out/essay-cantonese.txt

# 6. 評測
python rime_eval.py --rime /opt/rime --quick5 "$Q5" --work /tmp/rime-eval \
    --essay out/essay-cantonese.txt --gram out/zh-hant-cantonese.gram \
    --eval eval/eval_sets.json --splits yue_val,zh_val,yue_test,zh_test
```

已用 repository 內的程式，由步驟 2 的既有輸出重跑步驟 4 至 5，結果與 release 逐位元相同：

| 檔案 | SHA-256 |
|---|---|
| `zh-hant-cantonese.gram` | `60c9e7bc9ca3433822c69bcb905ac13c94b15c54fa4e70333ee4eecd58e267de` |
| `essay-cantonese.txt` | `f4b810fb9181d2b337406dce77167d5d652bc72de55b86c190993052ba4e4f3a` |

由零重跑步驟 2 不保證得到相同雜湊：上游資料集可能更新，而現時的評測句清單也比製作 release 時長，會多切走一些句子。

## 6. Benchmark

### 方法

- 用真正的 librime 1.10.0 和 librime-octagram 執行，不是模擬。
- 把每個字的速成碼連續輸入，不加分隔、不選字，也不使用個人詞庫。
- **整句**：第一候選與原句完全相同的比率。**單字**：1 －（編輯距離 ÷ 總字數）。
- 句子來自 Tatoeba，每句 5–15 字；粵語句含粵語用字，中文句為繁體而且不含粵語用字。

| 句子集 | 每種語言 | 用途 | 已從訓練語料剔除 |
|---|---|---|---|
| `dev` | 300 | 初步選擇 λ | 是 |
| `tune` | 1,000 | 調整合併、詞頻和罰分 | 否 |
| `val` | 1,000 | 驗收，沒有用來調參 | 否 |
| `test` | 1,000 | 驗收 | 是 |

`test` 曾用來檢查較早的版本，但最後的參數只按 `tune` 決定。`val` 在語料統計完成後才抽取，可能有句子在訓練語料出現過，所以 README 只引用 `test`。底本由第三方訓練，無法確認是否包含這些句子。

### 對比項目

| 項目 | 詞典 | 語法模型 |
|---|---|---|
| [rime-quick](https://github.com/rime/rime-quick) | 倉頡五代碼表和官方 [essay](https://github.com/rime/rime-essay) | 無 |
| Setup，無模型 | [Rime-Quick5-Setup](https://github.com/JACKCHAN000/Rime-Quick5-Setup) | 無 |
| Setup＋官方 compact | 同上 | `zh-hant-t-essay-bgw-compact.gram`，41 MB |
| Setup＋官方原版 | 同上 | `zh-hant-t-essay-bgw.gram`，209 MB |
| Setup＋本模型 | 同上 | `zh-hant-cantonese.gram`，36 MB |

後四項都使用 release 的 `essay-cantonese.txt`（製作方法見[第 4 節](#4-詞頻)），只有語法模型和它的設定不同。

兩個官方模型來自 rime-octagram-data release 20260712，使用官方 `grammar.yaml` 的 `hant` 設定，沒有為速成調整罰分；本模型的罰分則經過調校。rime-quick 使用自己的方案設定，只移除與測試無關的拼音反查並關閉個人詞庫。版本為 rime-quick `b398117`、rime-cangjie `09f8650`、rime-essay `231c194`。

### 結果

每格為「整句／單字」準確率。

| 項目 | 粵語 test | 中文 test | 粵語 val | 中文 val |
|---|---|---|---|---|
| rime-quick（自帶詞頻） | 0.7%／40.1% | 21.8%／71.2% | 0.1%／49.1% | 23.1%／72.6% |
| Setup，無模型 | 26.6%／78.1% | 53.4%／90.4% | 32.1%／83.1% | 53.3%／90.5% |
| Setup＋官方 compact | 21.5%／74.1% | 65.2%／93.4% | 23.3%／79.6% | 62.7%／92.6% |
| Setup＋官方原版 | 22.6%／73.8% | **67.1%／93.8%** | 22.8%／79.3% | **65.6%／93.2%** |
| **Setup＋本模型** | **42.6%／85.9%** | 66.1%／93.5% | **48.5%／88.8%** | 62.9%／92.6% |

本模型與其他模型逐句比較整句是否全對（McNemar 精確檢定，「改對／改壞」為句數）：

| 對比 | 粵語 test | 粵語 val | 中文 test | 中文 val |
|---|---|---|---|---|
| 無模型 | 175／15，p < 0.001 | 201／37，p < 0.001 | 168／41，p < 0.001 | 144／48，p < 0.001 |
| 官方 compact | 227／16，p < 0.001 | 272／20，p < 0.001 | 64／55，p = 0.46 | 57／55，p = 0.92 |
| 官方原版 | 222／22，p < 0.001 | 278／21，p < 0.001 | 59／69，p = 0.43 | 50／77，p = 0.021 |

- **粵語：** 本模型明顯最高。
- **書面中文：** 本模型與官方 compact 相若。與 209 MB 官方原版相比，`test` 沒有顯著差異，`val` 低 2.7 個百分點，差距顯著。
- **官方模型仍有調整空間：** 較早的試驗把官方原版的 `collocation_penalty` 調到 -16，並配合未經第 4 節改良的混合詞頻，中文 `test` 為 69.1%，粵語為 19.8%。
- rime-quick 的詞庫較小，粵語詞的數量和詞頻都偏低（例如沒有「我哋」「咁樣」），方案設定也不同。它與 Setup 的差距不能歸因於語法模型。

### 罰分與大小

在 `tune` 上配合新詞頻的整句準確率：

| `weak_collocation_penalty` | 粵語 | 書面中文 | 平均 |
|---|---|---|---|
| -17 | 49.6% | 65.8% | 57.7% |
| **-18** | 48.8% | 66.3% | 57.6% |
| -19 | 48.0% | 67.1% | 57.6% |
| -20 | 47.2% | 67.3% | 57.3% |

平均分幾乎不變，可以按需要取捨：數值越大（越接近 0）越利於粵語，越小越利於書面中文。

| 檔案大小（罰分 -18） | 粵語 | 書面中文 |
|---|---|---|
| **36 MB** | 48.8% | 66.3% |
| 48 MB | 48.8% | 66.4% |

### 速度

在 2 核 ARM 伺服器上，一次輸入整句並取得候選，95% 的句子在 1.3 毫秒內完成。這不代表手機上的速度。

## 7. 各工具用法

以下例子使用 PowerShell。Linux 和 macOS 請改用 `/`，並去掉執行檔的 `.exe`。

### 7.1 下載及預處理語料

預設資料來源列於 [`data/sources.txt`](../data/sources.txt)。執行：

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

### 7.2 單次掃描語料並重整任意字數詞頻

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

#### 修正片段誤計：先重算有效詞頻，再刪除

為輸入法候選重算權重時，使用邊界模式；上面的原始模式只計字串頻率，
「新成員」仍會命中「新成」，不適合用來判斷獨立詞語的常用程度。

```powershell
.\frequency\target\release\rime-frequency.exe `
  --corpus <CORPUS_TXT> `
  --source <BASE_DICT_YAML> `
  --output .\out\boundary-rebuild\base.dict.yaml `
  --filtered-output .\out\boundary-rebuild\base.removed.tsv `
  --tokenizer-dict .\data\segmentation\dict.txt.big `
  --user-dict .\data\segmentation\cantonese.txt `
  --denylist .\data\segmentation\denylist.txt `
  --same-code-filter-threshold 1 `
  --threads 8
```

此模式使用固定版本 `jieba-rs 0.11.0`、繁體大詞典與獨立粵語詞表，關閉 HMM。
只在候選首尾都是 token 邊界時計數，中間可以跨多個完整 token，因此保留輸入短語。
以 UTF-8 byte offset 對齊搜尋結果；不移除英文、emoji 或標點來拼接不相鄰的漢字。
同詞不同編碼共享一次詞面統計。分詞先驗不採用待修正的 base 權重。

刪詞規則在重算之後套用：

- 明確拒絕清單：目前只有使用者指定的獨立詞條「新成」。
- 自動片段：不在獨立分詞詞表、原始命中至少 100 次、有效命中少於 100 次且
  少於原始命中的 1%、從未成為完整單一 token。這是保守啟發式，不是語言學定論。
- 有效詞頻為零：依正數低頻門檻移除；「未觀察到有效用例」不等於證明詞語不存在。

有效命中足夠的詞不會單因比例低而刪除，例如「啱好」「報訊」。
不得搭配 `--keep-filtered`，避免把已拒絕片段以權重 1 加回。
若未提供 `--tokenizer-dict`，工具仍採用舊的原始子字串模式。

輸出保留 Rime header、編碼與詞條順序；權重改為有效 span 次數。
`base.dict.audit.tsv` 記錄每個詞面的原始次數、span 次數、完整 token 次數、
邊界拒絕次數、最終權重及原因；`base.removed.tsv` 記錄被刪除的每筆編碼項目
（詞語、編碼、原權重、最終權重）。`raw = span + rejected`，token 次數不另行加到 span。

分詞仍可能漏掉巢狀好詞，或放過全單字切分片段；請保留原檔並檢查刪除清單。
回歸測試涵蓋案例不代表全語料 precision/recall 已經過人工標註驗證。

```powershell
cargo test --manifest-path .\frequency\Cargo.toml
cargo build --release --manifest-path .\frequency\Cargo.toml
python .\tests\test_boundary_frequency.py
```

分詞資源來源與重現方式見 [`data/segmentation/README.md`](../data/segmentation/README.md)。

兩字詞的人工／代理覆核例外可在計數完成後套用，不改動分詞結果：

```powershell
python .\corpus\restore_reviewed_two_char.py `
  --directory .\out\boundary-rebuild `
  --review .\data\segmentation\two-char-review.json
python .\corpus\verify_boundary_output.py `
  --directory .\out\boundary-rebuild --corpus <CORPUS_TXT>
```

恢復項目沿用有效 span 次數；若有效次數為零，僅以保留底值 1 加回，
不將舊的子字串次數當成有效詞頻。覆核狀態記為 `reviewed_keep`，
恢復理由及權重來源記錄於 `two-char-restored.tsv`，前一版檔案留在
`before-two-char-review/`。此例外清單不會把「新成」加回。
重新執行完整計數後，需再次套用覆核步驟。

#### 字符模型與候選詞典分開處理

`.gram` 描述字符上下文，本來就允許跨詞字符片段。刪除獨立候選「新成」不代表
應刪除「新成員」或其字符上下文；不能將候選詞典的刪除清單套到所有字符 n-gram。

`corpus/rebuild_cached_grammar.py` 可核對既有 512 個完成分片、各分片筆數、
語料 byte 範圍及匯出 TSV 的 SHA-256，再重新編譯 `.gram`，節省重建巨大暫存分片的空間。
這是**沿用字符統計重新編譯**，不是重新掃描語料統計字符頻次。
舊 checkpoint 未記錄語料 hash，故只檢查大小及範圍，不能證明內容相同；
若原始語料已變更，應使用 7.3 節的完整重建流程及新的工作目錄。

### 7.3 建立 Rime 2–6 gram

這個工具由單一語料直接產生 `.gram`。Release 的模型再經過混合、合併和裁剪，步驟見[第 5 節](#5-重建步驟)。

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

### 7.4 提取 Rime 詞典未收錄的粵語詞語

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

### 7.5 測試

```powershell
python -m py_compile .\corpus\build_corpus.py
python -m py_compile .\phrase-mining\process_yue_datasets.py
python .\corpus\build_corpus.py --help
python .\tests\test_model_tools.py
cargo test --manifest-path .\frequency\Cargo.toml
cargo test --manifest-path .\rime-gram\Cargo.toml
cargo test --manifest-path .\phrase-mining\yue-phrase-miner\Cargo.toml
```

## 8. 限制

- 評測只有 Tatoeba 短句，不代表聊天、專有名詞或長文的表現。
- 只在伺服器的 librime 測過，未在手機、小狼毫或鼠鬚管上量度記憶體和速度。
- 裁剪和罰分針對速成調校。模型理論上可用於其他繁體方案，但未測試，也可能需要重新調整罰分。
- 訓練語料包含討論區內容，新詞頻會加入部分粗口和網絡用語。
- 部分語料沒有聲明授權，見[授權及免責聲明](../DISCLAIMER.md)。
