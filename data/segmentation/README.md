# 邊界分詞資源

- `dict.txt.big`：Jieba 官方繁體大詞典，commit `67fa2e36e72f69d9134b8a1037b83fbb070b9775`。
  SHA-256 `b16011275c42955ccd81fc1adecc93a59dbb7926af69d93fc95d4943d40f6aad`。
  來源：https://github.com/fxsjy/jieba/blob/67fa2e36e72f69d9134b8a1037b83fbb070b9775/extra_dict/dict.txt.big
- `cantonese.txt`：由工作區 `jyut6ping3.words.dict.yaml`（版本 2026.06.29，
  header 指向 https://github.com/CanCLID/rime-cantonese-upstream）擷取 2–4 字詞。
  已在大詞典的詞不覆蓋；新增詞的分詞先驗固定為 50，不使用待修正 base 的權重。
  另外加入診斷發現缺失的書面語詞「成屋」，先驗 100。
- `denylist.txt`：使用者明確要求移除的獨立候選；不刪除原文、長詞或字符模型中的子字串。
- `two-char-review.json`：經覆核恢復的 144 個兩字詞，供計數後的恢復步驟使用；
  不作為分詞先驗，零有效命中的項目只以權重 1 保留。

HMM 關閉，避免未知粵語字被普通話 HMM 任意合併。這仍會把未知詞拆成單字，
所以邊界通過不等於詞條品質獲得保證。獨立詞典也是工程參考，不是人工標註真值。
測試句是開發回歸案例，不是獨立保留集；不能用通過案例宣稱全語料 precision/recall。

套件介面：https://docs.rs/jieba-rs/0.11.0/jieba_rs/struct.Jieba.html

Jieba 資源依 MIT 授權，全文見 `LICENSE.jieba`。
粵語詞表衍生自 CanCLID rime-cantonese-upstream，依 CC BY 4.0 授權，
全文見 `LICENSE.rime-cantonese`；本版本作了詞長篩選、去重及固定先驗轉換，
另補「成屋」。資源產生方式見 `prepare_lexicon.py`。
