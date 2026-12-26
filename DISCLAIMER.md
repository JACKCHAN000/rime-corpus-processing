# 數據與產出：授權及免責聲明

[MIT License](LICENSE) 只適用於本專案的程式碼、設定範例和文件，**不適用於**以下數據和產出。

## 各部分的授權

| 內容 | 來源 | 授權 |
|---|---|---|
| `zh-hant-cantonese.gram`（release） | 修改自 [rime-octagram-data](https://github.com/lotem/rime-octagram-data) 的 `zh-hant-t-essay-bgw.gram`，加入本專案的語料統計 | [LGPL-3.0](model/LICENSE.rime-octagram-data) |
| `essay-cantonese.txt`（release） | 詞表主要來自 [rime-essay](https://github.com/rime/rime-essay)，並加入 [rime-cantonese](https://github.com/rime/rime-cantonese) 的詞；詞頻由本專案重新計算 | [LGPL-3.0](model/LICENSE.rime-octagram-data)；rime-cantonese 部分須按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名 |
| `data/segmentation/` | Jieba、rime-cantonese | MIT、CC BY 4.0，見[說明](data/segmentation/README.md) |
| `model/eval/eval_sets.json` | [Tatoeba](https://tatoeba.org) | [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/) |

第三方內容的權利屬於原作者。本專案沒有、也無權把它們改以其他條款授權。

## 訓練語料

- 語料來自公開資料集，清單見[技術文件](docs/TECHNICAL.md#2-語料)。本專案不提供語料原文。
- `jed351/Cantonese-Web-Data` 和 `raptorkwok/cantonese_sentences` 沒有聲明授權。本專案不保證任何人有權把這些語料或由此產生的統計用於特定用途，尤其是商業用途。
- 使用、再散布或以此製作衍生作品前，請自行確認上游授權和當地法律。

## 免責聲明

- 數據和產出按「現狀」提供，不附帶任何明示或默示的保證，包括準確性、完整性、適用性和不侵權。
- 詞頻和模型只反映語料的統計結果，不代表作者的立場或語言規範。語料包含討論區內容，候選詞可能出現粗口、冒犯性用語、偏見、人名或錯誤用字。
- 評測結果只適用於文件所述的測試條件，不保證在其他裝置、方案或文字上有相同表現。
- 在法律允許的範圍內，作者不為使用這些數據和產出所引致的任何損失負責。

如果你是權利人，認為內容有問題，請在 [Issues](https://github.com/JACKCHAN000/rime-corpus-processing/issues) 提出。
