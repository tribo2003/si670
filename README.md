# Arena preference

`data.csv` 不納入 Git。首次使用請執行 `python test.py` 下載資料，或將已有的 `data.csv` 放在專案根目錄；已存在的檔案會保留。

已有 `data.csv` 時，先開啟 `eda.ipynb`，選擇已安裝 `requirements.txt` 套件的 Python kernel，再由上到下執行儲存格或選擇 Run All。圖表和統計表會顯示在 Notebook，並儲存於 `outputs/eda/`。

接著依序執行以下腳本。

```bash
python preprocessing.py
python model_LogisticRegression.py
python model_LightGBM.py
python model_BiGRU.py
python evaluation.py
```

`eda.ipynb` 和 `preprocessing.py` 可獨立執行。Notebook 內含依主題分開的說明與程式儲存格，資料處理共用 `preprocessing.py`。`test.py` 是選用的資料下載工具，只有直接執行才會下載，已存在的 `data.csv` 會保留。依賴套件列在 `requirements.txt`，其中 `ipykernel` 提供 Notebook 的 Python kernel。本次只靜態檢查原始碼和資料契約，Notebook 儲存格尚未執行。

## 資料與模型輸入

一筆樣本代表一場比較。`label` 的 `0` 表示 A 勝、`1` 表示 B 勝、`2` 合併 tie 與 both_bad。分析對象是 `evaluation_order=1`、只有一個 user turn、兩邊看到相同純文字問題的投票。清理會排除無效資料、衝突 ID 和完全重複的投票紀錄。不同投票中的重複問題保留，交由時間切分時處理。

模型使用完整提問、候選模型的 provider／tier／reasoning／open_weight，以及下表四個衍生特徵。前處理依固定的模型屬性表，把類別轉成 0/1 欄位。例如 `provider_openai_a=1` 表示 A 側是 OpenAI。這些欄位是同一屬性的數字表示，六個模型使用同一套定義。未知值有專屬欄位。

模型名稱、時間、ID、`language`、`is_code` 和類別標註保留在 CSV，供切分與分組報告使用。模型輸入函式只挑選指定的預測特徵。`label` 是檔中唯一的投票結果。原始勝方 `winner_raw` 留給 EDA 檢查平手合併前的分布，原始 `category_tag` 裡的評分細項也從模型 CSV 移除。

| 衍生特徵 | 報告中可解釋的意義 |
| --- | --- |
| `log_prompt_chars` | 表示輸入規模。取 log 將超長問題的數值壓到較接近其他問題的範圍。 |
| `same_provider` | 檢查同 provider 的模型配對是否有不同的平手情形。 |
| `same_tier` | 檢查產品定位相近的配對是否較難區分。tier 是本研究的規則，詳細依據在內建模型表。 |
| `reasoning_difference` | A 的 reasoning 狀態減去 B，表示哪一側啟用 reasoning。模式未知時差值設為 0，兩側各自的 `unknown` 類別仍保留。 |

這些是待驗證的假設。內建模型屬性來自候選模型的產品資訊，不以本資料集的投票、勝率或 test 排名定義。無法確認的模式保留 `unknown`。

## 完整長文字怎麼處理

讀取原始對話後只擷取 user 文字，保留頭尾空白、程式碼縮排、符號與換行，統一換行格式。大型 CSV 分批讀取。若遇到 NumPy 匯出用 `...` 省略內容的結構，會報錯要求回源，避免把缺段的問題當成完整資料。

- **Logistic Regression／LightGBM** 的 CSV 提供完整 prompt 和數字屬性。TF-IDF 讀完整題目，計算哪些短字串出現，以及它們在訓練題目中有多常見。每折最多保留 20,000 種短字串。LR 另使用 `TF-IDF × reasoning_difference`，讓相同文字在啟用 reasoning 的模型換邊時產生不同方向的訊號。
- **BiGRU** 的 CSV 已含每題一條完整的 `input_ids`。把文字存成 UTF-8 時，每個位元組都有固定編號，新字也能直接表示。兩個自建模型共用 259 個代號，其中 0 用來補齊長度，1 和 2 表示開頭與結尾。中文等文字每字常需多個位元組，模型會讀到較長的序列。
- **自建 Transformer** 的 CSV 已含分段的 `input_ids` 和每段的 `chunk_token_counts`。每段最多 510 個內容位元組加首尾標記。分段保留完整的 UTF-8 字元，接近上限時優先在句末或換行處切開。
- **DistilBERT／DeBERTaV3** 的 CSV 已用各自的 checkpoint 對完整 prompt 編碼，包含分段的 `input_ids`、`attention_mask` 和 `chunk_token_counts`。每段最多 510 個內容 token 加首尾標記。程式逐筆檢查所有段重組後與完整 token 序列相同。 [DistilBERT checkpoint 設定](https://huggingface.co/distilbert/distilbert-base-multilingual-cased/raw/main/config.json)、[DeBERTa checkpoint 設定](https://huggingface.co/microsoft/deberta-v3-base/blob/main/config.json)

三個分段模型都在同一列保存一題的所有段。訓練時先按原始列切分，再使用每段的內容 token 數做加權平均（空段權重至少為 1），每題產生一個預測。段落可分批送入模型，最後合併。

固定 checkpoint、保留全部序列和簡單分段，適合本專案的比較成本與可解釋性。分段內能看上下文，各段之間無直接注意力，平均也可能弱化只出現在某處的關鍵訊息。tokenizer 本身仍可能含未知字元或正規化。性能是否最好要用 development 驗證，先看長度分組的結果。長文件比較研究也指出，較複雜方法的表現會隨資料集變動。 [Park et al., ACL 2022](https://aclanthology.org/2022.acl-short.79/)

`preprocessing.py` 只在 `data/processed/` 寫出六個完整、未切分的 `<模型名稱>_data.csv`，分別為 `LogisticRegression`、`LightGBM`、`BiGRU`、`Transformer`、`DistilBERT`、`DeBERTaV3`。六份 CSV 的原始列與順序一致。預訓練 tokenizer 依需要使用套件快取，資料夾內沒有額外的 tokenizer 檔案。全部資料檔產生後才替換同名 CSV。Bonnie 的三個訓練檔已提供，Jesse 負責的 Transformer、DistilBERT、DeBERTaV3 訓練檔由隊友撰寫。

## 模型腳本怎麼接資料

六份 CSV 可直接作為各自訓練腳本的輸入。已有舊版 CSV 時，先執行一次新版 `preprocessing.py` 以取得數字屬性和神經模型的 token。清理、特徵工程、編碼、分折、A/B 交換及組出訓練矩陣的程式都集中在這個檔案。各模型的候選參數、選模指標、驗證圖表與最終訓練由各自的訓練腳本管理。

| 模型腳本呼叫的前處理函式 | 用途與呼叫時機 |
| --- | --- |
| `load_model_data(model)`、`final_test_split(data)` | 讀取該模型的 CSV、保留資料型別，並在訓練開始時取得共用的 development 和最終 test。 |
| `temporal_validation_folds(development)` | 依序回傳折號、當折 training、validation 和因群組重疊排除的筆數。模型逐折比較自己的候選參數。 |
| `prepare_classical_training(training, model)` | 兩個傳統模型取得已 fit 的轉換器、A/B 增強後的 `X_train` 和 `y_train`。同折 validation 使用 `features.transform(validation)`。選定參數後再對全部 development 呼叫一次，使用新轉換器轉換 test。 |
| `swap_sides(training)`、`neural_batch_inputs(batch, model)` | 神經模型在每折 training 交換 A/B，再按批讀取已編好的 token。批次函式回傳補齊的 `input_ids`、`attention_mask`、`lengths`、每段對應的 `chunk_row`、`chunk_token_counts`，以及每題一列的 `tabular` 數字屬性。標籤另外從 `batch.label` 取得。 |

`neural_batch_inputs` 回傳 NumPy 陣列，訓練腳本將它們送到模型所在的裝置。BiGRU 每題對應一個序列；三個分段模型用 `chunk_row` 把各段的模型輸出合併回該題，再與同一列的 `tabular` 合併。這一步需要模型實際算出的向量。

Bonnie 的 BiGRU 訓練檔使用 `prepare_gru_training(training)` 取得當折的數值轉換器及訓練資料，再以 `GRUData(validation, features)` 取得驗證資料。這些資料處理都在 `preprocessing.py` 實作。為了讀完極長提問，`GRUData` 會將 CSV 的完整 UTF-8 編碼切成最多 510 個內容代號的小段，保留完整字元，並檢查全部代號能還原原始提問。各段由同一個雙向 GRU 讀取，再依內容長度加權平均成每題一個向量，接上模型屬性分類。每段都有自己的前後文，段與段之間的順序和跨段依賴會在平均時弱化。

GRU 每批最多 32 題，通常限制在 8192 個補齊後的位置；單題超過時仍會讀完全部段。每次只送最多 16 段進入 GRU，超長批次在反向傳播時重算段內中間結果以節省記憶體。這項設定增加運算時間。CUDA 可用時使用 GPU，其他環境使用 CPU，Mac 預設也使用 CPU。實際訓練時間尚未測量。

## Bonnie 的訓練與調參

三支腳本各自讀取同名模型 CSV、執行共同的四折時間 CV，並在自身檔案內進行調參及驗證分析。程式直接執行即可，所有預設值已寫在腳本內。

| 腳本 | 候選參數 | 固定預設與最後重訓 |
| --- | --- | --- |
| `model_LogisticRegression.py` | `C` 為 0.1、1、10；類別權重為無或 balanced，共六組。 | saga，最多 1500 次迭代，tol=0.001；選定參數後使用完整 development 重訓。 |
| `model_LightGBM.py` | 每棵樹最多 15、31、63 個葉節點；類別權重為無或 balanced，共六組。 | learning rate=0.05，最多 600 棵樹；validation log loss 連續 40 次未改善就停止。最終樹數取選中設定四折最佳樹數的中位數後向上取整。 |
| `model_BiGRU.py` | 每個方向的 hidden size 為 64 或 128；類別權重為無或 balanced，共四組。 | 64 維 embedding、單層雙向 GRU、64 維分類隱藏層、dropout=0.3、AdamW、learning rate=0.001、weight decay=0.0001、gradient clipping=1。最多 12 epochs，validation macro-F1 連續 3 epochs 未改善就停止，macro-F1 相同時比較 log loss。最終 epoch 數取選中設定四折最佳 epoch 的中位數後向上取整。 |

三個模型皆以各折 macro-F1 的平均選模，平均相同時選較低 log loss，再選較小模型。LightGBM 和 BiGRU 最後都重新初始化，使用完整 development 訓練固定的樹數或 epoch 數。test 僅在參數固定後產生預測。

每支腳本在 `outputs/<模型名稱>_training/` 產生調參表與圖、validation 混淆矩陣、ROC／PR 曲線、校準和分組報告，並儲存最終模型。LightGBM 與 BiGRU 另有學習曲線；LightGBM 有特徵重要性，LR 有數值屬性的係數。這些是選模所使用的 validation 結果，最終 test 成績由 `evaluation.py` 統一產生。

BiGRU 的模型參數存在 `BiGRU.pt`，訓練資料估計出的數值轉換器存在 `BiGRU_features.joblib`。兩者需要一起使用。LR 和 LightGBM 的 `.joblib` 檔各自同時包含模型和轉換器。所有輸出依模型存入固定路徑，成功重跑後覆蓋該模型前次結果。

## 時間切分與資料洩漏控制

`final_test_split` 統一用於 EDA、模型訓練與評估。以清理後的原始樣本數 N 計算 `k = ceil(0.20 × N)`。按 `(timestamp, row_id)` 排序後，取最後 k 筆的第一筆時間 T。所有 `timestamp >= T` 的樣本都屬於 test。同時間戳整組保留，實際 test 筆數可能略多於 k。切分摘要記錄 T、目標與實際筆數，以及群組排除數。

- **避免重複內容跨組**。將 Unicode 正規化、忽略空白格式差異後相同的 prompt，或同一 session 的資料連成同組。正規化只作用於比對鍵，建模文字仍保留原格式。test 群組若曾在較早時間出現，只從 development 排除那些早期列。每折 CV 也會從 training 移除與該折 validation 重疊的群組。
- **EDA 隔離 test**。文字、標籤、模型分布和圖表都以 development 為範圍。摘要只記共同切分的日期和筆數。
- **每折獨立估計文字權重與數值尺度**。四折 CV 全部在 development 內，較早的 UTC 週訓練、較晚的週驗證。TF-IDF 的短字串詞表及出現頻率、LR 的數值平均與標準差只從該折原始 training 估計。A/B 交換僅套用到 training，避免增加驗證或測試的樣本數。固定類別編碼和四個神經模型的 token 已在 CSV 匯出時完成。
- **模型選擇限 validation**。LR 比較 `C={0.1, 1, 10}` 和 `class_weight={None, balanced}` 六組，依平均 macro-F1、log loss、較小 C 排序。選定後以 development 重訓。基準類別比例由原始 training 或 development 標籤估計。最終 test 用於固定設定的報告。

這個流程能隔離同 session 與正規化後相同的問題。語意改寫、不同 session 裡相同使用者，以及是否曾進入 checkpoint 的預訓練資料，無法由這份資料可靠驗證。全 development 的 EDA 是探索，CV 成績也參與選模，最終報告應以保留的 test 估計泛化表現。

## 模型輸出與最終評估

Bonnie 的三個模型各自將訓練與 validation 分析寫入固定的 `outputs/<模型名稱>_training/`。重跑成功後覆蓋本模型的上次輸出。傳統模型的 CV 文字轉換共用重複 prompt 的 TF-IDF 結果，validation 只暫存統計需要的欄位。

所有模型輸出 `predictions/<模型名稱>_prediction.csv`，**只有 `y_pred,y_test`**。每列對應 `final_test_split` 回傳的一筆原始 test，依回傳順序寫出。

```csv
y_pred,y_test
0,0
2,1
```

為了保留 proposal 的 log loss，三個訓練檔會各自另外輸出獨立的 `<模型名稱>_probabilities.csv`，欄位為 `p_a,p_b,p_tie`，順序與兩欄 prediction 相同。其他模型可提供同名格式的機率檔。提供機率檔時，每列機率最高的類別須與 `y_pred` 一致。沒有機率檔時，該模型的 log loss 顯示為空。

`evaluation.py` 重建共同 test 並逐一驗證 prediction 的欄位、筆數、類別及 `y_test` 順序。只靠兩欄無法識別恰巧有相同真實標籤的列是否互換。各模型應依同一函式產生的順序直接輸出，保持 DataLoader 不 shuffle。

每個模型的結果寫到固定的 `outputs/test_evaluation/<模型名稱>/`，包含 macro-F1、accuracy、可用的 log loss、分類報告、混淆矩陣和分組表。共同目錄有模型比較及 development 多數類別基準。評估範圍限最終 test，所有 validation 分析在各訓練腳本完成。
