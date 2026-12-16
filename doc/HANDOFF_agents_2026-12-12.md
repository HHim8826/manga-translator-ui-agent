# AI Agents 交接與驗收

> [2026-12-16 新交接](HANDOFF_agents_2026-12-16.md) 涵蓋原圖與成品對照、宣傳保留、原位翻譯及連句字型檢查。下文保留前版測試紀錄。

> **2026-12-13 更新**　[三頁實測](AGENTS_benchmark_2026-12-13.md)已完成，整批命中率為 **83.40%**，未達 96% 目標。下文的歷史基準與離線驗證均保留原始時間範圍。

**2026-12-13 更新 · Windows / Qt / CLI**　[審查與修正對照](REVIEW_agents_2026-12-12.md#delivery) · [中文使用指南](USAGE.md#ai-agent-续跑与检查) · [English guide](en/USAGE.md#ai-agent-recovery-and-review)

## 先看結論

- [README 對比圖](../README.md#agent-comparisons)已換成三張整頁與四張特寫。原圖和原流程取自 11 月 24 日版本，AI Agent 欄取自 12 月 13 日實測。日後替換成品時要同步核對中英文圖說、框數和待確認項目。
- 實測後已改為預設用原圖重辨識。44 框省略 `contrast` 時全部與指定 `false` 一致，39 框讀到文字，43 框有原文可比，其中 19 框正規化後完全相符。修圖指引也已補上 `mask_paint` 每次一個範圍、`inpaint_region` 必填 `reason` 的說明。兩項修正僅做離線驗證。下一批可追蹤修圖參數遭拒的次數，並人工核對地圖小字。
- **最新修訂**　[局部重辨識、排版預覽與譯文比對](REVIEW_agents_2026-12-12.md#region-tools)已接入主翻譯流程與六語系桌面紀錄。三者皆由 Agent 按需使用，無須另開設定。
- [工具與三項追加修正](REVIEW_agents_2026-12-12.md#tools-review)包含多話草稿一次保存、壞日誌欄位處理與整批快取驗收。後續更新工具時，請同步檢查 [參數驗證](../manga_translator/agent/arguments.py)、模型可見規格、實作、事件與六語系名稱。

- 原有 10 個行為回歸案例已修復。合併範圍包括編輯器匯出、提示詞預覽、貼上檔案、拉丁文字行距與 API OCR。沒有替換模型或環境。
- **還不能宣稱快取達 96%。** 歷史 16 份執行紀錄的加權命中率為 88.78%，最近四次為 82.79%。上述歷史核算採離線方式。12 月 13 日另經授權完成三頁線上實測，記錄了 58/58 次請求用量。仍待較大樣本與人工盲評。
- 兩條分支沿用各自歷史。本輪工具以本機 `83bb269` 和發布版 `4ae16a5` 為基底。首輪本機 `local/main` 從 `d15ee0b` 起，程式與指南到 `ee34406`。發布到 [HHim8826/manga-translator-ui-agent 的 agents 分支](https://github.com/HHim8826/manga-translator-ui-agent/tree/agents)，從 `d96d5a9` 起，程式與指南到 `4a34ef8`。報告與本文件在後續文件提交中。兩邊 README、既有設計稿、圖片及註解差異均保留。後續發布應在最新的 `agents` 基底整合所需提交，避免把本機私有開發資料一起推上去。

## 桌面操作與故障處理

| 遇到的情況 | 優先處理 | 應看到的結果 |
|---|---|---|
| 已翻譯但沒有成品 | 在 AI Agent 頁勾「只看未輸出」，懸停頁名檢查待辦。再次啟動同一章，選「只重試輸出」。 | 只渲染待輸出頁，其他待辦保留。檢查 `render_done.result` 為 `saved` 並實際打開成品。 |
| 中途停止、校對或修復中斷 | 原章節重新啟動，選補做未完成步驟。先確認用量限制已解除。 | 只移除已完成步驟。修復或校對可能發出 API 請求。 |
| 翻譯 JSON 缺失，或編輯器與工作流同時存檔 | 停止該頁的後續寫入，先複製現有檔案，再比較 `backups/`、`conflicts/` 和編輯器內的版本。 | 已偵測到的手改或讀取失敗頁會被保護。人工確認版本後再存檔與匯出。沒有可用備份時不能靠渲染重建譯文。 |
| 摘要錯誤或語言不符 | 在「檢視作品記憶」選作品的 `synopses.json`，核對章節、來源、語言和術語。可跨章編輯後按「儲存全部修改」。有草稿時暫停重建。 | 全批驗證通過才存檔。若有衝突，請先複製草稿再關閉對話框。手動重建會使該筆失效，下次作為前文且有足夠材料時再生成。開啟後若檔案被其他工作更新，重新載入再處理。 |
| 重播錯檔、壞行或不完整紀錄 | 查看標題與警告。無效標頭不會取代目前檢視。部分紀錄僅用於診斷。 | 核對執行 ID 與章節，使用可信的完整 JSONL 進行成本比較。 |

**CLI 直接模式**　從專案根目錄執行。下方兩項依待辦擇一，不搭配 `--subprocess`。輸出模式省去翻譯預檢和模型請求，仍需要正常的本機渲染環境。

```powershell
$chapter = 'D:\作品\第01話'
python -m manga_translator local -i $chapter --agent-render-only
# 若還要補做校對或修復，才使用下一行
python -m manga_translator local -i $chapter --agent-redo
```

## 交接給維護者

| 修改入口 | 主要責任與回歸重點 |
|---|---|
| [json_guard](../manga_translator/agent/json_guard.py)、[resume](../manga_translator/agent/resume.py)、[編輯器匯出](../desktop_qt_ui/services/export_service.py) | 監看、覆寫前重查、備份與衝突。檔案權限錯誤時保守停止寫入。鎖只協調同一行程內的寫入。 |
| [workflow](../manga_translator/agent/workflow.py)、[redo](../manga_translator/agent/redo.py)、[proofread](../manga_translator/agent/proofread.py) | 逐頁結果、取消、背景工作清理、補做範圍與存圖回呼。翻譯的 `run_end` 可能早於最終輸出，勿只靠它判定成功。 |
| [runner](../manga_translator/agent/runner.py)、[tools](../manga_translator/agent/tools.py)、[修復審查](../manga_translator/agent/inpaint_review.py) | 工具驗證、結束條件、對話邊界、前綴順序與影像策略。估算上限需要和供應商實際數字核對。 |
| [work_memory](../manga_translator/agent/work_memory.py)、[synopses](../manga_translator/agent/synopses.py) | 本地快取、章節輸入指紋、語言與修訂衝突。摘要舊版指紋可能觸發一次重建。 |
| [client](../manga_translator/agent/client.py)、[usage](../manga_translator/agent/usage.py)、[Agents 頁](../desktop_qt_ui/ui/main_page/pages/agents_page.py) | 每次傳輸嘗試、失敗與重送的計數，畫面和報表的加權口徑，以及重播、比較、補做和記憶入口。 |

以每章的 `manga_translator_work/agent/` 為起點，`runs/*.jsonl` 記錄執行，`pending_steps.json` 記錄 `inpaint_review`、`proofread`、`render`。若預檢在章節啟動前就失敗，另查 `probes/`。保留這些檔案、翻譯 JSON、頁面資料、衝突副本、作品記憶與備份。放在本機的完整日誌可能含路徑、畫面文字和編輯理由。對外分享時只取統計。

## 工具維護與除錯

[本次工具實作](../manga_translator/agent/diagnostics.py)由 [工作流程](../manga_translator/agent/workflow.py)提供本機引擎，[主翻譯流程](../manga_translator/agent/runner.py)決定可用工具。事件檔的 `tool_result` 可查 `ok`、`summary`、`images` 和本機執行時間 `elapsed_ms`。預覽圖片只傳給後續模型對話，不寫進事件檔。工具參數和摘要可能含原文與譯文，分享紀錄前請先去識別化。

1. 辨識異常先區分 `local_ocr` 舊提示及 `retry_ocr` 新結果。預設保留原圖像素，對比不足時可另試 `contrast: true`。新工具只讀取已安裝的 32px、48px 或 48px CTC。其他主引擎會改用本機 48px。缺權重、無字、超過 16 行或框線異常時，改用 `zoom` 檢視。請勿把工具失敗當作空白原文。
2. `preview_render` 須在 `set_text` 後使用。停用渲染或本機渲染器不可用時，先查 `measure_bubble`。確認超框要看原圖氣泡，調整後再完頁。只在存疑時預覽，避免重複加入圖片。
3. `compare_translation` 以 `before`、`after` 對照詞庫和角色名，`same_source` 最多列五筆。語氣可傳 `speaker` 查角色記憶。復原歷史僅限目前開啟的頁面，重新開啟後請用候選譯文與現稿比較。

- 主翻譯工具新增只讀的 `check_page`。這個工具不附圖，也不做最終渲染檢查。按需呼叫即可。查看既有 OCR 用 `local_ocr`，需要放大重新讀圖用 `zoom`。
- `finish_review` 回報 `unapplied mask` 時，先以 `inpaint_region` 產生對應候選，或用 `undo`、`pick_candidate` 回復。重試如果失敗，介面應保留上次可用候選。
- 新增工具要檢查 `required`、`properties`、列舉和陣列項目，另寫成功、失敗和取消案例。共用驗證只實作目前使用的 JSON Schema 子集。新增其他型別或限制時，必須一併擴充驗證器。
- `run_end` 只結束翻譯階段。驗收請使用「整批執行」日誌。若報表顯示 `target96=unverified`，依 `warnings` 檢查缺少輸出、未完審查、使用量覆蓋與重複資料。補做紀錄可用來查成本，不能補成一份完整批次證明。

## 離線驗證

**2026-12-13 三頁實測後複驗**　發布版與本機版各 **843 項通過**（153.24 秒、138.39 秒），各有一則既有的 `locale.getdefaultlocale()` 棄用警告。新增的 4 項覆蓋 OCR 對比參數省略、關閉、開啟，以及修圖工具分別修正格號與原因後繼續執行。另將 `Retry-After` 倒數測試固定在收到回應時及一秒後，避免真實時間經過造成偶發失敗。正式倒數邏輯未變。兩個分支的中英文 README 已確認能渲染七張對比圖，58 筆用量加總也與報告一致。

2026-12-13 稍早的本機整合版離線回歸 **839 項通過**，共 48 個 Agents 測試檔與 14 個相關測試檔，耗時 148.61 秒。有一則既有的 `locale.getdefaultlocale()` 棄用警告。新增工具涵蓋 17 項案例。另依工具、桌面、排版的順序重跑三個測試檔，**65 項通過**，與 839 項範圍重疊。

新增[三個工具的測試](../test/test_agent_extra_tools.py)。局部重跑可在下方環境設定後執行 `python -B -m pytest -p no:cacheprovider -q test/test_agent_extra_tools.py test/test_agent_tool_integrity.py test/test_agent_render_check.py`。Qt 測試必須在實際排版前建立 QApplication，避免先建立的 QGuiApplication 無法支援後續桌面元件。另用合成圖在 CPU 驗證已安裝的 48px、48px CTC，兩者均讀出 `TEST`。未使用 32px 實體權重、付費 API、真實作品或 CUDA 批次。

上一輪追加驗證共 **822 項通過**，涵蓋 47 個 Agents 測試檔及 14 個相關測試檔。本機整合副本耗時 146.27 秒，僅有既有的語系 API 棄用警告。使用合成頁面與離線替身，未執行付費模型或真實 CUDA 批次。

上一輪加入[工具及桌面回歸測試](../test/test_agent_tool_integrity.py)和編輯器文字替換測試。以下第一輪數字保留供對照。

- 本機整合版的 46 個 Agents 測試檔及 13 個相關測試檔共 **741 項通過**。發布分支在此基礎上重跑附件的 10 個原始案例，共 **751 項通過**，耗時 139.57 秒。附件與已納入測試目錄的 10 個案例重複計算，獨立案例數為 741。唯一警告是 `i18n_service.py` 使用已棄用的 `locale.getdefaultlocale()`。
- 桌面使用合成事件及微軟正黑體，以 Qt 離屏模式測試 100%、125%、150% 縮放。繁中 1200 × 720、800 × 600、700 × 600 的時間軸可視高度分別為 411、253、237 px，最後一項已收合預覽。六語系編輯面板均可在測試字型下配置為 280 px。這些結果仍需實體顯示器、縮放及系統字型驗證。
- 合成計量測試覆蓋 96% 邊界、95.9999%、缺少用量與重複匯入。這輪驗證未包含全倉庫測試、付費模型請求、實體 CUDA 批次、供應商實收費用或人工盲評。

[十個原始案例](../test/test_agent_december_review.py)已納入標準測試，[恢復與用量案例](../test/test_agent_recovery_metrics.py)覆蓋同時間同大小改檔、不可讀檔、失敗重試、缺用量、窄版重播、記憶修正與分段等情境。另有[按章快取鍵測試](../test/test_agent_cache_key.py)。使用專案隨附 Python 3.12.13、可匯入的 pytest 8.4.2 與 PyQt6，未驗證專案鎖定的 pytest 9.1.1。以下命令假設目前 Python 環境已安裝上述測試相依套件。

```powershell
$env:PYTHONPATH = "$PWD;$PWD\test;$PWD\desktop_qt_ui"
$env:PYTHONUTF8 = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:HF_HUB_OFFLINE = '1'
$agents = Get-ChildItem -Path test -Filter 'test_agent*.py' | ForEach-Object { $_.FullName }
$related = @(
    'test/test_api_ocr_empty_and_cancel.py'
    'test/test_api_ocr_empty_result.py'
    'test/test_api_rotation_cooldown.py'
    'test/test_prompt_preview_stability.py'
    'test/test_file_list_clipboard_paste.py'
    'test/test_editor_region_clipboard.py'
    'test/test_rich_text_rendering.py'
    'test/test_export_inmemory_payload.py'
    'test/test_editor_save_on_leave.py'
    'test/test_editor_auto_save_export_switch.py'
    'test/test_editor_export_executor.py'
    'test/test_editor_save_state.py'
    'test/test_export_folder.py'
    'test/test_editor_rich_text_replacements.py'
)
python -B -m pytest -p no:cacheprovider -q --tb=short $agents $related
```

## 96% 與成品品質驗收

1. 以至少 3 話、50 頁的獨立工作副本建立基準，鎖定同一批頁序、詞庫和摘要起點、模型、供應商、推理強度、工具版本與圖片設定。優先涵蓋小字、手寫、複雜背景與跨頁指代。先確認可用額度和實驗成本，再執行線上批次。
2. 先測現有預設，再一次只改一項。用 `agent.conversation_pages` 從 1 試到 3 或 5，關閉 `whole_chapter_conversation` 才生效。用 `agent.review_sheet_max_side` 從 0 試到 1024，觀察細字與殘字。另測 `agent.share_review_cache_key` 由關至開。固定字型樣張排序已是新版行為，若要隔離這一因素需使用相同計量程式的對照版本。分開記錄冷、暖啟動，禁止為拉高百分比而重送無用內容。
3. 在桌面開啟 A，再按「比較執行紀錄」選 B。核對章節、檔名與順序。相同檔名也要自行核對實際輸入是否一致。逐頁 p50/p95 按 `page_start` 至 `page_done` 計算，採最近秩法。各話紀錄秒數為各自 `run_start` 至最後觀察到的結束或輸出事件區間加總，可能重疊。另從工作開始量到最後一頁實際存檔，以取得端到端耗時。
4. 在專案根目錄只指定該組新紀錄。每個資料夾只讀直屬 JSONL。舊檔、重複檔、缺用量或不完整紀錄不能作為達標證明。

```powershell
python -B .\doc\REVIEW_agents_2026-12-12\cache_audit.py 'D:\實驗\A\runs'
python -B .\doc\REVIEW_agents_2026-12-12\cache_audit.py 'D:\實驗\B\runs'
```

5. 核對所有角色、重試、失敗與預檢，確保可用輸入與快取用量覆蓋率 100%，無排除檔案，且 `100 × Σcached ≥ 96 × Σprompt`。再對帳每頁未命中、輸出 token、實收費用與執行時間。CLI 的 `target96=pass` 只代表輸入檔內計量達標，仍需驗證批次範圍、供應商回報及作品品質。
6. 盲檢漏譯、誤擦、殘字、稱呼、斷行、溢框與人工修訂量。手改覆蓋須為零。抽查真實 Windows 桌面切換提示詞、貼上、編輯器離開與成品匯出。若品質下降，先把該實驗設定還原預設，保留紀錄供比較。

## 復原與下一步

- 只需關閉實驗時，將對話頁數設回 1，修復圖長邊設為 0，關閉同話共用修復鍵。這些設定不會還原已覆寫的成品。還原資料前先備份當前版本。
- 若要撤回某一項程式修正，先在相應分支檢查提交和相依性，以新提交反向套用並重跑對應測試。不要在含有未提交設定的原始工作樹做硬重設。
- 下一輪優先完成真實樣本驗收、量測總流程耗時與供應商實收，最後評估第 7.5 節延後的模型及編輯器變更。未執行磁碟清理，尤其勿直接刪除隨附 Python、模型、詞庫或作品資料。
