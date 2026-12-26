# VLM実験ジャーナル

## 実験全体の総括

### 目的

画像をVLMに解釈させ、ロボットの進行方向に関するアクションラベルを生成する。物体検出モデルへ置き換えず、VLMの画像理解を維持したまま推論速度を改善することを目標とした。

### 実験環境

- 2026-12-06: ThinkPad T480sでTransformers/PyTorchとNVIDIA GPUを検証。
- 2026-12-20: Raspberry Pi 5 + Ubuntu 26.10でllama.cppを検証。
- 2026-12-26: ThinkPad T480sのGeForce MX150上でCUDA版llama.cppとllama-serverを検証。
- 12/6と12/20と12/26は使用したPCと実行方式が異なるため、日付をまたいだ速度の単純比較は行わない。

### 実験結果

- 12/6のTransformers/PyTorch実験では、ThinkPad T480sのMX150によるSmolVLM FP32推論が約8.64秒で最速だった。
- 12/20のRaspberry Pi 5実験では、llama.cpp版`SmolVLM-256M-Instruct-Q8_0`が16.53秒、0.0605 Hzだった。`SmolVLM2-256M-Video-Instruct-Q4_K_M`は44.35秒、0.0225 Hzで採用しなかった。
- 12/26のThinkPad T480s実験では、CUDA版llama-serverでLFM2.5-VLを検証した。LFM2.5-VL Q8_0の単段推論が平均3.54秒、0.2824 Hzで、速度の最良結果だった。
- LFM2.5-VL Q8_0を画像観測とアクション判定の二段階に分けた`test16_llama_server_two_stage.py`では、平均4.16秒、0.2407 Hz、3画像中3正解となった。速度と判定精度は別の評価結果として扱う。
- モデル量子化だけでは画像エンコーダーの処理時間を大きく短縮できなかった。

### 現在の結論

現在の最有力モデルはLFM2.5-VL-450M Q8_0である。速度を優先する場合は単段のllama-server実装が平均3.54秒、0.2824 Hzで最良だった。今回の3画像での判定結果を優先する場合は、観測とアクションを分離した`test16_llama_server_two_stage.py`が3/3正解だったが、平均4.16秒、0.2407 Hzで目標の0.25 Hzをわずかに下回った。次は画像差分、観測キャッシュ、フレーム変化時だけの再推論を検討する。

## 2026-12-26（最新追記）

### 実験環境

- ThinkPad T480s
- NVIDIA GeForce MX150、VRAM 2GB
- CUDA対応PyTorchおよびCUDA版llama.cpp
- llama.cpp実行ファイル: `/home/kenyam/tmp/llama.cpp/build-cuda/bin`
- GPUデバイス: `CUDA0`
- llama.cppの対話CLIではなく、常駐`llama-server`のHTTP APIを使用

### 実施内容

- `llama-mtmd-cli`の対話的な入力方式から、`llama-server`のOpenAI互換HTTP APIへ移行した。
- Base64形式で`test2.jpg`、`test3.jpg`、`test4.jpg`を送信し、各画像が正しく異なる入力として処理されることをSHA256と画像説明で確認した。
- `SmolVLM2-256M-Video-Instruct`の量子化レベルを比較した。
- 軽量モデル候補として`LiquidAI/LFM2.5-VL-450M-GGUF`と`ggml-org/moondream2-20250414-GGUF`を検証した。
- LFM2.5-VLでは、画像説明とアクション判定を一つの要求にまとめる方式と、二段階に分ける方式を比較した。

### 量子化・速度比較

| モデル・量子化 | 平均処理時間 | 周波数 | 備考 |
|---|---:|---:|---|
| SmolVLM2 Q4_K_M | 4.84秒 | 0.2067 Hz | 3枚とも`FOLLOW_PATH`で不正解 |
| SmolVLM2 Q8_0 | 4.81秒 | 0.2079 Hz | Q4との差は小さい |
| SmolVLM2 F16 | 7.52秒 | 0.1330 Hz | 遅くなった |
| LFM2.5-VL Q4_K_M | 3.73秒 | 0.2680 Hz | 速度は目標以上だが判定は不正解 |
| LFM2.5-VL Q8_0 | 3.54秒 | 0.2824 Hz | 単段方式では判定が不安定 |
| Moondream2 F16 | 11.28秒 | 0.0887 Hz | MX150では大きく、CPU/GPU混在になった |
| LFM2.5-VL Q8_0 二段階 | 4.16秒 | 0.2407 Hz | 正解率3/3、現時点の最良結果 |

### 二段階推論の結果

第一段階で画像から短い観測文を生成し、第二段階では画像を再送信せず、その観測文だけからアクションラベルを生成した。使用した正解ラベルは次の通り。

| 画像 | 正解 | 結果 |
|---|---|---|
| `test2.jpg` | `PASS_RIGHT` | `PASS_RIGHT` |
| `test3.jpg` | `STOP` | `STOP` |
| `test4.jpg` | `STOP` | `STOP` |

画像エンコーダー処理を一回に抑えつつ、単段方式よりも観測と判断の役割を分離できたため、アクション判定が改善した。ただし平均0.2407 Hzであり、0.25 Hzを安定して超えるには追加の工夫が必要である。

### 問題点と今後の方針

- LFM2.5-VLの単段プロンプトでは、画像を読めてもアクションラベルが`PASS_LEFT`などに偏った。
- Moondream2はllama.cppで独自のメディアマーカーとチャットテンプレートへの対応が必要で、推論も遅かった。
- 量子化はモデル本体のメモリ削減には有効だが、画像エンコーダーの処理時間を大幅には削減しなかった。
- 現在のベースラインは`test16_llama_server_two_stage.py`とする。
- 次の候補は、連続フレームの画像差分検出、観測文とアクションのキャッシュ、変化が小さい場合のVLM推論スキップである。

## 2026-12-20（最新追記）

### 実験環境

- Raspberry Pi 5
- Ubuntu 26.10
- llama.cpp、`llama-mtmd-cli`
- CPUスレッド数: 4

### 本日の総括

- `test6.py`を基準に、llama.cppで`SmolVLM-256M-Instruct-Q8_0`を使用。
- 量子化mmproj`mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`を導入したが、実行時間は16.53秒、0.0605 Hzで大幅な改善はなかった。
- `test7.py`で`SmolVLM2-256M-Video-Instruct-Q4_K_M`を比較したが、44.35秒、0.0225 Hzとなり、元のモデルより遅かった。
- SmolVLM2では画像エンコードが27チャンクに増え、出力も`FALL_LEFT, STOP`となったため採用しない。
- 画像エンコーダーが全体の主なボトルネックであり、モデル本体の量子化だけでは目標の0.25 Hzに届かない。
- 現在の推奨構成は`test6.py`、SmolVLM-256M、画像サイズ`160x120`。
- 今後は連続画像の差分を軽量に検出し、変化が小さい場合に前回のアクションを再利用する方法を検討する。

以降の記録は新しい日付をこの位置に追加し、ジャーナルを新しい順に維持する。

## 2026-12-06

### 実験環境

- ThinkPad T480s
- NVIDIA GeForce MX150、VRAM 2GB
- CUDA 12.4
- `uv`管理の仮想環境

### 実施内容

- `test.py` で `vikhyatk/moondream2` を使った画像質問応答を確認。
- `test2.py` を作成し、`HuggingFaceTB/SmolVLM-256M-Instruct` に変更。
- `transformers` 5系で削除された `AutoModelForVision2Seq` を `AutoModelForImageTextToText` に変更。
- 推論時間をモデルロード、前処理、推論、全体に分けて計測。
- CPUスレッド数を1、2、4で比較。
- `optimum-quanto` によるINT8量子化を検証したが、推論時間が悪化したため不採用。
- NVIDIAドライバの不一致を修復し、GeForce MX150をCUDAで利用可能にした。
- `uv` でCUDA版PyTorchを導入し、GPU推論を確認。
- `test.py` と `test2.py` を `test/` 配下へ移動。

### 測定結果

CPU推論（FP32、4スレッド）：約16.66秒

GPU推論（MX150、FP16）：約29.53秒

GPU推論（MX150、FP32）：約8.64秒

定常状態でのGPU推論は約8.64秒で、今回の環境ではGPU FP32が最速だった。

生成トークン数の比較は以下の通り。

- `max_new_tokens=8`: 8.59秒
- `max_new_tokens=12`: 8.46秒
- `max_new_tokens=16`: 8.76秒

生成トークン数を減らしても大きな差がなかったため、処理時間の大部分は画像エンコーダー側にあると判断した。

### 検証したが採用しなかった案

- `torch.compile` / 静的KVキャッシュ: MX150のCompute Capability 6.1がTriton GPUコンパイラの対象外で利用不可。
- Quanto INT8量子化: 推論時間が約16.66秒から約20.17秒へ悪化。
- 画像縮小: SmolVLMの画像処理で視覚トークン数が減らず、大きな高速化は確認できなかった。

### 現在の構成

- GPU: NVIDIA GeForce MX150、VRAM 2GB
- CUDA: 12.4
- PyTorch: 2.6.0+cu124
- Transformers: 5.26.0
- 推論デバイス: CUDAが利用可能ならGPU、利用できなければCPU
- GPUのデータ型: FP32
- CPUスレッド数: 4

### 今後の候補

- 同じ画像へ複数質問する場合、画像エンコード結果をキャッシュして再利用する。
- `llama.cpp` のSmolVLM GGUF版（Q8_0）とCUDAバックエンドを比較する。
- llama.cppを試す場合は、MX150向けにCompute Capability 6.1を指定してビルドする。
