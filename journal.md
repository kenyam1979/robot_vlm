# VLM実験ジャーナル

## 実験全体の総括

### 目的

画像をVLMに解釈させ、ロボットの進行方向に関するアクションラベルを生成する。物体検出モデルへ置き換えず、VLMの画像理解を維持したまま推論速度を改善することを目標とした。

### 実験環境

- 2026-12-06: ThinkPad T480sでTransformers、CPU、NVIDIA GPUの比較を実施。
- 2026-12-20: Raspberry Pi 5 + Ubuntu 26.10でllama.cppの実験を実施。
- 両日の測定値は異なるハードウェア上の結果であり、単純な速度比較には注意が必要。

### 実験結果

- `test.py`から`test7.py`まで、Moondream2、SmolVLM、llama.cpp版SmolVLM、SmolVLM2を検証。
- TransformersではNVIDIA GeForce MX150のFP32が最速で、約8.64秒。
- llama.cppの`SmolVLM-256M-Instruct-Q8_0`は16.53秒、0.0605 Hz、結果は`PASS_RIGHT`。
- 量子化mmprojを導入しても、主なボトルネックである画像エンコードは大きく短縮されなかった。
- `SmolVLM2-256M-Video-Instruct-Q4_K_M`は44.35秒、0.0225 Hzで、元のSmolVLMより遅く、出力も不正だった。

### 現在の結論

現在の推奨構成は`test6.py`、`SmolVLM-256M-Instruct-Q8_0`、画像サイズ`160x120`である。目標の0.25 Hzには未到達で、モデル本体の量子化だけでは解決しない。連続フレームの画像差分を軽量に検出し、変化が小さい場合は前回のアクションを再利用する方法を次の候補とする。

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
