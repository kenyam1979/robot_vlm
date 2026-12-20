# VLM実験ジャーナル

## 2026-12-06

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

## 2026-12-20

### 実施内容

- `test6.py`で`llama.cpp`バックエンドを使用する実験を継続。
- `VLM_BACKEND=llama.cpp`の選択状態と実行チェックポイントを表示するようにした。
- `llama-mtmd-cli`の未対応オプション`--no-display-prompt`を削除。
- `SmolVLM-256M-Instruct-Q8_0.gguf`と、量子化版mmprojの
  `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`を明示的に指定。
- 画像サイズを`80x60`へ変更して検討した後、`160x120`へ戻した。

### 測定結果

量子化mmprojを使用したllama.cpp実行：

- モデル: `SmolVLM-256M-Instruct-Q8_0.gguf`
- mmproj: `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`
- CPUスレッド数: 4
- 実行時間: 16.53秒
- 周波数: 0.0605 Hz
- 結果: `PASS_RIGHT`

画像エンコードは約2.9秒の処理を複数回実行し、合計約14.5秒を要した。生成処理よりも画像エンコードが支配的で、mmprojをQ8_0へ量子化しても体感速度はほぼ改善しなかった。また、画像を小さくしてもVLM内部で固定的な画像処理が行われるため、大幅な高速化は確認できなかった。

### 結論

量子化mmprojは正常に読み込まれたが、現在のCPU実行では目標の0.25 Hzには未到達。今後はmmproj量子化以外の画像エンコード削減方法、またはllama.cppのビジョン処理設定を検討する。

## 実験全体の総括

### 目的

画像をVLMに解釈させ、ロボットの進行方向に関するアクションラベルを生成する。物体検出モデルへの置き換えは行わず、VLMによる画像理解を維持したまま推論速度を改善することを目標とした。

### 実装の経緯

- `test.py`で`vikhyatk/moondream2`を使用したVLM実験を開始。
- `test2.py`で`HuggingFaceTB/SmolVLM-256M-Instruct`へ移行。
- `transformers`のAPI変更に対応し、`AutoModelForVision2Seq`を`AutoModelForImageTextToText`へ変更。
- `test3.py`で画像解釈を行う実験を作成。
- `test4.py`で画像解釈とアクションラベル生成を分離。
- `test5.py`でSmolVLMを使った解釈からアクション生成までの処理を作成。
- 画像サイズ、CPUスレッド数、量子化、GPU利用を比較。
- `test.py`と`test2.py`を`test/`配下へ整理。
- `test6.py`でllama.cppのGGUFモデルを使う1回のVLM推論へ移行。
- `.env`で`LLAMA_BIN`、モデル、mmproj、画像パスなどを設定可能にした。
- `test7.py`でSmolVLM2の比較実験を追加。

### Transformersでの検証

- CPU FP32・4スレッド: 約16.66秒。
- NVIDIA GeForce MX150・FP16: 約29.53秒。
- NVIDIA GeForce MX150・FP32: 約8.64秒。
- 生成トークン数を8、12、16で比較したが、大きな差はなかった。
- GPUではFP32が最速だったが、処理時間の大部分は画像エンコーダーであると判断した。
- `torch.compile`はMX150のCompute Capability 6.1との互換性のため利用できなかった。
- `optimum-quanto`によるINT8量子化は約20.17秒となり、FP32 CPUより遅くなったため採用しなかった。

### llama.cppでの検証

- Raspberry Pi 5 + Ubuntu 26.10でllama.cppをビルドして使用。
- `llama-mtmd-cli`で画像とプロンプトを同時に入力。
- 未対応だった`--no-display-prompt`を削除。
- `VLM_BACKEND=llama.cpp`を表示し、バックエンド選択と実行状況を確認可能にした。
- 実行中のモデルロード、画像エンコード、生成ログをリアルタイム表示。
- `SmolVLM-256M-Instruct-Q8_0.gguf`を使用した結果:
  - 実行時間: 16.53秒
  - 速度: 0.0605 Hz
  - 結果: `PASS_RIGHT`
- 画像エンコードは約2.9秒の処理を複数回実行し、合計約14.5秒を占めた。
- 量子化版mmproj`mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`を導入したが、体感速度はほぼ改善しなかった。
- 画像サイズを一時的に`80x60`へ下げたが、最終的には`160x120`へ戻した。

### SmolVLM2比較実験

`test7.py`で`SmolVLM2-256M-Video-Instruct-Q4_K_M`を検証した。

- 実行時間: 44.35秒。
- 速度: 0.0225 Hz。
- 画像エンコード: 27チャンク、約3秒の処理を多数回実行。
- 出力: `FALL_LEFT, STOP`。
- `FALL_LEFT`は定義済みアクションラベルではなく、出力も不正だった。

SmolVLM2は言語モデル部分をQ4へ量子化しても画像エンコードが高速化されず、元のSmolVLM-256Mより大幅に遅かった。そのため、現在のレイテンシ目標には不適切と判断した。

### 現在の結論

現在は`test6.py`と`SmolVLM-256M-Instruct-Q8_0`を基準構成とする。0.25 Hzの達成には、単純な言語モデル量子化や入力画像の縮小だけでは不十分である。主なボトルネックはmmprojによる画像エンコードである。

新しい画像ごとのエンコードを完全に省略する安全なllama.cppオプションは確認できなかった。現実的な高速化策は、連続フレーム間の画像差分を軽量処理で確認し、変化が小さい場合は前回のアクションを再利用する方法である。`--image-max-tokens`は動的解像度に対応したモデルでのみ有効なため、SmolVLMでの効果は要検証とする。

### リポジトリ管理

- GitHubリポジトリ: `kenyam1979/robot_vlm`
- HTTPSパスワード認証ではなくSSH認証を使用。
- 主要な変更はcommit後、承認を得て`origin/main`へpushした。
- 最新コミットには量子化mmproj対応、画像サイズ`160x120`への復帰、`test7.py`追加が含まれる。
