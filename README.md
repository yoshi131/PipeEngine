# PipeEngine v2

Windows と RTX 5060 Ti 16 GB 向けの推論エンジンです。CUDA コアと Python の OpenAI 互換 API を収録しています。開発中のソース版で、モデルや実行バイナリは含みません。

## RTX 5060 Ti 16GB 向けの設計

対象は Blackwell 世代の RTX 5060 Ti 16GB **1枚** です。別の GPU や 8GB 版での動作は未確認です。

| 箇所 | 実装 |
| --- | --- |
| CUDA ビルド | Qwen4 と MUSE の長文入力は SM 120a、MUSE のその他の CUDA 処理は SM 120 を指定します。 |
| Qwen4 のメモリ配置 | 量子化した重みを使い、トークン埋め込みと任意の PLE テーブルをホストのページ固定メモリに置いて VRAM 使用量を抑えます。 |
| MUSE の長文入力 | Blackwell の NVFP4 と cuBLASLt を利用し、行列を分割して作業領域を再利用します。 |
| モデル選択 | 起動時に指定したモデルの実装だけを読み込みます。2モデル分の重みを同時に常駐させる構成ではありません。 |

16GB は対象 GPU の搭載容量です。必要な空き VRAM とシステムメモリは重み、入力長、並列数、ほかのアプリの使用状況により変わります。

## モデルの選択

| コマンド | 専用ライブラリ | 重み |
| --- | --- | --- |
| python pipeengine.py qwen4 --help | pipe2_core.dll | PIPE2 |
| python pipeengine.py muse --help | pipe2_muse.dll | MUSE GGUF と DFlash GGUF |

起動時に一方だけを選択します。実行中の自動切替や同時ロードは行いません。専用スクリプトからも直接起動できます。重みと外部コードには信頼できるものを使用してください。

## ライセンスと謝辞

PipeEngine の独自部分は [Apache License 2.0](LICENSE) で提供します。第三者のコードには各提供元の条件が適用されます。[NOTICE](NOTICE) と [出典・ライセンス一覧](THIRD_PARTY.md) に詳細を記載しています。

Strata、PolyStrata、ggml、llama.cpp、モデルと開発ツールの作者・貢献者の皆様に感謝します。

## CPU だけで試す

Python 3.11 以降の仮想環境でリポジトリ直下から実行します。テストはモデルを読み込まず、HTTP はプロセス内で検査します。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/server_test/test_public.py
python tools/server_test/test_muse.py
python tools/server_test/test_release.py
```

## CUDA コアをビルドする

Visual Studio 2022 の C++ Build Tools、CUDA Toolkit 13 系、CMake 4 系、Ninja を用意します。x64 Native Tools Command Prompt で実行してください。対象は sm_120a です。

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

出力は build/bin の pipe2_core.dll と pipe2_bench.exe です。CUDA_PATH を使用する Toolkit のルートに設定してください。

## Qwen4 のローカル API

対応する .pipe2 重みと同じモデルの tiktoken.model、tokenizer_config.json が必要です。形式は src/pipe2_format.h、変換処理は tools/pack_pipe2.py を参照してください。変換には別途 torch と gguf が必要です。任意の GGUF への対応は保証していません。

変換する場合は、空の出力先を用意してください。分割された GGUF は全ファイルを順番に --gguf の後へ指定します。PLE テーブルがある場合は変換に --ple-out models/model.ple4、起動に --ple models/model.ple4 を追加してください。

```powershell
python tools/pack_pipe2.py --gguf models/input.gguf --out models/model.pipe2 --export-tokenizer models/tokenizer
```

既に変換済みの場合は次のコマンドだけで起動します。

```powershell
python pipeengine.py qwen4 --model models/model.pipe2 --tokenizer-dir models/tokenizer --host 127.0.0.1 --port 9000
```

起動後は GET /health、GET /v1/models、POST /v1/chat/completions が使えます。認証のないローカル用サーバーです。外部ネットワークへ公開しないでください。

## MUSE 5c46 を単独でビルドする

Strata 0.2.42 のソースを別途用意し、ルートを環境変数 STRATA_ROOT に設定します。x64 Native Tools Command Prompt で以下を実行します。Qwen4 のビルド先とは分けています。

```bat
cmake -S . -B build-muse -G Ninja -DCMAKE_BUILD_TYPE=Release "-DSTRATA_ROOT=%STRATA_ROOT%"
cmake --build build-muse --target pipe2_muse --parallel 2
```

Python 環境に gguf と Strata の terminal 側の依存パッケージが必要です。models/muse に以下を配置します。

- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
- 対応する dflash*.gguf を1個
- tokenizer/chat_template.jinja

PowerShell で CUDA_VISIBLE_DEVICES と PIPE2_MUSE_GPU_UUID に同じ単一の 5060 Ti の GPU UUID を指定し、PIPE2_MUSE_KEY にランダムな印字可能 ASCII 文字列を24文字以上設定してください。ビルド直後に信頼済みの DLL の SHA256 を控え、PIPE2_MUSE_DLL_SHA256 に設定します。起動ごとの自動再計算は避けてください。

```powershell
Get-FileHash build-muse/bin/pipe2_muse.dll -Algorithm SHA256
# 確認した値と上記の環境変数を設定した後に実行
python pipeengine.py muse --dll build-muse/bin/pipe2_muse.dll --manifest src/muse/target.csv --models models/muse --terminal "$env:STRATA_ROOT/terminal" --port 9000
```

API 呼び出しには Bearer 認証を使用します。モデルの形状検査が必要なため Python の最適化オプションは使えません。画像や任意の GGUF は対象外です。実機での応答品質や速度はこのソース版では未検証です。

## 安全に試すために

- ソース版の対象は Windows x64 です。Python 3.12、Visual Studio 2022、CUDA Toolkit 13.5、CMake 4.4、Ninja でビルドを確認しています。
- モデル、重み、チャットテンプレート、DLL、外部の Python コードは配布物に含みません。利用条件を確認し、信頼できる配布元から用意してください。
- Qwen4 の公式テンプレートを有効にすると、トークナイザーのディレクトリにある encoding_qwen4.py を実行します。MUSE は指定した terminal ディレクトリからコードを読み込みます。
- API は専用のローカル環境で使ってください。ポートをインターネットへ転送しないでください。認証情報や実際の会話ログを不具合報告に含めないでください。
- 動作報告には、モデル名、GPU、CUDA と Python のバージョン、再現手順、機密情報を除いた最小の入力例が役立ちます。
