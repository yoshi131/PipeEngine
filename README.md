# PipeEngine v2

Windows と RTX 5060 Ti 16 GB 向けの推論エンジンです。CUDA コアと Python の OpenAI 互換 API を収録しています。開発中のソース版で、モデルや実行バイナリは含みません。

## モデルの選択

| コマンド | 専用ライブラリ | 重み |
| --- | --- | --- |
| python pipeengine.py qwen4 --help | pipe2_core.dll | PIPE2 |
| python pipeengine.py muse --help | pipe2_muse.dll | MUSE GGUF と DFlash GGUF |

起動時に一方だけを選択します。実行中の自動切替や同時ロードは行いません。専用スクリプトからも直接起動できます。重みと外部コードには信頼できるものを使用してください。

## CPU だけで試す

Python 3.11 以降の仮想環境でリポジトリ直下から実行します。テストはモデルを読み込まず、HTTP はプロセス内で検査します。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/server_test/test_public.py
python tools/server_test/test_muse.py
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

## 配布条件

MUSE には Strata 由来の CUDA コードとその改変部分があります。ビルド時にも同プロジェクトの量子化処理と ggml 由来のテーブルを参照します。PolyStrata の接尾辞オートマトンも参考にしています。各プロジェクトの開発者の皆様に感謝します。[利用箇所と著作権表示](THIRD_PARTY.md) を参照してください。



この版にはプロジェクト全体の利用許諾を付与するライセンスを設定していません。外部依存物とモデルの利用条件は各提供元で確認してください。
