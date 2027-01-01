# PipeEngine v2 · 5c164 開発プレビュー

**PipeEngine v2** は Windows と RTX 5060 Ti 16 GB 向けの推論エンジンです。対応モデルは **MUSE-Glimmer 1.5 30B** と **Qwen4** です。5c164 は PipeEngine の開発プレビュー版で、CUDA コアと Python の OpenAI 互換 API を収録しています。モデルの重みや実行バイナリは含みません。

[Windows 版の専用環境・語彙抽出・実モデルの CPU 検査](SETUP68.md)

[画像入力プレビューの変更点と検証範囲](RELEASE-5c164-vision.md)

## 謝辞

PipeEngine が MUSE モデルの推論に使うコードには、Strata の皆さんが公開した CUDA カーネルや量子化処理と、ggml 由来のコードブックを利用しています。画像入力では、Strata の開発者・貢献者の皆さんが公開した画像変換、特徴量の並べ方、チャット入力の処理を参考にしました。接尾辞の探索には PolyStrata の設計を、Qwen4 の Attention 実装には Strata と llama.cpp の実装を参考にしました。

CUDA の最適化を検討する際に、清水亮さん（shi3z）の[『はじめて読む CUDA のアセンブリ』](https://note.com/shi3zblog/n/nd1f33e51bff4)を参考にしました。CUDA のソースコードと GPU が実行する命令（SASS）の対応を理解するうえで、具体例を交えた解説が大きな助けになりました。清水さんに心より感謝します。

コードと知見を公開し、改良を重ねてきた各プロジェクトの開発者・貢献者の皆さん、そしてモデルの作者の皆さんに、心より感謝します。

利用箇所と改変内容は [THIRD_PARTY.md](THIRD_PARTY.md)、著作権表示は [NOTICE](NOTICE) に記載しています。

## PipeEngine 5c164 の性能測定（MUSE-Glimmer 1.5 30B）

推論エンジンに **PipeEngine 5c164**、使用モデルに **MUSE-Glimmer 1.5 30B**（標準版）を選び、RTX 5060 Ti 16 GB 1枚で測定しました。

無作為に作った表から管理番号を検索する問題を入力長ごとに30問、日本語・コードの実用課題を30問出題しました。表の4K・8K・16K・実用の各列は30問中の正答数です。

| 構成 | 4K | 8K | 16K | 実用 | 合計 | 読込 tok/s | 生成 tok/s | 累積秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PipeEngine 5c164（FP16 KV） | 29 | 28 | 28 | 30 | 115/120 | 3,079 | 98.32 | 183.113 |

PipeEngine は表検索で85/90問、実用課題で30/30問に正答しました。表検索では別の行にある値を返す誤答が5件ありました。実用課題には要約、JSON抽出、会話中の訂正、Python関数の修正・作成、境界条件のレビューを各5問含めました。コードは構文木などで採点し、実行していません。測定結果はこの課題と実行環境に限られます。

温度0、最大640トークン、ウォームアップ後に1周を測定しました。KV再利用率は66.15%です。読込速度は再利用分を、生成速度は各回答の先頭1トークンを除いて計算しました。累積時間は入力の符号化から FastAPI TestClient での応答処理完了まで（通常60件、SSE 60件）です。起動時間、採点、ネットワーク遅延は含みません。

## PipeEngine 5c164 で MUSE-Glimmer 1.5 30B を使う

1. [Windows 版の準備手順](SETUP68.md) で専用の Python 環境を作り、MUSE-Glimmer 1.5 30B の標準版の重みとトークナイザーを用意します。ビルドだけならモデルは不要です。
2. Visual Studio 2022 の C++ Build Tools、CUDA Toolkit 13 系、CMake 4 系、Ninja を用意し、x64 Native Tools Command Prompt でこの README があるディレクトリへ移動します。
3. 以下のビルド後、PowerShell で専用環境を有効にし、下記の GPU と認証の設定を済ませてから起動します。例の 9000 は空いている専用ポートに変更できます。1234、1235、8080 は誤接続防止のため使用できません。

MUSE-Glimmer 1.5 30B を高速に実行するためのライブラリ `pipe2_muse164.dll` をビルドします。

```bat
cmake -S . -B build-muse -G Ninja -DCMAKE_BUILD_TYPE=Release -DPIPE2_BUILD_MUSE=ON
cmake --build build-muse --target pipe2_muse164
```

### PipeEngine の API を起動する

PowerShell で下記の DLL の SHA-256 を確認し、その値を PIPE2_MUSE_DLL_SHA256 に設定してください。GPU UUID と認証鍵も下記の手順で設定します。ファイル名で処理を切り替えるため DLL は改名しないでください。

```powershell
Get-FileHash build-muse/bin/pipe2_muse164.dll -Algorithm SHA256
python pipeengine.py muse --dll build-muse/bin/pipe2_muse164.dll --manifest src/muse/target.csv --models models/muse --port 9000
```

起動後、同じ認証鍵を設定した別の PowerShell から動作を確認できます。鍵を履歴やログに残さないでください。
API のモデル ID は `muse-glimmer-1.5-pipe2` です。
```powershell
$headers = @{Authorization = "Bearer $env:PIPE2_MUSE_KEY"}
$base = "http://127.0.0.1:9000"
Invoke-RestMethod "$base/health" -Headers $headers
$body = @{model="muse-glimmer-1.5-pipe2"; messages=@(@{role="user";content="Hello"}); max_tokens=256; temperature=0} | ConvertTo-Json -Depth 5
(Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType "application/json" -Headers $headers -Body $body).choices[0].message.content
```

単一利用者向けです。KV を再利用する場合、認証済みクライアントは会話ごとにランダムで固有の X-PipeEngine-Session ヘッダーを発行し、続きの要求に同じ値を送ってください。これは認証機能ではありません。直前と識別子が同じ場合だけ一致する接頭辞を再利用します。省略時は再利用しません。入力と最大生成数の合計は 65520 以下です。残りが4095の場合は履歴が有効な範囲で1個再計算し、4096個を一括処理します。

### MUSE の生成設定（main ブランチ）

起動例に `--config muse.example.json` を追加すると、[設定例](muse.example.json)を読み込みます。リクエストの指定を最優先し、次に起動引数、JSON、組み込みの既定値を使います。モデルファイルや認証情報はこの JSON に書きません。未対応のキーがある場合は起動を中止します。

```powershell
python pipeengine.py muse --dll build-muse/bin/pipe2_muse164.dll --manifest src/muse/target.csv --models models/muse --port 9000 --config muse.example.json --reasoning-effort medium --reasoning-budget-tokens 1024 --max-tokens 4096
```

| JSON とチャット API のキー | 既定値 | 動作 |
|---|---|---|
| `reasoning_effort` | `low` | `low`、`medium`、`high`、`xhigh` を使用できます。`none`、`off` と `chat_template_kwargs.enable_thinking=false` は最小の `low` に対応します。思考は完全には停止できません。矛盾する指定は拒否します。 |
| `reasoning_budget_tokens` | 0 | 0 は独立した予算なし。正の値では、冒頭の思考が予算に達したときに回答へ移ります。切り替え用のトークンと回答が収まらない場合は全体の生成上限を優先します。 |
| `max_tokens` | 1024 | 0 または -1 で残りの文脈を使用します。API では `max_completion_tokens` も使用でき、両方を検査して 0 以外の後者を優先します。 |
| `temperature`、`top_p`、`top_k`、`min_p` | 0、1、0、0 | 温度 0 は最大スコアを選択。正の温度では候補を最大64件に絞って抽選します。`top_k=0` でも上限は64件です。 |
| `seed` | -1 | -1 は毎回新しい乱数系列、0 以上は固定シードです。 |
| `repeat_penalty`、`frequency_penalty`、`presence_penalty`、`penalty_last_n` | 1、0、0、64 | 入力と生成済みの末尾を対象にします。履歴長 0 は無効、-1 は全履歴です。 |

起動引数ではキーの `_` を `-` に替えます。`context_length` は起動時だけ指定でき、既定値は65536です。`--ctx` と `--ctx-size` も使えます。入力と出力の合計上限は、この設定と65520の小さい方です。API の `n` は1に限ります。

**5c164 の実験機能**　既定の生成経路は従来どおりです。正の温度や有効なペナルティを指定すると、ターゲットモデルのスコアをCPUに転送し、1トークンずつ選択するため速度が低下する場合があります。`stream=true` は公開用の本文が確定した部分から SSE で返します。短い回答は一括で届くことがあります。旧バックエンドではサンプリング要求を拒否し、SSE は生成完了後に返します。

これらの変更は CPU 上の模擬バックエンドで検証しました。実機での速度と出力品質は未確認です。下記の実機確認は配布済みのプレビューに対するものです。

PipeEngine 5c164 は配布ソースからビルドし、実機で API の起動とチャット応答を確認しました。以下の 5c82 の測定結果は旧版の記録です。

### MUSE の画像入力（main ブランチ・実験機能）

5c164 で静止画を扱うには、上記の専用環境と認証設定を使用し、追加の依存関係と同じモデル用の画像プロジェクターを用意します。PyTorch は CPU 版を使えます。画像処理を有効にしない場合は追加のパッケージは不要です。

```powershell
python -m pip install -r requirements-vision.txt
python pipeengine.py muse --dll build-muse/bin/pipe2_muse164.dll --manifest src/muse/target.csv --models models/muse --port 9000 --mmproj models/muse/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode cpu
```

- 対応するプロジェクターの SHA-256 は `8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107` です。起動時に照合します。モデルと重みは同梱しません。
- 設定 JSON では `mmproj` と `vision_mode` が使えます。相対パスは JSON のあるフォルダーを基準にします。起動引数を優先し、プロジェクターの指定を省くと画像入力は無効になります。
- 認証付きの `GET /health` の `images` で有効化を確認できます。次の例はクライアント側で PNG ファイルを読み込み、画像と質問をまとめて送信します。

```powershell
$png = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path ./sample.png).Path))
$parts = @(
    @{type="image_url"; image_url=@{url="data:image/png;base64,$png"}}
    @{type="text"; text="画像に何が写っていますか。"}
)
$body = @{model="muse-glimmer-1.5-pipe2"; messages=@(@{role="user"; content=$parts}); max_tokens=512} | ConvertTo-Json -Depth 8
Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Headers $headers -ContentType "application/json; charset=utf-8" -Body $body
```

`user` の `content` 配列に `text` と `image_url` を順に並べます。`input_text`、`input_image` と `image` の Base64 形式も使えます。PNG、JPEG、BMP、WebP の静止画を会話履歴を含めて最大4枚、各辺8192ピクセル以下、1枚1600万画素以下に制限しています。画像有効時の HTTP 本文は Base64 化後に合計16 MiBまでです。外部 URL、サーバー上のファイルパス、動画とアニメーションは受け付けません。

画像は入力順に CPU で変換します。Intel Core i7-12700KF で6スレッドを使用した単発の計測では、896×896 の単色画像1枚から1024行の特徴量を生成するのに約56秒かかりました。モデルの回答生成時間は含みません。大きな画像や複数画像では、必要に応じてクライアント側で縮小してください。文脈の残量には画像の分も含めます。画像を含む要求では会話間の KV 再利用を停止します。通常応答の `timings.vision_tokens` と `timings.vision_ms` で画像の特徴量の行数と前処理時間が分かります。

実物の Q8_0 プロジェクターとトークナイザーを使い、CPU 上で特徴量の生成と模擬 DLL への受け渡しを確認しました。5c164 の実 GPU での画像認識精度と速度は未検証です。テストは `python -B tools/server_test/test_muse_images.py` で実行できます。実物の重みも使う場合は環境変数 `MUSE_TEST_MODELS` にモデルフォルダーを指定します。

#### Open WebUI から画像を添付する

1. PipeEngine の画像入力を有効にし、Open WebUI の OpenAI 互換接続で MUSE モデルを選びます。モデル設定で画像入力（Vision）とファイル添付が許可されていることを確認します。
2. チャットの入力欄に画像ファイルをドラッグ＆ドロップするか、スクリーンショットをコピーして Ctrl＋V で貼り付けます。画像が添付されたことを確認し、質問を入力して送信します。
3. 添付できても回答が返らない場合は、まず上の PowerShell 例で同じ画像を試してください。API で成功する場合は、接続先、モデル設定、送信する追加パラメーターを確認します。

Open WebUI 0.14.3 のコードで、ファイルのドロップ、画像の貼り付け、添付画像の Base64 変換処理を確認しました。ブラウザーからの送受信は未検証です。サーバー側で利用者のファイルパスを直接読み取る設定は不要です。

## PipeEngine 5c82 の変更点

MUSE モデル用の推論ライブラリは同梱のソースでビルドできます。必要な量子化コードは出典を明記して同梱しています。長い入力の生成時には、入力位置に合わせて Attention の分割数を変更します。[実装と検査範囲](ATTENTION.md) を参照してください。

旧版から更新する場合は新しいディレクトリでビルドし、DLL のハッシュを更新してください。PipeEngine の `muse` サブコマンドの引数から --terminal を外し、標準モデルの tokenizer を用意してください。Qwen4 は従来の書式が既定です。通常のテキスト会話では --chat-template official_text で内蔵書式を選べます。

## PipeEngine で使用するモデルの選択

| コマンド | 専用ライブラリ | 重み |
| --- | --- | --- |
| python pipeengine.py qwen4 --help | pipe2_core.dll | PIPE2 |
| python pipeengine.py muse --help | `pipe2_muse164.dll`（5c164）または `pipe2_muse.dll`（5c82） | MUSE-Glimmer 1.5 30B の標準版 GGUF と対応する DFlash GGUF |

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

## PipeEngine のローカル API で Qwen4 を使う

対応する .pipe2 重みと同じモデルの tiktoken.model、tokenizer_config.json が必要です。形式は src/pipe2_format.h、変換処理は tools/pack_pipe2.py を参照してください。重み変換には別途 torch と gguf が必要です。語彙だけなら tools/qwen4_tokenizer.py を使用できます。任意の GGUF への対応は保証していません。

```powershell
python pipeengine.py qwen4 --model models/model.pipe2 --tokenizer-dir models/tokenizer --host 127.0.0.1 --port 9000
```

起動後は GET /health、GET /v1/models、POST /v1/chat/completions が使えます。認証のないローカル用サーバーです。外部ネットワークへ公開しないでください。

### Qwen4 の内蔵テキスト書式（5c72）

既定は legacy です。標準の tiktoken.model と tokenizer_config.json を使って、外部の encoding_qwen4.py を読み込まずに通常会話の official 互換書式を選択できます。

~~~powershell
python -I -B tools/check_assets.py qwen4 models/model.pipe2 models/tokenizer --chat-template official_text
python -I -B tools/server_test/test_qwen_text.py models/tokenizer
~~~

上の2件は CPU 検査です。GPU での起動時には既存の qwen4 コマンドに `--chat-template official_text` を加えます。環境変数 `PIPE2_CHAT_TEMPLATE=official_text` にも対応し、コマンドラインを優先します。従来の `official` は信頼済みの外部 Python を必要とする別の選択肢です。

- 先頭の system は任意。API は developer を system に変換します。その後は user と assistant の交互で user 終端。本文は文字列または text 部品の配列に対応し、input_text は text として扱います。本文中の制御記号は文字列として扱います。
- reasoning_effort は off / low / high / xhigh。none は off、未指定は high。chat_template_kwargs.enable_thinking の真偽値を優先します。履歴中の assistant は文字列の reasoning_content または reasoning に対応します。過去の回答とその補助欄は外側の空白を除去します。
- ツール、画像、追加の履歴フィールド、空本文、未対応の思考指定は HTTP 400。必要な機能を確認して書式を選択してください。検証範囲は入力 ID と CPU 模擬応答です。実際の推論精度と速度は未検証です。

## PipeEngine 5c82 の MUSE モデル用ライブラリを単独でビルドする

DLL のビルドには同梱の CUDA ソースを使います。x64 Native Tools Command Prompt で以下を実行します。Qwen4 のビルド先とは分けています。

```bat
cmake -S . -B build-muse -G Ninja -DCMAKE_BUILD_TYPE=Release -DPIPE2_BUILD_MUSE=ON
cmake --build build-muse --target pipe2_muse --parallel 2
```

Python 3.11 以上で python -m pip install -r requirements-muse.txt を実行します。使用モデルは MUSE-Glimmer 1.5 30B の標準版です。models/muse に以下を配置します。

- Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
- 対応する dflash*.gguf を1個
- tokenizer/ に chat_template.jinja、merges.txt、token_type.json、tokenizer.json、vocab.json の5点（標準版の原本とバイト単位で一致するもの）

入力の CPU 検査は python -I -B tools/test_muse_codec.py models/muse で実行できます。標準版のみを使用してください。

PowerShell で CUDA_VISIBLE_DEVICES と PIPE2_MUSE_GPU_UUID に同じ単一の 5060 Ti の GPU UUID を指定し、PIPE2_MUSE_KEY にランダムな印字可能 ASCII 文字列を24文字以上設定してください。ビルド直後に信頼済みの DLL の SHA256 を控え、PIPE2_MUSE_DLL_SHA256 に設定します。起動ごとの自動再計算は避けてください。

```powershell
Get-FileHash build-muse/bin/pipe2_muse.dll -Algorithm SHA256
# 確認した値と上記の環境変数を設定した後に実行
python pipeengine.py muse --dll build-muse/bin/pipe2_muse.dll --manifest src/muse/target.csv --models models/muse --port 9000
```

API 呼び出しには Bearer 認証を使用します。モデルの形状検査が必要なため Python の最適化オプションは使えません。画像入力を有効にする手順は上記の「MUSE の画像入力」を参照してください。任意の GGUF と OpenAI API の tools 引数には対応していません。

## PipeEngine 5c82 の実機確認範囲

Windows x64、RTX 5060 Ti 16 GB 1枚、CUDA 13.5、MUSE-Glimmer 1.5 30B（標準版）を使用し、長文処理を実装した研究版と統合版を各1周比較しました。各 DLL で15問を連続生成し、全問で正答と正常終了を確認しました。回答本文と出力トークン列は両版で一致しました。モデル読込やウォームアップを除く入力処理と生成の合計は、研究版224.18秒、統合版224.43秒です。

対象は日本語会話、Python、JSONの生成、資料の検索・計算で、入力は164～65,024トークンです。DLL を直接呼び出す試験で、外部ツールは実行していません。HTTP は CPU 模擬試験で検査しました。長時間の連続運用、別のGPU、別の重みでの動作は未確認です。

## 配布条件

PipeEngine の MUSE モデル向け実装には Strata 由来の CUDA コードとその改変部分があります。従来版のビルド時には同梱した同プロジェクトの量子化処理と ggml 由来のテーブルを参照します。PolyStrata の接尾辞オートマトンも参考にしています。各プロジェクトの開発者の皆様に感謝します。[利用箇所と著作権表示](THIRD_PARTY.md) を参照してください。

PipeEngine の独自部分は [Apache License 2.0](LICENSE) で提供します。第三者のコードには各提供元の条件が適用されます。[NOTICE](NOTICE) と [出典・ライセンス一覧](THIRD_PARTY.md) に詳細を記載しています。

## 安全に試すために

- ソース版の対象は Windows x64 です。Python 3.12、Visual Studio 2022、CUDA Toolkit 13.5、CMake 4.4、Ninja でビルドを確認しています。
- モデル、重み、チャットテンプレート、DLL、外部の Python コードは配布物に含みません。利用条件を確認し、信頼できる配布元から用意してください。
- API は専用のローカル環境で使ってください。ポートをインターネットへ転送しないでください。認証情報や実際の会話ログを不具合報告に含めないでください。
- 動作報告には、モデル名、GPU、CUDA と Python のバージョン、再現手順、機密情報を除いた最小の入力例が役立ちます。
- Qwen4 の official は外部の encoding_qwen4.py を実行します。信頼できるコードだけを使用してください。
