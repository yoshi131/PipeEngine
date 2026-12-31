# 5c68 標準モデルを別の環境で用意する

Windows x64、CPython 3.12.10 を検証。ソース一式に notices と THIRD_PARTY.md を含める。モデル、語彙、DLL、仮想環境は別に用意する。公開版の Python パッケージを使用し、Strata の設置、開発原本や他のリポジトリのパス追加は不要。実行例は展開先のルートで PowerShell を使う。

## 専用環境

~~~powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -I -m pip install --only-binary=:all: -r requirements-win312.txt
& $py -I -m pip check
& $py -I -B -X utf8 tools/server_test/test_public.py
& $py -I -B -X utf8 tools/server_test/test_muse.py
~~~

requirements-win312.txt は検証時の36パッケージの版を固定したもの。取得時はネット接続が必要。公開版 gguf 0.19.0 に Q2_0 がないため server/muse_gguf.py が MUSE 専用の読み取り処理に型42（64要素18バイト）を追加する。依存先の内部実装を利用するため、gguf の更新時は下記の実モデル検査を再実施する。Python の -O は使わない。

## 標準 MUSE

README の models/muse 構成に従い、本体 GGUF、対応する dflash*.gguf 1個、tokenizer 配下の5ファイルを同じ標準パックから用意する。5ファイルのハッシュは server/muse_codec.py に記録。他のモデルと混在させない。

~~~powershell
& $py -I -B -X utf8 tools/test_muse_codec.py models/muse
& $py -I -B -X utf8 tools/check_assets.py muse models/muse
~~~

## Qwen4

対応する40層の PIPE2 v1 重みと同一モデルの語彙を用意する。語彙だけを取り出す場合は次のコマンドで未作成のディレクトリを指定する。PyTorch は不要。既存の正しい tiktoken.model と tokenizer_config.json がある場合は抽出を省略できる。

~~~powershell
& $py -I -B -X utf8 tools/qwen4_tokenizer.py models/Qwen4-35B-A3B-Q4_K_M.gguf models/tokenizer
& $py -I -B -X utf8 tools/check_assets.py qwen4 models/model.pipe2 models/tokenizer
~~~

既定の legacy 書式で検査する。official 書式は別途信頼できる encoding_qwen4.py が必要で対象外。重みから新たに PIPE2 を作る場合は別の変換環境に torch と gguf、numpy を用意し、十分な空き領域のある新規出力先に対して次の形式を使う。変換は既存の標準設定と同じ量子化を保証しない。既存ファイルへの上書きに注意。

~~~powershell
python tools/pack_pipe2.py --gguf models/Qwen4-35B-A3B-Q4_K_M.gguf --out work/model.pipe2 --ple-out work/model.ple4
~~~

## ビルドと起動

README のビルド手順で両 DLL を作り、起動時の python は専用環境のものを使う。Qwen4 は build/bin/pipe2_core.dll を既定で参照する。対応する PLE を使う構成は起動に --ple work/model.ple4 を加える。MUSE は build-muse/bin/pipe2_muse.dll と信頼済みハッシュ、認証設定、対象GPUの UUID が必要。
