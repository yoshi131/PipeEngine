# PipeEngine 5c164 画像入力プレビュー

Windows と GeForce RTX 5060 Ti 16 GB 向けの PipeEngine に、MUSE-Glimmer 1.5 30B で画像と質問を一緒に送る機能を追加しました。画像の前処理は CPU で実行します。

**画像認識は実験段階です。** 実際の画像プロジェクターとトークナイザーを使い、生成用の入力が模擬 DLL に渡るところまで確認しました。実 GPU での画像の読み取り精度、回答時間、Open WebUI との一連の送受信は未検証です。

## 画像を試すには

1. 配布 ZIP を新しいフォルダーに展開し、README の手順で 5c164 の DLL と Python 環境を用意します。モデルの重み、画像プロジェクター、ビルド済み DLL は同梱していません。
2. 専用環境で `python -m pip install -r requirements-vision.txt` を実行します。
3. MUSE の起動コマンドに `--mmproj models/muse/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --vision-mode cpu` を追加します。認証付きの `GET /health` で `"images": true` を確認してください。

PNG、JPEG、BMP、WebP の静止画を、会話履歴を含めて最大4枚送れます。クライアント側で画像を Base64 に変換して送信します。画像を送るたびに前処理を行うため、細部が不要なら画像を縮小すると待ち時間を抑えられます。Intel Core i7-12700KF の6スレッドを使った単発測定では、896×896 の単色画像1枚の特徴量生成に約56秒かかりました。

## 前回のプレビューからの変更

- 画像とテキストを入力順に処理します。画像を含む要求では、別の要求との KV キャッシュ共有を停止します。
- 設定 JSON、起動引数、API から思考量や生成上限を指定できます。`enable_thinking=false` は MUSE の最小の思考量に対応します。
- 5c164 に固定シードでのサンプリング、繰り返し抑制、生成途中の SSE 配信を追加しました。テキスト経路は RTX 5060 Ti で通常生成、思考量の変更、固定シード、SSE を含む9件の疎通を確認しています。

## 謝辞とライセンス

Strata の CUDA カーネル、量子化処理、画像変換と特徴量の配置、PolyStrata の接尾辞探索、ggml のコードブック、llama.cpp の Attention 実装を利用・参考にしました。これらの技術を公開し改良を続けている各プロジェクトの開発者・貢献者の皆さんに感謝します。

CUDA の最適化では、清水亮さん（shi3z）の[『はじめて読む CUDA のアセンブリ』](https://note.com/shi3zblog/n/nd1f33e51bff4)を参考にしました。GPU が実行する命令を読み解くための具体的な解説に感謝します。

PipeEngine 独自部分のライセンスは Apache-2.0 です。第三者コードの出典、著作権表示、ライセンス文は同梱の `NOTICE`、`THIRD_PARTY.md`、`notices/` をご確認ください。
