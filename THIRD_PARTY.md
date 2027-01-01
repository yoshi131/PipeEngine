# 参照元と第三者のコード

各プロジェクトの開発者と貢献者に感謝します。以下のライセンス表示はそれぞれの対象部分に適用されます。

| PipeEngine 側 | 参照元と利用内容 | 権利表示 |
| --- | --- | --- |
| server/muse_projector.py | Strata 0.2.42 の engine/src/glimmer/glimmer_vision.cpp にある画像変換と行配置を参考に PyTorch で実装 | [Strata MIT](notices/Strata.txt) |
| server/muse_images.py、server/pipe2_muse.py | Strata の terminal/serve/frontend.py、muse_kind.py と MUSE-Glimmer のチャットテンプレートを参考に、画像データと入力順を処理 | [Strata MIT](notices/Strata.txt) |
| src/muse/kernels24.inc と load24.cuh | Strata 0.2.42 の glimmer_tc16_wide.cuh のカーネルと起動マクロを重み配置に合わせて改変 | [Strata MIT](notices/Strata.txt) |
| src/muse/packed37.cuh | 同 glimmer_nvfp4_prefill.cuh を行範囲とメモリ配置に合わせて改変 | [Strata MIT](notices/Strata.txt) |
| src/muse/projection.cu | 同 nc_kquant_kernels.cu の処理を一部改変し、ビルド時に同梱版も参照 | [Strata MIT](notices/Strata.txt) |
| src/muse/vendor と tables.cpp | Strata の glimmer、量子化形式と ggml 由来のコードブック | [Strata MIT](notices/Strata.txt)、[ggml MIT](notices/ggml.txt) |
| server/pipe2_sam.py | PolyStrata の engine/src/poly/suffix_tree.hpp に基づく接尾辞オートマトンの考え方 | [PolyStrata MIT](notices/PolyStrata.txt) |

Qwen4 の Attention 実装では Strata の q4_attn_ref.py と llama.cpp の qwen4exp.cpp を仕様の参考にしました。tools/pack_pipe2.py のビット格納式には Strata の repack_ncx_trunk.py と共通する記述があります。

[同梱ファイルの SHA-256](src/muse/vendor/SHA256SUMS) は Strata 0.2.42 の engine/src/glimmer 直下の7ファイルと engine/include/strata/quant/strata-quant-common.h に対応します。いずれも無改変です。配布時は notices の表示を保持してください。モデル、CUDA Toolkit、Python 依存パッケージ、標準 MUSE のトークナイザー資材 は別途用意してください。

## 5c164 追加分

src/muse/fast は標準 MUSE の CUDA 処理です。量子化形式の参照先は [ggml](notices/ggml.txt) と [Strata](notices/Strata.txt) です。server/muse_fast.py は別途インストールする gguf の gguf.quants からコードブックを構成します。CUDA Runtime、cuBLAS、cuBLASLt は利用者の CUDA Toolkit を使用します。CUTLASS のソースや事前ビルドされたオブジェクトは同梱していません。上表の従来実装と権利表示も保持しています。
