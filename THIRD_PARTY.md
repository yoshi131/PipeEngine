# 参照元と第三者のコード

各プロジェクトの開発者と貢献者に感謝します。以下のライセンス表示はそれぞれの対象部分に適用されます。

| PipeEngine 側 | 参照元と利用内容 | 権利表示 |
| --- | --- | --- |
| src/muse/kernels24.inc と load24.cuh | Strata 0.2.42 の glimmer_tc16_wide.cuh のカーネルと起動マクロを重み配置に合わせて改変 | [Strata MIT](notices/Strata.txt) |
| src/muse/packed37.cuh | 同 glimmer_nvfp4_prefill.cuh を行範囲とメモリ配置に合わせて改変 | [Strata MIT](notices/Strata.txt) |
| src/muse/projection.cu | 同 nc_kquant_kernels.cu の処理を一部改変し、ビルド時に同ファイルも参照 | [Strata MIT](notices/Strata.txt) |
| src/muse の外部ヘッダーと tables.cpp | Strata の glimmer、量子化形式と ggml 由来のコードブック | [Strata MIT](notices/Strata.txt)、[ggml MIT](notices/ggml.txt) |
| server/pipe2_sam.py | PolyStrata の engine/src/poly/suffix_tree.hpp に基づく接尾辞オートマトンの考え方 | [PolyStrata MIT](notices/PolyStrata.txt) |

Qwen4 の Attention 実装では Strata の q4_attn_ref.py と llama.cpp の qwen4exp.cpp を仕様の参考にしました。tools/pack_pipe2.py のビット格納式には Strata の repack_ncx_trunk.py と共通する記述があります。

モデル、トークナイザー、CUDA Toolkit、Strata のソースツリーと Python 依存パッケージは別途用意してください。
