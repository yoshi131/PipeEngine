# MUSE prefill 47

Development only. No production or release change. The CUDA attention target uses
the dimension-major FP16 key cache and token-major FP16 values directly. It has
no external model implementation dependency. Build it without setting STRATA_ROOT
using cmake --build build --target pipe2_attention after a Ninja Release configure.
The MUSE DLL uses bundled projection code. The server reads the standard tokenizer assets with muse_codec.py.

The isolated 5c47 trial used one DLL and the same route as 5c46 mode 7 across
three arms. Short tasks (16) and long tasks (8) were run once per arm. The
direct 16-token implementation preserved all visible answers, but five long
input stages took 6.489 s vs 5.864 s. Two 32-token answers failed; do not ship
that configuration. Decode lengths varied. Elapsed time alone is insufficient.

The experiment included the previous implementation for comparison. The branch
build drops that dependency and its 32 MiB temporary allocation. This distinct
binary requires validation before adoption.

## Panel reuse 48

The failed 32-token tile was removed. All kernels process 16 keys in order.
PIPE2_ATTENTION_ROWS selects one query (direct), four or eight (shared panel).
With four or eight rows, asynchronous transfers stage K and V in a 32-token
panel; each warp uses the offset of its own sliding window. All threads reach
both block barriers even on the last incomplete query block.

CPU: python tools/server_test/test_attention47.py and
python tools/server_test/test_panel48.py. These check a mathematical model
and panel addressing, not execution of CUDA instructions. A standalone
attention build and a full MUSE build using four rows both linked/compiled.
No new variant is approved for production.

## 5c82 long-context MUSE verification

Based on 94d25f0. Tree verification uses separate CUDA graphs for 8 and
16 rows at each context bucket. The upper bounds including 16 positions
are 8192, 16384, 32768 and 65536. Global attention uses 128, 256, 512
and 1024 partitions respectively. Local attention retains 33 partitions.
Above 128 partitions merge80 recomputes the live count on each replay.
The existing scratch allocation covers the largest bucket.

Build pipe2_muse as in README.md. Run python tools/server_test/test_long82.py
with NumPy and assertions enabled for CPU checks. This checks bounds and
reduction math. It does not execute GPU instructions.

The 5c80b and 5c81b experiments used the same source content in src and
the root CMake file after newline normalization. The rebuilt DLL passed the 15-case
5c82b device comparison described in README.md. The 5c81b paired study
passed 15 cases per arm on standard MUSE. Long-term stability and other model variants
were outside that study. Vendor sources and attribution remain unchanged.
