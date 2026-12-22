# GGML sources for Muse Glimmer

This directory contains a source snapshot from the ggml directory of
[llama.cpp b13494](https://github.com/ggml-org/llama.cpp/tree/b13494/ggml).
The files are distributed under the upstream MIT license in LICENSE.

The snapshot includes the top-level GGML CMakeLists.txt, cmake and include
directories, the files directly under src, the ggml-cuda backend and the
ggml-cpu/ggml-cpu-impl.h header used by ggml-quants.c. The CUDA template
instances are shipped as sources so the build works offline.

Maya builds this copy only in the MAYA_GLIMMER_ONLY build tree. Its CMake
configuration is in cmake/glimmer.cmake in the Maya source tree. Updating
this snapshot does not change the separate third_party/ggml files used by
other engines. Keep the headers and implementations at the same revision.
Run the numerical tests in tests/glimmer after replacing the snapshot.

Glimmer extends CUDA Flash Attention for compact sliding windows. Preserve
the local changes in `src/ggml-cuda/fattn*` when refreshing this snapshot.
Parameter 5 of GGML_OP_FLASH_ATTN_EXT gives the number of omitted, fully
masked leading keys. Zero selects the original layout. The F16 128-wide
Glimmer path keeps the original vector and stream-K reduction groups.
The physical suffix starts on a 256-row boundary and includes at least
one fully masked tile at its start when keys are omitted. Run
`glimmer-swa-test` to check this contract.
