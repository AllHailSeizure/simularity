# Native source provenance

GRITE originated as the native C++20 engine in [AllHailSeizure/simularity](https://github.com/AllHailSeizure/simularity). Copyright (c) 2026 Nate Bosma, MIT license. The original repository retains full commit history.

**Provisional extraction source:** Simularity commit `33fb7f2dad677077f5db6a200adeb84f161b30cc` (M14.2 candidate, [PR #216](https://github.com/AllHailSeizure/simularity/pull/216), rebased atop reviewed and merged [PR #215](https://github.com/AllHailSeizure/simularity/pull/215)). This is a staging snapshot; update to the final reviewed merged source commit before requesting native extraction review or merging.

The original `cpp/src`, `cpp/include`, `cpp/cli`, `cpp/bindings`, `cpp/cmake`, and `cpp/tests` paths map to the corresponding root-level directories. All files were copied byte-for-byte except removal of existing trailing whitespace in two source lines (camera.cpp and exact.cpp). Root CMake and documentation are adapted for the independent project and optional verification adapter. No solver math, tolerance or fixture changes are part of the extraction. The license is unchanged.

The canonical thermal coefficient table consists of exactly 18,413 quantized log values, with validated SHA-256 `53ebe1014467ec962194f6231006175d1bb7e95c61d6c393a745eb4b8221f5b7`. This is the same resource as Simularity #179/#207/#208.

The independent high-precision reference attribution is in `validation/python/README.md`.
