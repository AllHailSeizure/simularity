# Native source provenance

GRITE originated as the native C++20 engine in [AllHailSeizure/simularity](https://github.com/AllHailSeizure/simularity). Copyright (c) 2026 Nate Bosma, MIT license. The original repository retains full commit history.

**Reviewed merged extraction source:** [Simularity 82effccc25d14db6b16b2a5e7bc8c9a24fed165f](https://github.com/AllHailSeizure/simularity/tree/82effccc25d14db6b16b2a5e7bc8c9a24fed165f/cpp). [PR #215](https://github.com/AllHailSeizure/simularity/pull/215) (reviewed head 9ee2cba6371f76fb5cc580d8b725537ceaed17d1) and [PR #216](https://github.com/AllHailSeizure/simularity/pull/216) (reviewed head 33fb7f2dad677077f5db6a200adeb84f161b30cc) both passed exact-current-head Codex review with no findings, all CI and wheel workflows, and were squash merged. The approved final native source tree is identical to the reviewed CLI commit. This extraction preserves that tree except the documented whitespace-only differences and standalone build/documentation changes.

The original `cpp/src`, `cpp/include`, `cpp/cli`, `cpp/bindings`, `cpp/cmake`, and `cpp/tests` paths map to the corresponding root-level directories. All files were copied byte-for-byte except removal of existing trailing whitespace in two source lines (camera.cpp and exact.cpp). Root CMake and documentation are adapted for the independent project and optional verification adapter. No solver math, tolerance or fixture changes are part of the extraction. The license is unchanged.

The canonical thermal coefficient table consists of exactly 18,413 quantized log values, with validated SHA-256 `53ebe1014467ec962194f6231006175d1bb7e95c61d6c393a745eb4b8221f5b7`. This is the same resource as Simularity #179/#207/#208.

The independent high-precision reference attribution is in `validation/python/README.md`.

### Chandrasekhar surface scattering table
The numeric Table 24 values in src/polarized_disc.cpp come from
AFD-Illinois/ipole commit 7f7a482cf91125aeeeb9c431485bba680e8941d7,
model/thin_disk/ch24_vals.txt, cited to Chandrasekhar (Radiative Transfer,
1960), under the upstream BSD-3-Clause notice in licenses/ipole-ch24-LICENSE.
The Page-Thorne radial flux, camera transport and source integration code are
independent GRITE implementations. This notice applies to the data only; the
GRITE source license is unchanged.
