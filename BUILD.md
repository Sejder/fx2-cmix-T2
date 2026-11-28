# Building comp9

The submitted `comp9` can be rebuilt byte for byte from this tree. Everything below was checked by doing exactly that: the rebuilt `comp9` has md5 `22cd8922fabff37dc3f23da4e75f6317`.

## Toolchain

The toolchain is pinned with [devenv](https://devenv.sh) (`devenv.nix`, `devenv.yaml`, `devenv.lock`). It provides:

| tool | version |
|---|---|
| clang / clang++ | 17.0.6 (as `clang++-17`), plus `llvm-profdata-17` |
| binutils | 2.46 |
| gcc | 16.2 (only used to build the packer stub in `tools/cm_v11`) |
| static C++ runtime | gcc 13.3.0's `libstdc++.a` / `libgcc.a`. This exact store path (`/nix/store/hx59pzhi...-gcc-13.3.0`) is part of the clang 17 wrapper's closure in the pinned devenv, so it is present after `devenv shell`. Override with `GCC13=` |

The release binary links against the Ubuntu 20.04 glibc 2.31 libraries. `portable/fetch_sysroot.sh` downloads the two official `.deb` packages, checks their sha256 and unpacks them (no root needed). Set `SYSROOT=` to reuse an existing copy.

A different compiler version will most likely still produce a working compressor, but not a byte-identical one.

## Build

```bash
./build_comp9.sh out
```

The steps, with the md5 of each intermediate:

| step | file | size | md5 |
|---|---|---|---|
| PGO + LTO release build (`portable/build_portable.sh`; the profile run compresses `prof_input/input`) | `out/cmix_rel` | 400,496 | `91c789675136335d95fd7801dbf2aeb0` |
| CM packer (`tools/cm_v11/build.sh`) | `out/cmix_cm` | 134,358 | `ddfa587be5fcb819119b0153ccc2ad22` |
| dictionary code | `tools/dict2/english_main.dc3` | 57,745 | `fe4a152f33e225a1ce86a14273ebfe71` |
| article order | `tools/order2/data/order_v6min.oc` | 100,101 | `35d39601047b128ae4e7dbc06197aa68` |
| transformer weights | `models/mb5_v5.tfw5` | 2,798,179 | `abb5b79fa46a1b8f0a196a5a082db30e` |
| header (`cmix_rel -h ...`) | `out/header.dat` | 28 | `9829854c610926faf8bbeb537ba46e59` |
| **compressor** | `out/comp9` | **3,090,411** | **`22cd8922fabff37dc3f23da4e75f6317`** |

The header holds the sizes of the parts plus three numbers for the self-extracting archive: the decompressor inside `archive9` is the packed binary cut before its compression-only segment (see `tools/tailsplit/`), plus one patched offset. `tools/tailsplit/` computes them.

## Development builds

`make` with the defines in `portable/build_portable.sh` builds an unpacked `cmix`. `-DCMIX_DEV` enables the experiment switches (environment variables `CMIX_*`) used during development. Without it, all of them are compile-time constants.

The dictionary code, the article order file and the weights file are made from enwik9 and the trained model with the tools in `tools/dict2` (`dc_tool`), `tools/order2` (`oc_tool`) and `tools/tfw5` (`tfw5_convert`). The usage of each is at the top of its source file.
