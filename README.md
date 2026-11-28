# fx2-cmix-T2

A Hutter Prize entry for enwik9. It builds on Vladimir Ivanov's fx2-cmix-T (the transformer version of Kaido Orav and Byron Knoll's fx2-cmix). See `CHANGES.md` for what is new in this version, and `writeup.md` (by Vladimir Ivanov) for how the transformer works. The original README of fx2-cmix-T is kept as `README_fx2-cmix-T.md`.

## Result

| | Bytes |
|---|---|
| comp9 (compressor) | 3,090,411 |
| archive9 (self-extracting archive) | 96,174,571 |
| **Total** | **99,264,982** |

## Running

Compress: put `comp9` and `enwik9` in an empty directory and run

```bash
cp comp9 cmix && ./cmix -e enwik9 enwik9.comp
```

This writes the self-extracting archive `archive9`. The other files it leaves behind can be ignored. It needs about 8 GB of RAM and about 25 GB of free disk space for the temporary files (most of it a sparse 14.7 GB file), and runs on a single core.

Decompress: put `archive9` alone in an empty directory and run

```bash
./archive9
```

This writes `enwik9_uncompressed`, which is identical to `enwik9`.

The binaries are x86-64 Linux executables. They need AVX2 and FMA (x86-64-v3) and glibc 2.31 or newer. On CPUs with AVX-512 VNNI a faster path is used for some matrix multiplications; the results are bit-identical either way.

## Building

See `BUILD.md`. In short: clang 17 with PGO, linked against the Ubuntu 20.04 glibc sysroot. The binary is then packed with `tools/cm_v11`, and the dictionary code, article order and transformer weights are appended to form `comp9`.

## Training the transformer

The transformer architecture and training recipes are those of fx2-cmix-T (`training_recipes/`, see `README_fx2-cmix-T.md`). The weights used here (`models/mb5_v5.tfw5`, exactly the bytes embedded in comp9) come from fx2-cmix-T's shipped model (`models/6m-q4-fp32.tch`) after two more passes over enwik9:

1. One pass with `training_recipes/pilot.py`, LR 2.5e-6, 1 epoch, on a single GPU.
2. One pass from that model with `training_recipes/pilot_c.py`, LR 1.5e-7, 10% warmup, no weight decay, 1 epoch, on a single RTX 5090.

The training data is the same as fx2-cmix-T's (`make_training_data.sh`: PPMD outputs and article boundaries). Each pass lowered the held-out loss: -0.27% after the first, -0.40% after both, relative to the original model.

For coding, the int4 weights are stored as they are. The ~28K remaining fp32 parameters (conv weights, norm gates, decay rates and so on), which the original exporter rounds to bf16, are rounded to 5 mantissa bits instead of bf16's 7. That saves ~7 KB in the weights file at a cost of ~1 KB in the archive. The file is then converted to the FX2TFWC5 format with `tools/tfw5/tfw5_convert.cpp`, and the hidden neurons are put in sorted order with `tools/tfw5a/tfw5_v5.cpp`. The reordering does not change what the network computes.

## License

GPL-3.0, like cmix and fx2-cmix (see `LICENSE`).
