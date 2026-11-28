# Changes relative to fx2-cmix-T

This entry builds on Vladimir Ivanov's fx2-cmix-T (fx2-cmix-transformer, record of 24 July 2026, 100,424,672 bytes). fx2-cmix-T in turn builds on Kaido Orav and Byron Knoll's fx2-cmix, which builds on Byron Knoll's cmix. `writeup.md` is Vladimir's description of the transformer and is kept unchanged. This file lists what I changed on top of it.

The model, the preprocessing and the overall design are still those of fx2-cmix-T. Most of the gain comes from many small changes. They fall into five groups.

## 1. Modelling

- **Output-layer adaptation of the transformer.** The transformer's output layer is adapted online during compression and decompression: a small Adam step every 128 tokens, with weight decay. A frozen copy of the original output head is kept as a second input to the byte mixer. The mixer can then fall back to the unadapted predictions where adaptation hurts. The transformer's probabilities are passed to the mixer in fp32 without the old fp16 cap.
- **Mixer settings.** Mixer learning rates and contexts were re-tuned, and six mixers that contributed almost nothing were dropped. These settings are compile-time defaults under `CMIX_COMBO`.
- **Larger tables.** The six order-n tables of the fx2-cmix context model are twice as large.
- **Mixture of experts before the byte mixer.** A small online mixture combines three byte distributions: the adapted transformer head, the frozen base head and PPMD. Its weights are learned online, separately for 8 PPMD-confidence buckets, and its output is a further input to the byte mixer. The floor on transformer probabilities is 1e-9 instead of 1e-6.
- **Richer adaptation features.** The output-layer adaptation also sees an RMS-normalised copy of the last hidden state (stored in fp16), and skips the first layer's residual.
- **Tail sections.** Two small models cover the sections at the end of articles: one for the header/redirect lines and one for the interlanguage links. Links whose target equals the article title are written in a shorter form by the preprocessor (`[xx:=]`), and the exact inverse is applied on decompression.

## 2. Side information (counted in the compressor size)

- **Dictionary.** The dictionary is no longer stored as a separately compressed file. The compressor rebuilds it at compression time from the article text (`.main`) and stores only a compact description of 57.7 KB, down from 101.5 KB.
- **Article order.** The article order is coded with a model that uses the article link graph: 100.1 KB, down from 182 KB.
- **Transformer weights.** The weights (int4, about 6M parameters) are stored with a new codec, FX2TFWC5. Each weight row is predicted from rows already decoded, by online linear prediction plus a Gaussian copula. The decoder is integer-only and needs no libm. Neurons of hidden layers whose inputs and outputs are combined with integer arithmetic are stored in sorted order (the network computes exactly the same function), which removes the cost of coding their order. 2.80 MB, down from 2.84 MB.

## 3. Code size

- **Smaller decompressor.** Code only needed for compression sits in its own segment at the end of the binary, and the decompressor in the archive is cut before it.
- **Better packer.** The binary is packed with a small two-stage CM packer (`tools/cm_v11`).
- **Less code.** No RTTI, no LSTM, no analysis modes and terse error messages in the release build, plus size optimization for one-shot code.

## 4. Speed and portability

- **Faster matrix multiplications.** The transformer's int4 matrix multiplications use packed weights on every CPU, with an AVX-512 VNNI path picked at runtime. Both paths give bit-identical results.
- **Prefetching.** Context-map and mixer lookups are prefetched ahead of use.
- **Deterministic math.** All transcendental functions come from `src/detmath.cpp` (IEEE basic operations only) instead of libm. `-mrecip=none` is used, and floating-point contraction is controlled. The archive therefore decodes identically on Intel and AMD, on any glibc.
- **Memory layout.** Large tables use transparent huge pages, the mixer weights live in one contiguous block, and the PPMD allocator keeps low-order contexts apart from the rest. None of this changes the output.
- **Portable binary.** Release builds link against the Ubuntu 20.04 glibc 2.31 sysroot, with static libstdc++/libgcc (`portable/`).

## 5. Memory

- **PPMD temporary file.** The PPMD model's temporary file is remapped every 5000 bytes instead of every 25000. That keeps peak memory near 8 GB instead of about 10 GB, at a cost of about 20 minutes, and the output is identical. The mapping is opened with random-access advice, so the kernel does not read ahead around each page fault.

## Results

| | Size (bytes) |
|---|---|
| Compressor (comp9) | 3,090,411 |
| Archive (archive9) | 96,174,571 |
| **Total S** | **99,264,982** |
| Previous record L | 100,424,672 |

Peak RSS during compression was 7.9 GB, single core. Timings are reported with the submission.
