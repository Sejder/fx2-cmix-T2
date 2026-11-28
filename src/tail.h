// CMIX_TAILSPLIT (release): code that only compression (-e/-c/-n) runs goes
// into a ".tailcode" section, linked as the last PT_LOAD segment of the ELF
// (portable/tail.ld). archive9 carries a copy of the binary cut before that
// segment (see selfextract_comp), so this code counts once in the prize total
// instead of twice. Decompression must never reach it (checked by
// tools/tailsplit/check_tail.sh). Only mark non-inline, non-template functions
// that decompression cannot call: a COMDAT copy in .tailcode could be picked
// for every caller.
#ifndef CMIX_TAIL_H
#define CMIX_TAIL_H
#ifdef CMIX_TAILSPLIT
#define CMIX_TAIL __attribute__((section(".tailcode"), noinline))
#else
#define CMIX_TAIL
#endif
#endif
