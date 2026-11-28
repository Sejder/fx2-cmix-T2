// dictfrommain_test: runs DictFromMain() (self_extract.h, CMIX_DICT_CODE) in the
// current directory (needs .main, .dict.code and ./cmix): writes .dict (checked
// by VerifyDictionary) and archive9's .dict.comp (via ./cmix -c).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include <malloc.h>
#include "../../src/readalike_prepr/self_extract.h"
int main() { DictFromMain(); printf("DictFromMain done\n"); return 0; }
