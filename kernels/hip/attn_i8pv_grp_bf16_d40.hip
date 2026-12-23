// bf16 Q/O, calls whose every head is flagged group, one K scale per 16 keys on interior tiles, contiguous HND, head_dim 40. Body in attn_i8pv.h.
#define I8PV_HD 48
#define I8PV_IN 40
#define I8PV_MIX 0
#define I8PV_BF16 1
#define I8PV_STRIDED 0
#define I8PV_NAME attn_i8pv_grp_bf16_d40
#include "attn_i8pv.h"
