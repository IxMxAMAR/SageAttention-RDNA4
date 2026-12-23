// bf16 Q/O, calls with any head not flagged group, each head on its own path, Q/O by element strides (strided HND, NHD), head_dim 88. Body in attn_i8pv.h.
#define I8PV_HD 96
#define I8PV_IN 88
#define I8PV_MIX 1
#define I8PV_BF16 1
#define I8PV_STRIDED 1
#define I8PV_NAME attn_i8pv_mix_bf16_strided_d88
#include "attn_i8pv.h"
