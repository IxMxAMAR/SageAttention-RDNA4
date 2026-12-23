// bf16 Q/O, calls with an attention mask, each tile on its own path, Q/O by element strides, head_dim 72. Body in attn_i8pv.h.
#define I8PV_HD 80
#define I8PV_IN 72
#define I8PV_MIX 1
#define I8PV_MASK 1
#define I8PV_BF16 1
#define I8PV_STRIDED 1
#define I8PV_NAME attn_i8pv_msk_bf16_d72
#include "attn_i8pv.h"
