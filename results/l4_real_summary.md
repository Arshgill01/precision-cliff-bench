| Regime | Mode | Shape | tok/s | Roofline % | HBM (GiB) | ΔLoss % | Grad Cos Min | Budget |
|---|---|---|---:|---:|---:|---:|---:|---|
| `bf16_eager` | `native` | `1024x1` | 3959.1 | 33.3% | 7.45 | +0.0000% | 1.00000 | PASS |
| `bf16_compiled` | `native` | `1024x1` | 4400.8 | 37.0% | 5.50 | -0.1149% | 0.96031 | CLIFF |
| `bf16_chunked_ce` | `native` | `1024x1` | 3876.2 | 32.6% | 6.87 | -0.0011% | 0.98790 | CLIFF |
| `fp8_frozen_base` | `native` | `1024x1` | 4111.1 | 18.7% | 6.88 | -0.0254% | 0.84760 | CLIFF |
| `fp8_base_act_int4` | `mixed` | `1024x1` | 3363.4 | 15.3% | 5.48 | +0.0064% | 0.84745 | CLIFF |
| `fp4_e2m1_adjoint` | `emulated` | `1024x1` | 3335.7 | emul (16.6%) | 6.69 | +0.0474% | 0.84307 | CLIFF |
| `bf16_eager` | `native` | `1024x4` | 3641.4 | 30.6% | 20.50 | +0.0000% | 1.00000 | PASS |
| `bf16_compiled` | `native` | `1024x4` | 4554.2 | 38.3% | 12.70 | -0.1008% | 0.96968 | CLIFF |
| `bf16_chunked_ce` | `native` | `1024x4` | 3542.9 | 29.8% | 15.03 | -0.0027% | 0.99498 | PASS |
| `fp8_frozen_base` | `native` | `1024x4` | 3809.9 | 17.4% | 15.03 | +0.0050% | 0.83927 | CLIFF |
| `fp8_base_act_int4` | `mixed` | `1024x4` | 3421.9 | 15.6% | 9.43 | +0.0185% | 0.83752 | CLIFF |
| `fp4_e2m1_adjoint` | `emulated` | `1024x4` | 3302.9 | emul (16.4%) | 10.64 | +0.0556% | 0.72935 | CLIFF |
| `bf16_eager` | `native` | `4096x1` | 3386.3 | 28.5% | 20.50 | +0.0000% | 1.00000 | PASS |
| `bf16_compiled` | `native` | `4096x1` | 3135.2 | 26.4% | 12.72 | -0.1085% | 0.93593 | CLIFF |
| `bf16_chunked_ce` | `native` | `4096x1` | 3304.5 | 27.8% | 15.02 | +0.0005% | 0.98874 | CLIFF |
| `fp8_frozen_base` | `native` | `4096x1` | 3553.7 | 16.2% | 15.02 | +0.0480% | 0.77733 | CLIFF |
| `fp8_base_act_int4` | `mixed` | `4096x1` | 3235.8 | 14.7% | 9.42 | +0.0482% | 0.65270 | CLIFF |
| `fp4_e2m1_adjoint` | `emulated` | `4096x1` | 3133.7 | emul (15.6%) | 10.63 | +0.1101% | 0.69812 | CLIFF |
| `fp8_base_act_int4` | `mixed` | `8192x1` | 2880.1 | 13.1% | 14.28 | — | — | UNANCHORED |
| `fp4_e2m1_adjoint` | `emulated` | `8192x1` | 2747.0 | emul (13.7%) | 15.50 | — | — | UNANCHORED |
