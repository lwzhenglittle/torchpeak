# tpu-v5e

| Field | Value |
| --- | --- |
| Device | TPU v5e, 1 CUs, compute capability — |
| Memory | 17.2 GB |
| Backend | tpu 0.2.0 |
| PyTorch | 2.14.1+cpu |
| Triton | — |
| Platform | Linux-6.6.159+-x86_64-with-glibc2.39 |
| Suite | probe,gemm,vec,bandwidth,resnet,gpt,llama,decode · amp bf16 · compare_compile · full scale |
| Rows | 59 total, 53 measured, 11 errors |

## Peak (measured)

| Metric | Value | Unit |
| --- | --- | --- |
| device stream | 755 | GB/s |
| host link | 1.631 | GB/s |
| matmul bf16 | 166.1 | TFLOPS |
| matmul fp16 | 139.7 | TFLOPS |
| matmul fp32 | 88.394 | TFLOPS |
| vector bf16 | 14.95 | TFLOPS |
| vector fp16 | 15.585 | TFLOPS |
| vector fp32 | 3.348 | TFLOPS |

## probe (13)

| Config | Result | Status | Note |
| --- | --- | --- | --- |
| autocast_fp16 | 1 | pass |  |
| autocast_bf16 | 1 | pass |  |
| bf16_matmul | 1 | pass |  |
| sdpa_flash | 1 | pass |  |
| sdpa_efficient | 0 | fail | error: RuntimeError: fused_sdp_choice(): no viable SDPBackend found: all supported backends are d |
| sdpa_cudnn | 0 | fail | error: RuntimeError: fused_sdp_choice(): no viable SDPBackend found: all supported backends are d |
| sdpa_math | 1 | pass |  |
| grad_scaler | 0 | fail | error: RuntimeError: operator 'aten::_amp_foreach_non_finite_check_and_unscale_' is not implement |
| channels_last | 0 | fail | error: AssertionError: channels_last not preserved |
| int8_mm | 0 | fail | error: RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature r |
| torch_compile_fwd | 1 | pass |  |
| torch_compile_bwd | 1 | pass |  |
| host_pin_memory | 1 | pass |  |

## gemm (9)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| fp32 1024x1024 | 40.122 | TFLOPS | 45.4% | 1.36 |  |
| fp32 8192x8192 | 87.872 | TFLOPS | 99.4% | 0 |  |
| fp32 m1024 k4096 n11008 | 88.394 | TFLOPS | 100.0% | 0.01 |  |
| fp16 1024x1024 | 36.271 | TFLOPS | 26.0% | 5.25 |  |
| fp16 8192x8192 | 139.7 | TFLOPS | 100.0% | 0 |  |
| fp16 m1024 k4096 n11008 | 130.6 | TFLOPS | 93.5% | 0.01 |  |
| bf16 1024x1024 | 35.026 | TFLOPS | 21.1% | 9.06 |  |
| bf16 8192x8192 | 166.1 | TFLOPS | 100.0% | 0 |  |
| bf16 m1024 k4096 n11008 | 150.2 | TFLOPS | 90.4% | 0.02 |  |

## gemv (6)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| fp32 m1 k4096 n11008 | 745.7 | GB/s | 98.8% | 0.04 |  |
| fp32 m1 k4096 n32768 | 754.5 | GB/s | 99.9% | 0.01 |  |
| fp16 m1 k4096 n11008 | 724.5 | GB/s | 96.0% | 0.04 |  |
| fp16 m1 k4096 n65536 | 749.6 | GB/s | 99.3% | 0 |  |
| bf16 m1 k4096 n11008 | 726.7 | GB/s | 96.3% | 0.05 |  |
| bf16 m1 k4096 n65536 | 750.3 | GB/s | 99.4% | 0.01 |  |

## gemm_int8 (1)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| int8 4096x4096 | — | TOPS | — | — | error: RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature r |

## gemv_int8 (2)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| int8 m32 k4096 n11008 | — | GB/s | — | — | error: RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature r |
| int8 m32 k4096 n131072 | — | GB/s | — | — | error: RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature r |

## vec_flops (6)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| fp32 chain256 | 3.348 | TFLOPS | 100.0% | 5.34 |  |
| fp16 chain256 | 15.585 | TFLOPS | 100.0% | 2.88 |  |
| bf16 chain256 | 14.95 | TFLOPS | 100.0% | 2.06 |  |
| fp32 chain256 triton-native | — | TFLOPS | — | — | error: RuntimeError: triton unavailable (platform without a native Triton backend) |
| fp16 chain256 triton-native | — | TFLOPS | — | — | error: RuntimeError: triton unavailable (platform without a native Triton backend) |
| bf16 chain256 triton-native | — | TFLOPS | — | — | error: RuntimeError: triton unavailable (platform without a native Triton backend) |

## bandwidth (10)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| read 16MiB | 282.6 | GB/s | 37.4% | 11.23 |  |
| write 16MiB | 364.8 | GB/s | 48.3% | 4.59 |  |
| copy 16MiB | 615 | GB/s | 81.5% | 3.07 |  |
| h2d 16MiB | 0.83 | GB/s | 50.9% | 3.08 |  |
| d2h 16MiB | 0.848 | GB/s | 52.0% | 1.06 |  |
| read 1024MiB | 755 | GB/s | 100.0% | 0.04 |  |
| write 1024MiB | 648 | GB/s | 85.8% | 0.74 |  |
| copy 1024MiB | 651.3 | GB/s | 86.3% | 0.62 |  |
| h2d 1024MiB | 1.631 | GB/s | 100.0% | 6.37 |  |
| d2h 1024MiB | 1.01 | GB/s | 61.9% | 4.35 |  |

## resnet50_infer (4)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| bs1 bf16 autocast eager | 66.318 | img/s | — | 7.62 |  |
| bs1 bf16 autocast compile | 1,998.4 | img/s | — | 3.53 | compile ×30.133 |
| bs32 bf16 autocast eager | 1,704.9 | img/s | — | 1.32 |  |
| bs32 bf16 autocast compile | 12,947 | img/s | — | 0.73 | compile ×7.594 |

## gpt_train (2)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| L12 d768 bs8x512 bf16 autocast eager | 43,803 | tok/s | 27.2% | 1.52 |  |
| L12 d768 bs8x512 bf16 autocast compile | 42,792 | tok/s | 26.6% | 7.05 | compile regression |

## gpt_prefill (2)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| L12 d768 bs8x512 bf16 autocast eager | 194,244 | tok/s | 40.3% | 5.99 |  |
| L12 d768 bs8x512 bf16 autocast compile | 455,197 | tok/s | 94.4% | 0.11 | compile ×2.343 |

## llama_prefill (2)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| L16 d2048 bs4x2048 bf16 autocast eager | 30,116 | tok/s | 41.5% | 0.54 |  |
| L16 d2048 bs4x2048 bf16 autocast compile | 67,221 | tok/s | 92.7% | 0.03 | compile ×2.232 |

## llama_decode (1)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| L16 d2048 bs1 bf16 | 22.683 | tok/s | 6.1% | 7.81 |  |

## gpt_decode (1)

| Config | Value | Unit | vs meas. peak | CV % | Note |
| --- | --- | --- | --- | --- | --- |
| L24 d1024 bs1 bf16 | 36.056 | tok/s | 3.9% | 4.44 |  |

## Failures

| Test | Config | Kind | Message |
| --- | --- | --- | --- |
| probe | sdpa_efficient | runtime | RuntimeError: fused_sdp_choice(): no viable SDPBackend found: all supported backends are disabled, including the fallbac |
| probe | sdpa_cudnn | runtime | RuntimeError: fused_sdp_choice(): no viable SDPBackend found: all supported backends are disabled, including the fallbac |
| probe | grad_scaler | runtime | RuntimeError: operator 'aten::_amp_foreach_non_finite_check_and_unscale_' is not implemented for TPU. Please file a feat |
| probe | channels_last | numerical | AssertionError: channels_last not preserved |
| probe | int8_mm | runtime | RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature request |
| gemm_int8 | int8 4096x4096 | runtime | RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature request |
| gemv_int8 | int8 m32 k4096 n11008 | runtime | RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature request |
| gemv_int8 | int8 m32 k4096 n131072 | runtime | RuntimeError: operator 'aten::_int_mm' is not implemented for TPU. Please file a feature request |
| vec_flops | fp32 chain256 triton-native | runtime | RuntimeError: triton unavailable (platform without a native Triton backend) |
| vec_flops | fp16 chain256 triton-native | runtime | RuntimeError: triton unavailable (platform without a native Triton backend) |
| vec_flops | bf16 chain256 triton-native | runtime | RuntimeError: triton unavailable (platform without a native Triton backend) |
