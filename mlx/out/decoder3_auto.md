## out/decoder3_auto: drafter Qwen/Qwen3-0.6B, 4-bit, 28 layers, window 1024; MLX 0.32.5

| prompt | tokens | plain tok/s | copy_m1 | copy_m2 | copy_m4 | three_2:2:7 | three_1:2:5 | three_4:2:7 | three_0:2:3 |
|---|---|---|---|---|---|---|---|---|---|
| c1 | 2500 | 44.4 | 1.194 | 1.187 | 1.289 | 1.368 | 1.334 | 1.318 | 1.279 |
| c3 | 2500 | 44.8 | 1.300 | 1.354 | 1.374 | 1.406 | 1.369 | 1.345 | 1.313 |
| c5 | 2500 | 43.9 | 1.282 | 1.290 | 1.180 | 1.391 | 1.336 | 1.265 | 1.337 |
| m1 | 2500 | 45.9 | 1.307 | 1.355 | 1.304 | 1.485 | 1.419 | 1.426 | 1.346 |
| m2 | 2500 | 46.1 | 1.334 | 1.374 | 1.352 | 1.632 | 1.615 | 1.716 | 1.426 |
| m4 | 2500 | 46.1 | 1.327 | 1.413 | 1.404 | 1.711 | 1.591 | 1.555 | 1.405 |
| m5 | 2500 | 44.9 | 1.192 | 1.256 | 1.195 | 1.472 | 1.477 | 1.417 | 1.339 |
| m7 | 2500 | 43.9 | 1.361 | 1.414 | 1.424 | 1.880 | 1.703 | 1.927 | 1.456 |

Mean speedup over plain decoding (95% bootstrap interval over prompts):
- copy_m1: 1.287 [1.241, 1.324]
- copy_m2: 1.330 [1.272, 1.378]
- copy_m4: 1.315 [1.253, 1.371]
- three_2:2:7: 1.543 [1.430, 1.663]; 3.06 tokens/cycle, target accepts 0.651 of tentative tokens
- three_1:2:5: 1.481 [1.388, 1.569]; 2.81 tokens/cycle, target accepts 0.662 of tentative tokens
- three_4:2:7: 1.496 [1.361, 1.645]; 3.12 tokens/cycle, target accepts 0.627 of tentative tokens
- three_0:2:3: 1.363 [1.323, 1.400]; 2.41 tokens/cycle, target accepts 0.706 of tentative tokens

Plain decoding after the drafted runs over plain decoding before them: c1 0.984, c3 1.008, c5 1.002, m1 1.002, m2 1.004, m4 0.995, m5 0.977, m7 0.984. All within 3%.

Best fixed copy setting copy_m2 (1.330x); best fixed three-level setting three_2:2:7 (1.543x).
Three levels over copy drafts, per prompt: mean 1.158 [1.100, 1.219], ahead on 8 of 8 prompts (both settings picked on these same prompts).
Output identical to plain decoding for the first (tokens): c1 84, c3 210, c5 66, m1 477, m2 507, m4 406, m5 32, m7 177
