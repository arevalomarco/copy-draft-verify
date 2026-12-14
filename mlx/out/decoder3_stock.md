## out/decoder3_stock: drafter Qwen/Qwen3-0.6B, 4-bit, 28 layers, window 1024; MLX 0.32.5

| prompt | tokens | plain tok/s | copy_m1 | copy_m2 | copy_m4 | three_2:2:7 | three_1:2:5 | three_4:2:7 | three_0:2:3 |
|---|---|---|---|---|---|---|---|---|---|
| c1 | 2500 | 46.0 | 1.231 | 1.223 | 1.106 | 1.243 | 1.387 | 1.226 | 1.255 |
| c3 | 2500 | 46.1 | 1.286 | 1.348 | 1.255 | 1.357 | 1.300 | 1.295 | 1.306 |
| c5 | 2500 | 46.0 | 1.264 | 1.295 | 1.324 | 1.262 | 1.356 | 1.337 | 1.305 |
| m1 | 2500 | 46.0 | 1.305 | 1.356 | 1.299 | 1.439 | 1.421 | 1.417 | 1.352 |
| m2 | 2500 | 45.3 | 1.348 | 1.383 | 1.418 | 1.525 | 1.522 | 1.487 | 1.437 |
| m4 | 2500 | 46.2 | 1.366 | 1.439 | 1.449 | 1.687 | 1.486 | 1.546 | 1.412 |
| m5 | 2500 | 45.9 | 1.291 | 1.305 | 1.232 | 1.529 | 1.569 | 1.500 | 1.419 |
| m7 | 2500 | 45.7 | 1.322 | 1.409 | 1.383 | 1.734 | 1.631 | 1.786 | 1.478 |

Mean speedup over plain decoding (95% bootstrap interval over prompts):
- copy_m1: 1.301 [1.272, 1.330]
- copy_m2: 1.345 [1.297, 1.388]
- copy_m4: 1.308 [1.229, 1.378]
- three_2:2:7: 1.472 [1.354, 1.583]; 2.94 tokens/cycle, target accepts 0.623 of tentative tokens
- three_1:2:5: 1.459 [1.383, 1.531]; 2.79 tokens/cycle, target accepts 0.653 of tentative tokens
- three_4:2:7: 1.449 [1.341, 1.564]; 3.09 tokens/cycle, target accepts 0.613 of tentative tokens
- three_0:2:3: 1.370 [1.319, 1.418]; 2.41 tokens/cycle, target accepts 0.706 of tentative tokens

Plain decoding after the drafted runs over plain decoding before them: c1 1.004, c3 0.999, c5 0.989, m1 0.973, m2 1.020, m4 0.983, m5 0.985, m7 1.003. All within 3%.

Best fixed copy setting copy_m2 (1.345x); best fixed three-level setting three_2:2:7 (1.472x).
Three levels over copy drafts, per prompt: mean 1.092 [1.033, 1.152], ahead on 7 of 8 prompts (both settings picked on these same prompts).
Output identical to plain decoding for the first (tokens): c1 84, c3 92, c5 84, m1 477, m2 268, m4 148, m5 65, m7 237
