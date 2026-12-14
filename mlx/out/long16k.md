## out/long16k: drafter Qwen/Qwen3-0.6B, 4-bit, 28 layers, window 1024; MLX 0.32.5

| prompt | tokens | plain tok/s | copy_m2 | three_2:2:7 |
|---|---|---|---|---|
| aime-2024-I-12 | 16384 | 33.4 | 1.362 | 1.466 |
| lcb-abc388_g | 16384 | 32.2 | 1.387 | 1.354 |

Mean speedup over plain decoding (95% bootstrap interval over prompts):
- copy_m2: 1.375 [nan, nan]
- three_2:2:7: 1.410 [nan, nan]; 3.03 tokens/cycle, target accepts 0.595 of tentative tokens

Plain decoding after the drafted runs over plain decoding before them: aime-2024-I-12 0.977, lcb-abc388_g 0.998. All within 3%.

Best fixed copy setting copy_m2 (1.375x); best fixed three-level setting three_2:2:7 (1.410x).
Three levels over copy drafts, per prompt: mean 1.026 [nan, nan], ahead on 1 of 2 prompts (both settings picked on these same prompts).
Output identical to plain decoding for the first (tokens): aime-2024-I-12 88, lcb-abc388_g 249

Speedup by output position (summed over prompts; prompts that stop early drop out of later bins):

| config | 0-4K | 4-8K | 8-16K | 16-32K |
|---|---|---|---|---|
| copy_m2 | 1.35 (2) | 1.47 (2) | 1.35 (2) | - |
| three_2:2:7 | 1.42 (2) | 1.47 (2) | 1.38 (2) | - |
