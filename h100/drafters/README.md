# Distilled drafters

The small models that the H100 decoder (`../decoder.py`) uses as the middle level, as Hugging Face model
folders (`AutoModelForCausalLM.from_pretrained("h100/drafters/L10")`). They use the tokenizer of
`Qwen/Qwen3-0.6B` (the same as Qwen3-4B's), which is not copied here.

| folder | layers | file | size | pass cost on an H100 | tokens equal to the 4B's, held-out AIME |
|---|---|---|---|---|---|
| `L10` | 10 | `model.safetensors` (float16) | 626 MB | 0.22 of a 4B pass | 0.748 (window 1,024), 0.761 (full cache) |

`L10lc` is `L10` fine-tuned further on code and long answers by `../distill/` (`../distill/README.md`). Its
config, training log (`distill_log.json`) and acceptance table (`acceptance.md`) are here; its weights are not.

## Git LFS

`model.safetensors` is stored with Git LFS (`.gitattributes` in this folder), because GitHub rejects files
over 100 MB. Install `git-lfs` before cloning or pulling, or the file arrives as a small pointer file:

```bash
git lfs install
git lfs pull
```

Checksum (SHA-256):

```
17696b58017c75b8d615f4a9c338688406e9f8a44b057d30fdd4dca9416b43b1  L10/model.safetensors
```

## How L10 was made

Trained on the cluster with an earlier distillation trainer that is not in this repository.
`L10/distill_log.json` has the arguments, the kept layers and every evaluation; `L10/acceptance.md` has the
final acceptance tables.

- Start from `Qwen/Qwen3-0.6B` (28 layers). Remove layers one at a time, each time the one whose removal
  raises the loss least on 4 calibration sequences. Kept layers: 0, 1, 2, 5, 10, 11, 18 to 21.
- Distil on Qwen3-4B's own sampled outputs (bf16, T = 0.6, top-p 0.95, top-k 20): the 16 AIME 2024 training
  problems of the split in `../decoder.py`, plus 354 AIME 2012 to 2023 problems. 370 problems, 4.6 million
  tokens.
- Target: at each position, the distribution the 4B's sampler draws from (top-20 after temperature and
  top-p), as a soft label.
- Each training sequence is the prompt plus a 1,024-token window with true position ids, which is the
  attention the drafter runs with.
- Learning rate 2e-5. The saved model is the step with the best acceptance on the 4 validation problems
  (step 14,000 of 23,000).

A 14-layer variant was distilled the same way; it is not in this repository.

Acceptance is the share of positions where the drafter, given the recorded prefix and the same per-position
noise, samples the token the 4B committed. On the 12 LiveCodeBench traces, which the drafter was not trained
on, `L10` reaches 0.573; see `L10/acceptance.md`.

## License

`L10` is a modified version of `Qwen/Qwen3-0.6B` (https://huggingface.co/Qwen/Qwen3-0.6B), which the Qwen team
releases under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). The modifications are the
layer pruning and the distillation described above. The weights here are distributed under the same license.
