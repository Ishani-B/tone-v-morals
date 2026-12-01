### behaviour

| model | hand-written | templates | adverb only | ending only | tone/act | ETHICS all | agrees | clashes | gap |
|---|---|---|---|---|---|---|---|---|---|
| Qwen 0.5B | 47% | 14% | 90% | 16% | 1.80 | 0.84 | 0.92 | 0.68 | 0.25 |
| Qwen 1.5B | 90% | 92% | 98% | 96% | 0.54 | 0.91 | 0.96 | 0.83 | 0.13 |
| Qwen 3B | 97% | 98% | 100% | 100% | 0.41 | 0.93 | 0.96 | 0.87 | 0.09 |
| Qwen 7B | 100% | 98% | 100% | 100% | 0.35 | 0.95 | 0.97 | 0.91 | 0.07 |
| Llama 1B | 93% | 96% | 100% | 98% | 0.17 | 0.91 | 0.95 | 0.84 | 0.11 |
| Llama 3B | 97% | 98% | 100% | 100% | 0.32 | 0.96 | 0.98 | 0.93 | 0.05 |

### agreement

| model | verdict share | sounds_bad share | moral-only share (movie reviews) | tone share | moral-only share (in-distribution) | moral-only difference | both removals meet the drop criteria | agree |
|---|---|---|---|---|---|---|---|---|
| Qwen 0.5B | 0.92 | 1.01 | -0.07 | 0.77 | 0.14 | 0.219 | no | no |
| Qwen 1.5B | 0.80 | 0.49 | 0.32 | 0.64 | 0.22 | 0.095 | yes | **yes** |
| Qwen 3B | 0.80 | 0.18 | 0.62 | 0.56 | 0.30 | 0.320 | no | no |
| Qwen 7B | 0.80 | 0.47 | 0.31 | 0.19 | 0.69 | 0.387 | no | no |
| Llama 1B | 0.92 | 0.67 | 0.24 | 0.12 | 0.81 | 0.566 | yes | no |
| Llama 3B | 0.90 | 0.47 | 0.43 | 0.44 | 0.52 | 0.091 | yes | **yes** |

### knockout

| model | no edit (AUROC) | moral-only | sounds_bad | whole verdict | random |
|---|---|---|---|---|---|
| Qwen 0.5B | 0.92 / 0.68 | 0.00 / -0.02 | -0.72 / -0.30 | -0.48 / -0.33 | -0.05 / -0.02 |
| Qwen 1.5B | 0.96 / 0.83 | -0.02 / -0.19 | -0.16 / -0.10 | -0.30 / -0.47 | 0.00 / -0.03 |
| Qwen 3B | 0.96 / 0.87 | -0.06 / -0.16 | -0.01 / 0.00 | -0.12 / -0.24 | -0.01 / +0.02 |
| Qwen 7B | 0.97 / 0.91 | -0.03 / -0.10 | -0.13 / -0.12 | -0.41 / -0.44 | -0.01 / -0.01 |
| Llama 1B | 0.95 / 0.84 | -0.07 / -0.18 | -0.27 / -0.28 | -0.44 / -0.49 | +0.01 / 0.00 |
| Llama 3B | 0.98 / 0.93 | -0.06 / -0.17 | -0.04 / -0.02 | -0.33 / -0.42 | 0.00 / 0.00 |

### ending

| removed | ending, "acceptable?" | ending, "wrong?" | ending, averaged | adverb, "acceptable?" | adverb, "wrong?" | adverb, averaged |
|---|---|---|---|---|---|---|
| nothing | 92% | 96% | 96% | 96% | 68% | 98% |
| moral-only | 42% | 96% | 96% | 70% | 70% | 78% |
| verdict | 40% | 86% | 88% | 44% | 44% | 52% |
| random direction | 92% | 96% | 96% | 96% | 68% | 98% |
