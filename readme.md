# KV-Ground-V2

Kingsware AI evaluates a 27B vision-language model on ScreenSpot-Pro. The task is to locate a UI element in a high-resolution screenshot from an English instruction.

[Model card](https://huggingface.co/kingsware-ai/KV-Ground-V2) · [Model files](https://huggingface.co/kingsware-ai/KV-Ground-V2/tree/main) · [Reproduction guide](REPRODUCE.md) · [ScreenSpot-Pro dataset](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro)

While the model is private, access requires a Hugging Face account with permission to read the model repository.

## Reference runs

Each row links to one run on 8 H100 GPUs at temperature 0. Accuracy is the share of predicted clicks inside the annotated boxes across the same 1,581 examples. The model card separately reports three-run means.

| Inference setting | Run | Correct | Overall | Text | Icon |
|---|---|---:|---:|---:|---:|
| T1, single call | [h100_t1_r1](results/h100_t1_r1/results.json) | 1246/1581 | 78.81% | 90.28% | 60.26% |
| T2, zoom-in | [h100_t2_r2](results/h100_t2_r2/results.json) | 1319/1581 | 83.43% | 92.73% | 68.38% |
| T3, prescale + zoom-in | [h100_t3_r1](results/h100_t3_r1/results.json) | 1331/1581 | 84.19% | 92.94% | 70.03% |
| T4, self-verify | [h100_t4_r2](results/h100_t4_r2/results.json) | 1380/1581 | 87.29% | 95.19% | 74.50% |

T1 uses one model call. T2 adds a second call on a crop. T3 also enlarges eligible screenshots before zooming. T4 uses the same model for verification, search and voting, averaging about 14 calls per example. Compare T4 with other multi-call systems.

## Reproduction

The zoom, prescale and self-verification settings were tuned on ScreenSpot-Pro. Keep this in mind when comparing methods across benchmarks.

Follow [the setup and evaluation steps](REPRODUCE.md) to prepare the dataset, serve the weights with vLLM and run the evaluation client. The [submission notebook](leaderboard_submission.ipynb) converts evaluation files to the leaderboard format. Use a distinct filename per tier when placing the four JSON files in a single input directory.

## Attribution

This repository adapts the [ScreenSpot-Pro evaluation code](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding). See the [upstream documentation and citation](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/tree/dbe00114bc53a32c61c1a267786da85967710da8) and [MIT license](LICENSE). Model licensing is documented on the model card.

## Source history

The evaluation code descends from [ScreenSpot-Pro at dbe0011](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/commit/dbe00114bc53a32c61c1a267786da85967710da8). Commit `0513ea78e8c6ce9c78b3d8914c111fbf13584ef5` introduced KV-Ground-V2. To inspect subsequent upstream changes in a fresh clone, run:

```bash
git remote add upstream https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding.git
git fetch upstream main
git log --oneline HEAD..upstream/main
git diff upstream/main...HEAD --stat
```

These commands leave the evaluation version unchanged.
