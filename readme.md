# KV-Ground-V2

[Hugging Face Model](https://huggingface.co/kingsware-ai/KV-Ground-V2) · [Reproduction Guide](https://github.com/kingsware-ai/KV-Ground-V2/blob/main/REPRODUCE.md) · [Evaluation Results](https://github.com/kingsware-ai/KV-Ground-V2/tree/main/results) · [ScreenSpot-Pro Leaderboard](https://gui-agent.github.io/grounding-leaderboard/)

**KV-Ground-V2** is a 27B vision-language model developed by [Kingsware AI](https://github.com/kingsware-ai) for high-resolution GUI grounding, fine-tuned from [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B).

Given a screenshot and a natural language instruction, the model predicts the coordinates of the target UI element.

This repository contains the inference code, evaluation scripts, and reference results for KV-Ground-V2 on ScreenSpot-Pro.

## ScreenSpot-Pro Results

We evaluate the same model under four inference settings on all 1,581 ScreenSpot-Pro samples.

| Tier | Inference Setting | Model Calls | Accuracy (%) |
|---|---|---:|---:|
| T1 | Model only | 1 | **78.79 ± 0.10** |
| T2 | Zoom-in | 2 | **83.45 ± 0.29** |
| T3 | Zoom-in + Prescale 1.5× | 2 | **84.12 ± 0.17** |
| T4 | Self-verify Agent | ~14 | **87.12 ± 0.35** |

Results are reported as the mean and sample standard deviation of three independent runs on 8× NVIDIA H100 GPUs, using the same model weights.

T1 and T2 are recommended for practical use. T4 explores the model's capability through multi-step self-verification using KV-Ground-V2 alone.

For detailed evaluation settings, comparisons, and limitations, see the [Hugging Face model card](https://huggingface.co/kingsware-ai/KV-Ground-V2).

## Reproduction

See [REPRODUCE.md](https://github.com/kingsware-ai/KV-Ground-V2/blob/main/REPRODUCE.md) for complete instructions on:

- Setting up the evaluation environment
- Downloading the dataset and model weights
- Serving KV-Ground-V2 with vLLM
- Running all four inference settings
- Computing evaluation metrics across multiple runs

## Reference Results

The [results](https://github.com/kingsware-ai/KV-Ground-V2/tree/main/results) directory contains one representative run per tier, selected as the run closest to its three-run mean.

| Tier | Reference Run | Correct / Total | Accuracy |
|---|---|---:|---:|
| T1 | [h100_t1_r1](https://github.com/kingsware-ai/KV-Ground-V2/tree/main/results/h100_t1_r1) | 1,246 / 1,581 | 78.81% |
| T2 | [h100_t2_r2](https://github.com/kingsware-ai/KV-Ground-V2/tree/main/results/h100_t2_r2) | 1,319 / 1,581 | 83.43% |
| T3 | [h100_t3_r1](https://github.com/kingsware-ai/KV-Ground-V2/tree/main/results/h100_t3_r1) | 1,331 / 1,581 | 84.19% |
| T4 | [h100_t4_r2](https://github.com/kingsware-ai/KV-Ground-V2/tree/main/results/h100_t4_r2) | 1,380 / 1,581 | 87.29% |

## Acknowledgements

This repository is built upon the official [ScreenSpot-Pro evaluation framework](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding). We thank the authors for their valuable contribution to GUI grounding research.

The original repository history, license, and documentation are preserved.

---

<details>
<summary><strong>Original ScreenSpot-Pro README</strong></summary>

# [ScreenSpot-Pro](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding): GUI Grounding for Professional High-Resolution Computer Use
![Contributions welcome](https://img.shields.io/badge/contributions-welcome-orange.svg?style=for-the-badge)
[![Research Paper](https://img.shields.io/badge/Paper-brightgreen.svg?style=for-the-badge)](https://likaixin2000.github.io/papers/ScreenSpot_Pro.pdf)
[![Huggingface Dataset](https://img.shields.io/badge/Dataset-blue.svg?style=for-the-badge)](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro)
[![Leaderboard](https://img.shields.io/badge/Leaderboard-8A2BE2?style=for-the-badge)](https://gui-agent.github.io/grounding-leaderboard)

## 📢 Updates
(May 19, 2025) 🔥🔥🔥 We're excited to introduce our new model, [SE-GUI](https://github.com/YXB-NKU/SE-GUI)!  It achieves **47.2%** accuracy with a **7B model** and **35.9%** with a **3B model** — trained on just **3k open-source samples**. Check out [the arxiv paper](https://arxiv.org/pdf/2505.12370)!

(Feb 21, 2025) We’re excited to see our work acknowledged and used as a benchmark in several great projects: [Omniparser v2](https://www.microsoft.com/en-us/research/articles/omniparser-v2-turning-any-llm-into-a-computer-use-agent/), [Qwen2.5-VL](https://arxiv.org/pdf/2502.13923), [UI-TARS](https://arxiv.org/pdf/2501.12326), [UGround](https://x.com/ysu_nlp/status/1882618596863717879), [AGUVIS](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding/issues/2), ...

(Jan 4, 2025) The paper and dataset are released. Please also check out [ScreenSpot-v2-variants](https://huggingface.co/datasets/likaixin/ScreenSpot-v2-variants) which contains more instruction styles (original instruction, action, target UI description, and negative instructions).

## Set Up

Before you begin, ensure your environment variables are set:

- `OPENAI_API_KEY`: Your OpenAI API key.

## Evaluation
Use the shell scripts to launch the evaluation. 
```bash 
bash run_ss_pro.sh
```
or
```bash 
bash run_ss_pro_cn.sh
```

# Citation
Please consider citing if you find our work useful:
```plain
@inproceedings{
    li2025screenspotpro,
    title={ScreenSpot-Pro: {GUI} Grounding for Professional High-Resolution Computer Use},
    author={Kaixin Li and Meng Ziyang and Hongzhan Lin and Ziyang Luo and Yuchen Tian and Jing Ma and Zhiyong Huang and Tat-Seng Chua},
    booktitle={Workshop on Reasoning and Planning for Large Language Models},
    year={2025},
    url={https://openreview.net/forum?id=XaKNDIAHas}
}
```

</details>
