<h1 align="center">MM-OPD</h1>
<p align="center"><strong>Towards One More Bottleneck Between Perception and Reasoning</strong></p>
<p align="center">
  <a href="https://arxiv.org/abs/2609.32690"><img src="https://img.shields.io/badge/arXiv-2609.32690-B31B1B?logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://huggingface.co/JosephTong/MM-OPD-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-MM--OPD--4B-65518D" alt="MM-OPD-4B on Hugging Face"></a>
  <a href="https://huggingface.co/JosephTong/MM-OPD-9B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-MM--OPD--9B-65518D" alt="MM-OPD-9B on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/JosephTong/MM-OPD-32K"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-MM--OPD--32K-356E91" alt="MM-OPD-32K on Hugging Face"></a>
  <a href="#training"><img src="https://img.shields.io/badge/Training-Quickstart-D56732?logo=pytorch&amp;logoColor=white" alt="Training quickstart"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-117C64?logo=latex&amp;logoColor=white" alt="BibTeX citation"></a>
</p>

💡 **Multimodal on-policy self-distillation with privileged information.**

A model can read every label on a chart and still add the wrong two bars.
MM-OPD trains vision-language models to select the visual evidence that matters
for the question. During training, a frozen copy of the model can also read
an image caption or the code that drew a chart or diagram.
**At inference time, the model needs only the image and question.**

![MM-OPD training diagram. The student answers from the chart and question. A frozen teacher uses the plotting code to refine the next-token targets.](assets/method.png)

The chart asks for the combined investment in **Forex** and **Mutual Funds**.
The teacher can read the values **20** and **60** directly from the plotting
code. The student must find the two bars in the chart to get **80**.

At each step of the student's response, the teacher scores the next token
using the image and question, the same inputs with the code, and the code
alone. MM-OPD discounts preferences induced by the code alone and uses the
remaining signal to refine the image-and-question prediction.
See the [teacher inputs](mm_opd/prompting/teacher_view.py) and
[distillation loss](mm_opd/losses/mmopd.py).

## 📊 Results

Selected scores from [Table 1 of the paper](https://arxiv.org/html/2609.32690v1#S4.T1).
Each pair compares the original Qwen3.5 model with its MM-OPD checkpoint.

| Benchmark | Qwen3.5-4B | MM-OPD-4B | Qwen3.5-9B | MM-OPD-9B |
| :--- | ---: | ---: | ---: | ---: |
| MMStar | 72.9 | **74.6** | 74.9 | **75.9** |
| DynaMath | 72.4 | **74.0** | 75.0 | **77.7** |
| We-Math | 71.1 | **74.4** | 73.0 | **76.5** |
| LogicVista | 66.7 | **69.4** | 67.3 | **73.4** |
| HR-Bench 8K | 75.1 | **80.5** | 77.6 | **78.4** |
| CharXiv (RQ) | 65.9 | **68.8** | 69.0 | **71.2** |

<a name="training"></a>

## 🚀 Training

The training scripts default to eight GPUs on one node. Run these commands
from the repository root on Linux x86_64. See [INSTALL.md](INSTALL.md) for
existing Python 3.12 environments and installation checks.

```bash
conda create -n mm-opd --override-channels -c conda-forge \
  python=3.12 pip cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-cccl
conda activate mm-opd
python -m pip install -r requirements.txt -e ./verl -e .
python -m pip check
```

[MM-OPD-32K](https://huggingface.co/datasets/JosephTong/MM-OPD-32K) contains
32,298 samples spanning visual question answering, mathematical reasoning,
and chart understanding. Download it once for both model sizes.

```bash
export DATA_ROOT="$PWD/datasets/MM-OPD-32K"
hf download JosephTong/MM-OPD-32K --repo-type dataset --local-dir "$DATA_ROOT"
```

Choose one of the following runs. Both initialize the student and the frozen
teacher from the same Qwen3.5 base checkpoint.

**Qwen3.5-4B**

```bash
export STUDENT_MODEL="$PWD/model_ckpt/Qwen3.5-4B"
hf download Qwen/Qwen3.5-4B --local-dir "$STUDENT_MODEL"
bash scripts/run-qwen35-4b-mm-opd.sh
```

**Qwen3.5-9B**

```bash
export STUDENT_MODEL="$PWD/model_ckpt/Qwen3.5-9B"
hf download Qwen/Qwen3.5-9B --local-dir "$STUDENT_MODEL"
bash scripts/run-qwen35-9b-mm-opd.sh
```

Append `--cfg job` to either training command to inspect its configuration
without loading weights. See the [training guide](scripts/README.md) for
hyperparameters, custom datasets, and checkpoint export.

<a name="citation"></a>

## 📖 Citation

```bibtex
@misc{tong2026mmopd,
  title         = {{MM-OPD}: Towards One More Bottleneck Between Perception and Reasoning},
  author        = {Jintao Tong and Yujing Lou and Zhanming Shen and Jiaqi Gu and
                   Lubin Fan and Ruixuan Li and Yue Wu and Jieping Ye and Yixiong Zou},
  year          = {2026},
  eprint        = {2609.32690},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.32690}
}
```

## 🙏 Acknowledgments

MM-OPD builds on [Qwen3.5](https://github.com/QwenLM/Qwen3.5) and
[verl](https://github.com/verl-project/verl). The [bundled verl package](verl/README.md)
includes local changes, its [license](verl/LICENSE), and [notices](verl/Notice.txt).
