# SciClaim-Reasoner

SciClaim-Reasoner is the Bonn-Juelich Informatics system for the NTCIR-19 SciClaimEval task. It verifies scientific claims against supplied table and figure evidence and supports both SciClaimEval subtasks:

- **Task 1: Claim label prediction** - predict whether one evidence item supports or refutes a claim.
- **Task 2: Claim evidence selection** - choose which of two candidate evidence items supports a claim.

This repository contains the **image-only** version of the system used for the PNG setting. Both table and figure evidence are processed from rendered PNG images. Original LaTeX or HTML table sources are not used for prediction in this release.

SciClaimEval is described on the official task website: <https://sciclaimeval.github.io/>.

## Pipeline

SciClaim-Reasoner separates evidence interpretation from final verification. Instead of asking the model to directly judge a claim from raw evidence, the system first converts the supplied table or figure image into a claim-focused intermediate representation, then verifies the claim using that representation.

The automatic pipeline has four main stages:

1. **Planner** (`modules/planner.py`)
   - Uses rules over the claim and metadata.
   - Detects evidence type, negation, context use, and claim focus.
   - Assigns one of six focus types: comparison, trend, metric value, numeric fact, ranking, or descriptive.
   - Sets routing flags for context use and additional critic-based checks.

2. **Evidence parser** (`modules/evidence_parser.py`)
   - Uses the VLM to parse rendered evidence images.
   - For tables, extracts claim-relevant values, row/column associations, header-cell relationships, formatting cues, and local observations.
   - For figures, performs claim-conditioned visual evidence extraction by identifying relevant panels, axes, legends, visual elements, entity bindings, and visual or quantitative patterns.

3. **Context retriever** (`modules/context_retriever.py`)
   - Uses the SciClaimEval `use_context` field.
   - For `use_context=no`, the verifier relies on the supplied evidence and caption.
   - For `use_context=yes`, the task-provided context is used.
   - For `use_context=other sources`, relevant paper JSON content is retrieved and distilled to clarify definitions, aliases, metric direction, experimental settings, and references to visual evidence.

4. **Verifier** (`modules/verifier.py`)
   - Predicts `Supported` / `Refuted` for Task 1 and `evidence_id_1` / `evidence_id_2` for Task 2.
   - Uses sub-claim decomposition, multi-perspective verification, critic review, correction, and output recovery for malformed or incomplete generations.
   - For Task 2, runs an evidence-order check by swapping the two evidence candidates and applies a stricter tie-breaker prompt when the two orders disagree.

For Task 2, the pipeline also uses an evidence comparator (`modules/evidence_comparator.py`) to highlight differences between the two candidates. After Task 2 prediction, `make_task1_hybrid_from_task2.py` can map Task 2 evidence choices back to paired Task 1 instances: the selected evidence is labeled `Supported`, and the other evidence in the pair is labeled `Refuted`.

The final submitted system additionally used uncertainty-guided human-in-the-loop (HITL) review for selected high-risk Task 2 cases. HITL review files are not included in this code release; the automatic uncertainty ranking logic is available in `modules/detect_task2_wrong_samples.py`.

## Results

The numbers below are from the image-only SciClaim-Reasoner system described in our paper draft and official SciClaimEval formal-test submissions. Pair accuracy applies to Task 1. Precision, recall, and F1 are macro-averaged.

### Development Set

| Output | Accuracy | Pair Accuracy | Precision | Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Task 1 pipeline | 88.5 | 82.7 | 88.4 | 88.5 | 88.5 |
| Task 1 hybrid from Task 2 | 93.7 | 94.3 | 93.7 | 93.7 | 93.7 |
| Task 2 | 94.3 | - | - | - | - |

### Development-Set HITL Case Selection Analysis

This table evaluates how well the automatic risk score identifies Task 2 errors on the development set. Gold labels are used only for this analysis, not for computing the risk score.

| Risk threshold | Selected cases | Selected errors | Selected correct | Error precision | Error recall | Oracle Task 2 accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 5.0 | 30 | 11 | 19 | 36.7 | 55.0 | 97.4 |
| 5.5 | 22 | 8 | 14 | 36.4 | 40.0 | 96.6 |
| 6.0 | 13 | 4 | 9 | 30.8 | 20.0 | 95.5 |

### Official Formal-Test Results

| Setting | Task 1 Accuracy | Task 1 Pair Accuracy | Task 1 Macro F1 | Task 2 Accuracy |
|---|---:|---:|---:|---:|
| Automatic | 93.0 | 94.0 | 93.0 | 94.0 |
| HITL, threshold 6.0 | 95.1 | 96.1 | 95.1 | 96.1 |
| HITL, threshold 5.5 | 95.7 | 96.5 | 95.7 | 96.5 |
| HITL, threshold 5.0 | 97.2 | 98.2 | 97.2 | 98.2 |

The best submitted HITL variant used threshold 5.0. It selected 54 of 436 Task 2 formal-test cases for review; the reviewer changed 20 automatic predictions. The resulting Task 2 improvements were propagated to Task 1 through the hybrid mapping.

## Repository Layout

```text
.
|-- backend.py                         # OpenAI-compatible vLLM client
|-- config.py                          # model and pipeline defaults
|-- run_task1.py                       # Task 1 Python entry point
|-- run_task2.py                       # Task 2 Python entry point
|-- make_task1_hybrid_from_task2.py    # Task 2-to-Task 1 hybrid mapping
|-- run_dev.sh                         # development-set Task 1 + Task 2 run
|-- run_test.sh                        # formal-test Task 1 + Task 2 run
|-- modules/                           # planner, parser, retriever, verifier, utilities
|-- eval_scripts/                      # SciClaimEval evaluation script
`-- requirements.txt
```

Generated outputs, logs, datasets, model caches, and submission artifacts are intentionally not included.

## Data Layout

Place the SciClaimEval data under `SOURCE/` inside the repository root:

```text
SOURCE/
|-- dataset_development/
|   `-- data/
|       |-- dev_task1_release.json
|       |-- dev_task2_release.json
|       |-- figures/
|       |-- papers/
|       |-- tables_png/
|       `-- tables/
`-- dataset_formal_run/
    `-- data/
        |-- test_task1_release.json
        |-- test_task2_release.json
        |-- figures/
        |-- papers/
        |-- tables_png/
        `-- tables/
```

Evidence paths in the JSON files are expected to be relative to the corresponding `data/` directory.

## Installation

Create an environment and install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The default model is `Qwen/Qwen3.6-35B-A3B`, served through vLLM with an OpenAI-compatible API.

## Running

Run all commands from the repository root.

### Development Set

Start a vLLM server automatically and run Task 1 and Task 2 sequentially:

```bash
GPU=0 VLLM_PORT=8000 bash run_dev.sh
```

Use an already running OpenAI-compatible vLLM endpoint:

```bash
START_VLLM=0 BASE_URL=http://localhost:8000/v1 bash run_dev.sh
```

Default development outputs:

```text
output/qwen3.6-35b-a3b/task1_seed22/figure_claim_qa_predictions.json
output/qwen3.6-35b-a3b/task2_seed22/figure_claim_qa_predictions.json
output/qwen3.6-35b-a3b/task1_seed22/task1_hybrid_from_task2_predictions.json
```

### Formal Test Set

Run Task 1 and Task 2 on the formal-test files:

```bash
GPU=0 VLLM_PORT=8000 bash run_test.sh
```

Use an already running endpoint:

```bash
START_VLLM=0 BASE_URL=http://localhost:8000/v1 bash run_test.sh
```

Default formal-test outputs:

```text
output/qwen3.6-35b-a3b/formal_seed22/task1/figure_claim_qa_predictions.json
output/qwen3.6-35b-a3b/formal_seed22/task2/figure_claim_qa_predictions.json
output/qwen3.6-35b-a3b/formal_seed22/task1/task1_hybrid_from_task2_predictions.json
```

### Useful Options

The shell scripts expose common settings through environment variables:

```bash
MODEL=Qwen/Qwen3.6-35B-A3B \
GPU=0 \
VLLM_PORT=8000 \
SEED=22 \
MAX_SAMPLES=20 \
bash run_dev.sh
```

Important defaults:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `Qwen/Qwen3.6-35B-A3B` | model served by vLLM |
| `GPU` | `0` | value for `CUDA_VISIBLE_DEVICES` |
| `VLLM_PORT` | `8000` | vLLM server port |
| `BASE_URL` | `http://localhost:${VLLM_PORT}/v1` | OpenAI-compatible endpoint |
| `DATA_DIR` | split-specific `SOURCE/.../data` | SciClaimEval data directory |
| `SEED` | `22` | deterministic input shuffle seed |
| `MAX_SAMPLES` | empty | optional debugging limit |
| `START_VLLM` | `1` | start vLLM inside the script |

The seed controls sample order only; it is not passed to model decoding.

## Main Inference Configuration

| Item | Setting |
|---|---|
| Base model | `Qwen/Qwen3.6-35B-A3B` |
| Serving backend | vLLM OpenAI-compatible API |
| Evidence input | rendered table and figure images |
| vLLM maximum model length | 32768 |
| Verifier output token budget | 8192 |
| Parser output token budget | 3072 |
| Comparator output token budget | 1024 |
| Context distillation output token budget | 512 |
| Task 2 tie-breaker output token budget | 4096 |
| Multi-perspective verifier prompts | 3 |
| Verifier temperature | 0.1 |
| Critic temperature | 0.2 |
| Extraction temperature | 0.0 |
| Tie-breaker temperature | 0.0 |

Extraction-oriented stages and the Task 2 tie-breaker disable thinking. Main verification, multi-perspective verification, evidence-order checking, critic review, and correction use reasoning mode.

## Evaluation

For development-set evaluation, predictions can be scored with the SciClaimEval evaluation script included under `eval_scripts/`. The shell scripts call the task runners with evaluation enabled for the development set and disabled for the hidden-label formal test set.

## Citation

If you use this repository or the SciClaim-Reasoner system, please cite our system paper. The BibTeX entry will be added here after the paper is finalized or published.

Please also cite the SciClaimEval benchmark when using the task data or evaluation setting:

```bibtex
@inproceedings{ho-etal-2026-sciclaimeval,
  title = {SciClaimEval: Cross-modal Claim Verification in Scientific Papers},
  author = {Ho, Xanh and Wu, Yun-Ang and Kumar, Sunisth and Xia, Tian Cheng and Boudin, Florian and Greiner-Petter, Andre and Aizawa, Akiko},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  month = {May},
  year = {2026},
  pages = {11060--11071},
  address = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association (ELRA)},
  editor = {Piperidis, Stelios and Bel, N{\'u}ria and van den Heuvel, Henk and Ide, Nancy and Krek, Simon and Toral, Antonio},
  doi = {10.63317/4ap9rg2gnwmf}
}
```

Task website: <https://sciclaimeval.github.io/>

## Notes

- The SciClaimEval dataset is not redistributed in this repository.
- The default API key `token-abc123` is a dummy value accepted by local vLLM servers.
- Full reproduction requires the same model, serving backend, data files, and image evidence paths used during inference.
- LLM serving can still introduce small nondeterministic differences depending on backend version and runtime configuration.
