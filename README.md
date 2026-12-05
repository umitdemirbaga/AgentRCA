# AgentRCA

**Uncertainty-Aware Agentic AI for Early Root Cause Identification in Distributed Microservices**

AgentRCA evaluates a bounded, sequential root cause analysis (RCA) policy on recorded microservice telemetry. The controller starts with statistical metric rankings, requests distributed trace or log evidence when the selected policy permits it, and stops at one of four post-injection checkpoints (30, 60, 120 or 180 seconds). Modality-specific logistic regression rankers and stopping thresholds are calibrated on grouped training folds. An optional retrieval-assisted local LLM verifier is evaluated separately.

Authors: 

Efekan Celik, Department of Software Engineering, Ankara University, Türkiye.

Umit Demirbaga, Department of Software Engineering, Ankara University, Türkiye.

## Dataset

The experiments use the **RE2-OB** subset of [RCAEval](https://github.com/phamquiluan/RCAEval), based on the Online Boutique microservice system. It contains 90 fault-injection incidents: five injected services, six fault types (CPU, delay, disk, loss, memory and socket), and three repetitions per service–fault scenario. The five injected services are checkoutservice, currencyservice, emailservice, productcatalogservice and recommendationservice. Other observable services are retained as ranking candidates.

The notebooks download the [RCAEval Parquet distribution](https://huggingface.co/datasets/phamquiluan/RCAEval), using `cases.parquet` to select RE2-OB and the per-incident `metrics.parquet`, `logs.parquet`, `traces.parquet` and `inject_time.txt` files. Raw data are not redistributed in this repository. The notebooks use a 300-second pre-injection reference window; the 300-second post-injection baseline is exploratory and is not part of the adaptive decision policy.

Dataset reference:

L. Pham, H. Zhang, H. Ha, F. Salim, and X. Zhang, “RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data,” in *Companion Proceedings of the ACM Web Conference 2025*, pp. 777–780, 2025. [DOI: 10.1145/3701716.3715290](https://doi.org/10.1145/3701716.3715290).

## Setup

The original notebooks were run with Python 3.11.10. Use Python 3.11 or a compatible environment.

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name agentrca --display-name "Python (AgentRCA)"
jupyter lab
```

Open the notebooks from the repository root, select the AgentRCA kernel, and run the cells in order. Internet access is required to download the benchmark; allow several gigabytes for raw telemetry and intermediate tables. The first four notebooks require no LLM server or API key.

## Experimental workflow

| Notebook | Purpose |
| --- | --- |
| [01_Data_Preparation.ipynb](01_Data_Preparation.ipynb) | Download RE2-OB, calculate robust metric anomaly scores, and evaluate the fixed-horizon baseline. |
| [02_Adaptive_RCA_Controller.ipynb](02_Adaptive_RCA_Controller.ipynb) | Construct three scenario-grouped folds and calibrate the adaptive metrics-only baseline. |
| [03_Multimodal_Evidence_Tools.ipynb](03_Multimodal_Evidence_Tools.ipynb) | Calculate service-level log distribution/rate deviations and completed-span latency/rate evidence. |
| [04_Multimodal_RCA_Evaluation.ipynb](04_Multimodal_RCA_Evaluation.ipynb) | Evaluate modality ablations, nested policy calibration, held-out AgentRCA decisions, matched checkpoints and tool invocation counts. |
| [05_LLM_Agent_Verification.ipynb](05_LLM_Agent_Verification.ipynb) | Retrieve similar training incidents, verify deadline predictions with a local LLM, and apply evidence-gated acceptance. |
| [06_Visualisation.ipynb](06_Visualisation.ipynb) | Generate the experimental figures from the saved baseline and retrieval-assisted results. |

The notebooks create `data/raw/` (download cache), `data/processed/` (case index, partitions and evidence tables) and `results/` (evaluation tables) automatically. Key outputs include `temporal_baseline.parquet`, `multimodal_fusion_comparison.parquet`, `agentrca_calibration.parquet`, `agentrca_comparison.parquet`, `matched_checkpoint_comparison.parquet`, `tool_invocation_efficiency.parquet` and, if notebook 05 is run, `results/llm_retrieval/final_system_comparison.parquet`. Notebook 06 exports four experimental figures to `figures/` in SVG, PDF and PNG formats. For the full paper workflow, run notebooks 01–06 in order; notebook 06 expects the results of notebook 05.

## Optional LLM experiment

Install [Ollama](https://ollama.com), start its local server (if not already running) and obtain the model:

```bash
ollama pull qwen3:8b
```

Notebook 05 uses `http://localhost:11434` by default; set the `OLLAMA_URL` environment variable to change the endpoint. The reported experiment used Qwen3 8B in non-thinking mode on CPU (four threads), temperature 0, seed 42, context length 8,192 and at most 220 generated tokens. Check the model digest and quantisation locally before comparing runs. Inference times depend on hardware and model-loading state.

Only incidents reaching the 180-second metric deadline are verified. Candidates are the union of the top three statistical metric, metrics-plus-traces and full multimodal rankings and observable root causes retrieved from historical cases. Up to five distinct scenario groups are retrieved from the corresponding outer training fold, using modality-specific distances over metric histories and deadline log/trace evidence. Scaling and imputation are based on training data. The prompt contains historical diagnoses and observed evidence, but neither the test labels nor the controller decision as an explicit input.

The model selects a candidate service or abstains. A change is accepted only when the selected candidate is supported by an unambiguous historical plurality of at least two groups or is ranked first by both learned fusion rankers with observed log and trace evidence. An invalid, abstaining or unsupported proposal retains the original prediction. The primary AgentRCA policy does not depend on the LLM.

Results and retrieval audits are written to `results/llm_retrieval/`. The manifest protects against reusing results from a different model digest, prompt, candidate set or incident order. To repeat the measured LLM experiment, archive the existing `llm_verification_results.parquet` and `llm_verification_manifest.json` from that directory before rerunning notebook 05. A fresh model session is needed when measuring initial model-loading overhead.

## Reported results

These are the results reported in the accompanying paper, not hard-coded evaluation outputs.

| Method | Hit@1 (%) | Mean observation time (s) | Logical telemetry calls |
| --- | ---: | ---: | ---: |
| Fixed metrics (180 s) | 92.22 | 180.00 | 90 |
| Adaptive metrics-only | 88.89 | 102.67 | — |
| AgentRCA | 84.44 | 65.33 | 297 |
| AgentRCA + LLM | 86.67 | 65.33 | 329 |

AgentRCA's 297 calls are 72.50% fewer than continuous multimodal analysis (1,080 calls) and 38.89% fewer than multimodal acquisition at matched stopping points (486 calls). The optional verifier was used for 16 of 90 incidents. Deadline-case Hit@1 increased from 81.25% (13/16) to 93.75% (15/16), correcting two predictions without degrading any correct prediction. Historical retrieval alone and ungated LLM proposals (with fallback) each achieved 87.50% (14/16). Mean LLM inference latency per invocation was 123.70 s, yielding an amortised overhead of 21.99 s across all 90 incidents and a combined observation-plus-inference interval of 87.33 s. At matched stopping checkpoints, AgentRCA and statistical metrics produced the same top-1 predictions. The verifier was developed exploratorily on this benchmark; the observed improvement requires independent validation.

## Reproducibility

- All repetitions of a service–fault scenario remain in the same outer fold; seed 42 is used for the three stratified grouped folds. Fusion rankers and policy parameters are fitted on training data; inner grouped validation provides calibration rankings.
- The replay assumes known injection times. Tool-call counts are logical acquisition requests, not physical retrievals or measured end-to-end latency. Evidence is precomputed offline.
- `RCAEVAL_REVISION` defaults to `main`, as in the supplied experiments. To use an immutable benchmark revision, set it to a commit identifier before starting Jupyter and use a fresh data/cache directory. The exact original dataset revision and dependency lockfile were not recorded in the supplied notebooks.
- Notebook 03 defaults to the basic log normalisation corresponding to the earlier reported evidence summaries. The archived notebook also contains an identifier-masking refinement with different log JSD summaries; set `AGENTRCA_LOG_NORMALISATION=identifiers` before launching Jupyter to evaluate that alternative. It is not interchangeable with the default. Rerun notebooks 03–06 after changing the normalisation. The selected mode is recorded in `data/processed/log_normalisation.json`.
- Trace batch extraction excludes monitoring-related operations (telemetry exports and health checks); the sample inspection shows both unfiltered and filtered evidence.
- For a new experiment, use a clean working directory or archive generated tables first. Record the dataset revision, installed dependency versions, model digest and hardware. The original paper results are a reference for comparison; reruns may vary with dependency versions, dataset revisions and LLM inference.
- Basic smoke tests can be run with `python -m unittest discover -s tests -v`. They use synthetic inputs and do not download data or invoke Ollama.

## Licence

The source code is provided under the [MIT License](LICENSE). RCAEval and Ollama model weights are distributed separately under their respective upstream terms; refer to the linked projects.
