# ToxValDB Phenotype-to-Ontology Pipeline

This directory contains the end-to-end reference implementation of the **PhenoWalk** framework applied to the curation, standardization, and evaluation of toxicological effect descriptions in **ToxValDB**.

The pipeline is organized into five sequential stages (`00` to `04`), each designed to be modular and reproducible.

---

## Pipeline Architecture

### `00.data_preparation/`
Handles raw data acquisition, curation, guideline standardization, and the creation of biomedical ontology knowledge bases.
- **`00.download_toxvaldb`**: Automated retrieval and extraction of the raw ToxValDB database dumps.
- **`01.preprocess_toxvaldb`**: Cleans, parses, and extracts unique free-text toxicological effect phrases from study records.
- **`02.prepare_ontologies`**: Downloads target biomedical ontologies, formats them as OWL/TTL graphs, and builds dense vector embedding databases and definition lookup stores.
- **`03.prepare_guidelines`**: Curates and standardizes OECD test guidelines and study endpoints.

---

### `01.phenowalk/`
Production mapping pipeline matching toxicological effect descriptions to ontology terms via dense retrieval and LLM hierarchy-aware reranking.
- **`00.phenowalk_toxvaldb`**: Production-scale mapping of ToxValDB effect phrases against candidate ontologies using RAG and LLM validation.
- **`01.phenowalk_guidelines`**: Applies the mapping pipeline to OECD guideline terms and endpoints to support regulatory read-across.

---

### `02.expert_annotation/`
Curation of human expert benchmark datasets and interactive validation interfaces.
- **`00.create_test`**: Constructs stratified test sets and candidate term pools across target ontologies for domain expert evaluation.
- **`01.create_form`**: Generates standalone, interactive HTML annotation forms with bundled styling and typography for toxicologists and domain experts.

---

### `03.evaluation/`
Comprehensive computational benchmarking, agreement analysis, and downstream visualization.
- **`00.eval_rag`**: Systematic hyperparameter grid search (top-$k$, rerankers, embeddings, similarity thresholds) optimizing the retrieval component.
- **`01.eval_experts`**: Analyses human expert annotations, evaluates inter-annotator agreement metrics, and builds the consensus ground truth (`Expanded_average_human.csv`).
- **`02.eval_llms`**: Multi-model benchmarking across open-weights LLMs (Qwen, NVIDIA-Nemotron, gpt-oss, GLM) under various prompt formats, consensus runs, and quantization regimes.
- **`03.eval_results`**: Visualizes phenotypic landscapes, ontology tree depth distributions, coverage treemaps, and overall mapping success.

---

### `04.knockout_comparison/`
Biological validation of the MP mapping against mouse knockouts.
- **`00.knockout_comparison`**: Compares the MP phenotype profile of each chemical (rodent ToxValDB studies) with the profile of each mouse knockout gene (IMPC, and MGI's literature curation), and tests whether a drug resembles the knockout of its own target more than chance. Drug targets come from ChEMBL's manually curated mechanisms and from the mechanisms Open Targets infers electronically; results are reported with and without the electronic ones. `inputs/download_inputs.sh` fetches the external sources, pinned in `inputs/releases.sh`.

---

### `config/`
Central registry of the ontologies the pipeline can run on, with one accessor per language.
- **`ontologies.json`**: Per-ontology source (local snapshot or URL), rdflib format, root class, tree threshold and database location, plus the canonical order and the named groups that jobs select.
- **`ontologies.sh`**: Bash accessor for job scripts (`source "${TOXVALDB_ROOT}/config/ontologies.sh"`). Requires `jq`, which it loads from an environment module when the host does not ship it.
- **`ontology_config.py`**: Python accessor for scripts (`from toxvaldb.config.ontology_config import ontology_ids`), with the repository root on `PYTHONPATH` or `sys.path`, as for `PhenoWalk`.

---

## Environment Setup

Each of the five main stages maintains an independent, isolated Python environment managed by [uv](https://docs.astral.sh/uv/) to ensure reproducible dependencies and clean separation of concerns.

To set up and activate the virtual environment for any stage:

```bash
cd toxvaldb/<stage_folder>
chmod ugo+x install_env.sh
./install_env.sh
source env-<name>/bin/activate
```

### Module Environments Overview

| Stage Folder | Environment Script | Virtual Environment Name |
| :--- | :--- | :--- |
| `00.data_preparation/` | `install_env.sh` | `env-data-prep` |
| `01.phenowalk/` | `install_env.sh` | `env-text-to-onto` |
| `02.expert_annotation/` | `install_env.sh` | `env-expert-annot` |
| `03.evaluation/` | `install_env.sh` | `env-evaluation` |
| `04.knockout_comparison/` | `install_env.sh` | `env-knockout` |

All Slurm jobs in each module automatically activate their respective `env-<name>` environment upon execution.
