# COH Movie Recommender

A local movie recommendation system combining matrix factorization, genre representations,
hard content exclusions, and a bounded diversity controller. Built as a COMP495 project
at Athabasca University by Jonatas Soares.

## What it does

- Compares popularity, collaborative filtering, raw-genre content, and learned content.
- Blends normalized collaborative and content scores into a hybrid ranking.
- Excludes already-rated films, banned movies, and banned genres before candidate selection.
- Applies one greedy diversity pass when a configured trigger fires.
- Explains the original ranking, selected items, interventions, and unmet targets.
- Supports explicit genre discovery and per-profile simulated session events.

```mermaid
flowchart LR
    H[Earlier ratings and genres] --> M[Collaborative and content models]
    M --> I[Eligibility constraints]
    I --> R[Normalized hybrid ranking]
    R --> D[Bounded diversity controller]
    D --> U[Recommendations and decision trace]
```

## Quick start

Verified on **Windows x64 with Python 3.12.14**. Other platforms have not been verified.
No GPU, hosted account, or API key is needed. Install Python 3.12 and open a terminal in
the cloned repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-final.lock
.\.venv\Scripts\python.exe scripts\prepare_demo.py
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open **http://127.0.0.1:8501/**. The preparation command downloads the official MovieLens
100K archive, checks its SHA-256, prepares chronological partitions, and trains the two
selected demonstration models locally. It reuses matching existing data and checkpoints.
No trained weights, rating files, virtual environments, or private academic documents
are stored in this repository.

To reuse an official ZIP already downloaded:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_demo.py --archive 'D:\datasets\ml-100k.zip'
```

If downloading fails, obtain the ZIP from the [official source](https://files.grouplens.org/datasets/movielens/ml-100k.zip)
and use the archive option. HTTPS verification stays enabled. Dependencies are pinned by
version; installation-file hashes are not locked. The rebuild checks the trained checkpoint
hashes against the verified reference runtime.

## Use the demonstration

Choose a known profile and generate a Hybrid ranking. Compare the baseline and served
lists, then inspect **Why it changed**. Ban a visible movie or genre and generate again.
An unchanged ranking is correct when no diversity trigger fires.

Discovery intent is an explicit genre selection, not a psychological inference. Three
simulated abandonments request exploration on the next generated list. These events are
demonstration inputs, not measured watching behaviour. Editing controls or exporting a
result does not generate an additional list. Session state is temporary.

The command interface uses the same service:

```powershell
.\.venv\Scripts\python.exe -m coh_recommender demo-compare --user 1 --variant learned --ban-genre Thriller --output outputs/comparison.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Run preparation before the complete test suite: interface tests require the local demo
models, and the dataset integration test requires the official archive. The suite contains
84 tests, including synthetic numerical examples, constraints, persistence, interface state
and evaluation-gate checks.

## Evaluation summary

The archived final experiment used a chronological 60/20/20 split, validation-only parameter
selection, refitting on the earlier 79,999 ratings, and one final analytical evaluation.
Its main cohort contained 93 eligible users, with results averaged over three fixed seeds.

| Learned hybrid | Precision at 10 | Recall at 10 | Genre diversity |
| --- | ---: | ---: | ---: |
| Diversity controller off | 0.0792 | 0.0786 | 0.6040 |
| Diversity controller on | 0.0771 | 0.0686 | 0.7039 |

Mean diversity increased **16.54%**, with **97.29%** precision retention. These point
estimates met the chosen targets, but recall decreased and the precision-retention
interval crossed the 95% floor. Popularity had higher precision and within-list diversity
in this cohort, while the hybrid covered more of the catalogue. The results do not
establish general superiority or long-term satisfaction.

The quick-start models use the earlier demonstration history, not the final refit history.
Starting the app or running preparation does not repeat final evaluation. See
[evaluation details](docs/evaluation.md) and [aggregate results](docs/results.json).

## Project layout

| Location | Responsibility |
| --- | --- |
| `coh_recommender/` | Data preparation, models, constraints, hybrid, daemon, service and evaluation |
| `streamlit_app.py` | Local interface |
| `scripts/prepare_demo.py` | Download, prepare and rebuild selected demo checkpoints |
| `configs/` | Frozen grids and selected demonstration settings |
| `tests/` | Numerical, component, integration and interface tests |
| `docs/` | Architecture, evaluation and operation notes |
| `data/`, `artifacts/`, `outputs/` | Generated local files excluded from version control |

## Data and references

MovieLens data are obtained separately under the
[GroupLens conditions](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt).
Demographic fields are not used. The project uses the COH nine-element framework supplied
in its course research topic; the implementation is a domain-specific architectural
interpretation, not a demonstration of general intelligence.

- F. M. Harper and J. A. Konstan, “The MovieLens datasets: History and context,” ACM TiiS,
  2015. [DOI](https://doi.org/10.1145/2827872).
- Y. Koren, R. Bell and C. Volinsky, “Matrix factorization techniques for recommender
  systems,” Computer, 2009. [DOI](https://doi.org/10.1109/MC.2009.263).
- J. Carbonell and J. Goldstein, “The use of MMR, diversity-based reranking for reordering
  documents and producing summaries,” SIGIR, 1998. [DOI](https://doi.org/10.1145/290941.291025).
