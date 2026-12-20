# MedLog: A Universal Log for Medical AI

[![Website](https://img.shields.io/badge/Website-000000?style=for-the-badge)](https://medlogprotocol.ai)
[![Paper](https://img.shields.io/badge/Paper-C8102E?style=for-the-badge&logo=doi&logoColor=white)](https://www.nature.com/articles/s41586-026-11510-7)
[![Code](https://img.shields.io/badge/Code-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/mims-harvard/medlog)

Modern computer systems rely on syslog, a universal protocol that records critical events across heterogeneous infrastructure. Medicine's rapidly growing AI stack has no equivalent. As medicine deploys AI tools at scale, there is no standard way to record how, when, by whom, and for whom these models are used. Without such records, it is difficult to measure real-world performance and outcomes, detect adverse events, or identify bias and dataset drift. Here we introduce MedLog, a protocol for event-level logging of medical AI. Each time an AI model interacts with a human, another algorithm, or an automated workflow, MedLog creates a record. Each record contains nine core fields: header, model, user, target, inputs, artifacts, outputs, outcomes, and feedback.

![Overview of the MedLog protocol](docs/medlog-overview.webp)

We apply MedLog across four deployments in the US, Switzerland, and Vietnam: intensive care unit (ICU) deterioration prediction, tetanus progression monitoring from wearable signals, automated sepsis quality reporting, and patient attendance prediction. MedLog records capture model behavior, workflow interactions, and downstream outcomes, including AI performance degradation during severe weather events in patient attendance prediction and increased laboratory testing after ICU deterioration alerts. MedLog limits the data footprint through risk-based sampling and lifecycle-aware retention policies, and write-behind caching supports deployment in low-resource settings with intermittent network access. It also supports detailed traces for complex, agentic, or multi-stage workflows, creating a foundation for continuous monitoring, auditing, and improvement of medical AI.

This repository reproduces the figures and summary statistics for the four real-world deployments reported in the [MedLog paper](https://www.nature.com/articles/s41586-026-11510-7):

| Pilot | Location | Task | Paper |
| --- | --- | --- | --- |
| **BEACON** | Bern, Switzerland | ICU organ failure early warning | Figure 2, Extended Data Figure 1, Supplementary Figures 3-4 |
| **Vietnam** | Ho Chi Minh City, Vietnam | Tetanus progression from wearable PPG waveforms | Figure 3 |
| **UCSDH** | San Diego, California | LLM-based SEP-1 sepsis quality abstraction | Figure 4 |
| **MSSM** | New York, New York | Patient attendance prediction | Figure 5 |

Each figure is a CLI command: `uv run cli <figure>`.

## Specifications and reference implementation

The [MedLog specification](https://github.com/mims-harvard/MedLog-spec) contains the OpenTelemetry (OTEL)
semantic conventions and OpenAPI specification. The [MedLog system](https://github.com/mims-harvard/MedLog-system)
provides the reference implementation. Both are included as Git submodules in [`spec/`](spec/) and
[`system/`](system/), respectively, and are configured to track `main`.

From an existing checkout, initialize the submodules and then fetch the latest `main`:

```bash
git submodule update --init --recursive
git submodule update --remote --recursive
```

Alternatively, include the submodules when cloning:

```bash
git clone --recurse-submodules https://github.com/mims-harvard/medlog.git
```

Git records each submodule's checked-out commit in this repository. Initialization restores those recorded
commits; `--remote` updates to the latest `main`.

To begin working, enter `spec/` or `system/` and follow that submodule's README for setup and development
instructions. Before editing, check out a branch inside the relevant submodule (for example,
`git switch -c my-change`), since submodule updates normally leave a detached HEAD.

## Quick start

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [GNU Make](https://www.gnu.org/software/make/) (optional; for `make` targets)

### Install

```bash
make install      # or: uv sync
```

### Explore the CLI

```bash
uv run cli --help
uv run cli fig2 --help
```

## Input data

This repository contains code only. The pilot datasets are not included: they contain protected health
information (PHI) and/or are governed by data use agreements. Configuration for each pilot lives in
[`conf/default.config.yaml`](conf/default.config.yaml); by default the commands read inputs from
`data/<pilot>/`, write source data to `data/<pilot>/source/` and write figures to `data/<pilot>/figures/`.

| Pilot | Expected local input | Notes |
| --- | --- | --- |
| BEACON | `data/beacon/assembled.parquet` | One row per five-minute prediction: model scores, alarms, labs, demographics, failure labels. |
| Vietnam | `data/vietnam/` raw alert export, clinical notes and PPG waveforms | `vietnam prepare` writes the cleaned CSVs that Figure 3b-h reads. |
| UCSDH | `data/ucsdh/medlog_data.csv` | One row per LLM inference (`batch,run,csn,question,answer`). |
| MSSM | `data/mssm/cache/*.pkl` | Pre-aggregated statistics; the encounter table is PHI. |

## Figure generation

Each figure has one command. It draws every data panel of the figure from that panel's source data, the
CSV files in `data/<pilot>/source/`:

```bash
uv run cli fig2      # Figure 2: Bern, Switzerland
uv run cli fig3      # Figure 3: Ho Chi Minh City, Vietnam
uv run cli fig4      # Figure 4: San Diego, California
uv run cli fig5      # Figure 5: New York, New York
uv run cli edfig1    # Extended Data Figure 1: Bern, Switzerland
uv run cli sfig3     # Supplementary Figure 3: Bern, Switzerland
uv run cli sfig4     # Supplementary Figure 4: Bern, Switzerland
uv run cli all       # every figure (also: make figures)
```

The analysis behind a panel runs only when one of the panel's source data files is missing. When the
files exist, the command draws the panel from them alone.

- `--recompute` reruns the analysis and overwrites the source data.
- `--panels b,c` (or `-p b,c`) draws only some panels.

Each panel is written as `PDF`, `SVG`, and `PNG` to `data/<pilot>/figures/`.

### Figure 2: Bern, Switzerland

The BEACON figure code is adapted from the [ETH Zurich Ratschlab `ai4icu` project](https://github.com/ratschlab).
All analyses read `data/beacon/assembled.parquet`. Patients with a recorded age below 18 or above 110 years
are removed when the file is loaded. `fig2 --recompute` also writes Supplementary Table 3
(`stable3_recency_threshold_sensitivity.csv`).

### Figure 3: Ho Chi Minh City, Vietnam

```bash
uv run cli vietnam prepare          # clean raw alerts and notes -> data/vietnam/cleaned/*.csv + one MedLog JSON per alert
uv run cli fig3
```

Run `prepare` first: panels b-h read the cleaned CSVs it produces. Each run of `prepare` draws new random
MedLog event IDs. Panels a and i read the raw PPG files of a single representative subject
(`conf.vietnam.waveform_subject`); the baseline periods in `src/vietnam/waveforms.py` are defined
for this subject.

### Figure 4: San Diego, California

Panel c is drawn from `data/ucsdh/medlog_data.csv`. Panels a-b are schematics.

### Figure 5: New York, New York

The panels are drawn from pre-aggregated statistics in `data/mssm/cache/`.

## Summary statistics

```bash
uv run cli beacon stats             # Extended Data Table 1 (Bern row)
uv run cli vietnam stats            # Extended Data Table 1 (Vietnam row)
uv run cli ucsdh stats              # records per patient and pairwise agreement, overall and per SEP-1 question
uv run cli mssm stats               # AUROC, calibration gaps, evening appointments, severe weather events
```

The other numbers quoted in the paper are logged by the analysis of the corresponding panel
(`uv run cli <figure> --recompute`).

## Repository layout

```
conf/default.config.yaml     Per-pilot paths and settings
spec/                        MedLog specifications (Git submodule, tracks main)
system/                      Reference implementation (Git submodule, tracks main)
src/
  cli/                       Typer CLI (one command per figure, one sub-app per pilot)
  config/                    Pydantic settings loaded from conf/
  figures/                   Registry of panels and source data; Source Data workbooks
  beacon/                    Bern: Figure 2, Extended Data Figure 1, Supplementary Figures 3-4
  vietnam/                   Vietnam: Figure 3
  ucsdh/                     San Diego: Figure 4
  mssm/                      New York: Figure 5
  fairness/                  Fairness metrics for the Bern analyses (from the ai4icu project)
data/<pilot>/                Pilot inputs, source data and generated figures (git-ignored)
```

Each pilot package has a `manifest.py` that lists its panels with their source-data files, analysis
step, and plot function.

To run code quality tools:

```bash
make check                   # lockfile consistency + ruff lint/format
```

## Development team

MedLog is developed by a global team across 55 institutions and 11 countries. Learn more at **[medlogprotocol.ai](https://medlogprotocol.ai/)**. Authors who contributed to code in this repository include:

- [Ayush Noori](https://www.ayushnoori.com/) (lead author)
- Aaron E. Boussina
- Hai Ho Bich
- James Anibal
- Julia Maslinski
- Manuel Burger
- Martin Faltys
- [Isaac S. Kohane](https://zaklab.org/) (co-corresponding author)
- [Marinka Zitnik](https://zitniklab.hms.harvard.edu/bio) (co-corresponding author)

For the full team, please see [medlogprotocol.ai/team](https://medlogprotocol.ai/team).

## Get involved

Interested in sharing feedback about the MedLog protocol design, joining the MedLog team, or piloting MedLog to
monitor a deployed health AI model at your institution? Please visit
[medlogprotocol.ai/get-involved](https://medlogprotocol.ai/get-involved) or contact
[Ayush Noori](mailto:ayush.noori@sjc.ox.ac.uk), [Zak Kohane](mailto:isaac_kohane@hms.harvard.edu), and
[Marinka Zitnik](mailto:marinka@hms.harvard.edu).

## Citation

If you use MedLog, please cite:

> Noori, A. et al. A universal log for medical AI. *Nature* https://doi.org/10.1038/s41586-026-11510-7 (2026).

```bibtex
@article{noori_universal_2026,
  title   = {A universal log for medical {AI}},
  author  = {Noori, Ayush and
            Boussina, Aaron E. and
            Bich, Hai Ho and
            Anibal, James and
            Maslinski, Julia and
            Burger, Manuel and
            Faltys, Martin and
            Rodman, Adam and
            Karthikesalingam, Alan and
            Blasimme, Alessandro and
            Itwaru, Annelia and
            Kaplan, Ben and
            Mateen, Bilal A. and
            Longhurst, Christopher A. and
            Yang, Daniel and
            deBronkart, Dave and
            Vayena, Effy and
            Sergeev, Fedor and
            Galea, Gauden and
            Duong, Ha Thi Hai and
            Wolf, III, Harold F. and
            Waxman, Jacob and
            Schefold, Joerg C. and
            Mandel, Joshua C. and
            Rotich, Juliana and
            Mandl, Kenneth D. and
            Poursoltan, Lily and
            Mustafa, Maryam and
            Miles, Melissa and
            Shah, Nigam H. and
            Dagan, Noa and
            Bodanki, Pavan and
            Lee, Peter and
            Koralus, Philipp and
            Parchure, Prathamesh and
            Timsina, Prem and
            Balicer, Ran D. and
            Korom, Robert and
            Mahoney, Scott and
            Hain, Seth and
            Wong, Tien Yin and
            Mundel, Trevor and
            Natarajan, Vivek and
            Sakhuja, Ankit and
            Glicksberg, Benjamin S. and
            Thwaites, C. Louise and
            R{\"a}tsch, Gunnar and
            Singh, Karandeep and
            Clifton, David A. and
            Kohane, Isaac S. and
            Zitnik, Marinka},
  journal = {Nature},
  year    = {2026},
  doi     = {10.1038/s41586-026-11510-7},
  url     = {https://www.nature.com/articles/s41586-026-11510-7}
}
```

## License

This project is released under the [MIT License](LICENSE). The BEACON figure code is adapted from the
[ratschlab/ai4icu](https://github.com/ratschlab).
