# Architecture — Applied Bayesian Analysis

## Design

Two independent case-study directories share a report layer. This separates final notebooks and R analyses from historical development scripts without changing the research code.

| Layer | Location | Responsibility |
| --- | --- | --- |
| Study 1 | `studies/housing/` | Housing analysis notebook and SIRUS R Markdown |
| Study 2 | `studies/student_dropout/` | Student dropout notebook and SIRUS R Markdown |
| Development | Each study's `development/` | Historical Python experiments |
| Input | Study `Data/` and housing `geographic/` | Optional, subject to confirmed rights |
| Outputs | `reports/` | Archived report and rendered analyses |
| Documentation | `docs/`, `README.md` | Architecture and limitations |
| Static inspection | `scripts/inspect_dependencies.py` | Imports and R package references only |

Intended workflow: approved source data -> notebook preprocessing/modelling -> separate R analyses where applicable -> diagnostic figures and report. This is a proposed interpretation of the archive layout, not a verified execution graph.

## Dependency and execution review

Run `python scripts/inspect_dependencies.py` from the root (Python 3, standard library only). Review Python import modules and R package names; module names are not always package distribution names. Some imports are conditional, local or optional. The scanner is not an environment lockfile. Use actual notebook metadata and a successful isolated rerun before pinning versions. Do not execute every historical script as a pipeline.

Check that the final notebooks refer to the correct datasets, relative paths and geospatial components. The publication structure uses shorter names and does not automatically rewrite historical code paths. Retain the original report/figures and work on separate copies. Review the report's LaTeX image references before compiling.

## Validation priorities

- Identify the actual statistical models and likelihoods, priors, training/test procedures and reported metrics from the final notebook and report.
- Inspect any Bayesian posterior diagnostics and predictive checks that apply to the actual model.
- Keep student-level records and outputs private unless redistribution and anonymization have been verified. Do not assume that pseudonyms alone establish anonymity.
- Document data versions and verified dependencies only after successful reproduction.

No existing coursework file is edited by the publication procedure. Duplicate copies and unrelated course material remain in the original local directory.
