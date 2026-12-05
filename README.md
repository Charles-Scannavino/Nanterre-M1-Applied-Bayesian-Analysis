# Applied Bayesian Analysis

Academic portfolio project combining two applied statistical studies: California housing prices and student dropout. The archived work includes Jupyter notebooks, R Markdown analyses labelled SIRUS, Python development scripts, a combined report and geographic reference files.

## Academic context

| Item | Details |
| --- | --- |
| Author | Charles Scannavino |
| Institution | Université Paris Nanterre |
| Programme | Master 1 — CMI Data Science for Social Sciences (D3S) |
| Course | Analyse bayésienne (Bayesian Analysis) |
| Academic year | 2024–2025, semester 2 |
| Final submission | 7 April 2025 (local file timestamps) |

## Case studies

**California housing:** the archive contains a final housing notebook, a separate SIRUS R Markdown analysis and rendered reports. Housing data and administrative-boundary shapefile components are available in the original working directory. Geographic materials suggest a spatial component; the exact modelling choices must be verified in the notebook.

**Student dropout:** the final student notebook, R Markdown analysis labelled SIRUS and corresponding PDF are accompanied by six Python development scripts. The source inventory also contains a raw CSV and separate training and test files. The dataset provenance, target, splitting procedure and rights must be checked before use or distribution.

The course directory includes exercises on priors, Bayesian regression, mixtures, hierarchical models and model comparison. Those course materials are not part of this selected project archive; their presence does not establish that each technique was applied to the two final studies. SIRUS is an additional rule-based modelling approach, not itself proof of a Bayesian model.

## Repository structure

```text
README.md
docs/ARCHITECTURE.md
scripts/inspect_dependencies.py
studies/
  housing/
    housing.ipynb
    housing_sirus.Rmd
    development/
    Data/                 # optional approved housing CSV
    geographic/           # optional approved shapefile and metadata
  student_dropout/
    student_dropout.ipynb
    student_dropout_sirus.Rmd
    development/
    Data/                 # optional approved student CSVs
reports/
  report.pdf
  housing_sirus.pdf
  student_dropout_sirus.pdf
  housing_notebook.pdf
  student_dropout_notebook.pdf
  source/                 # LaTeX and original figures
```

The final notebook and R Markdown files come from `projet/Version_Finale`. The separate notebook PDF exports are archival outputs from the working directories and may predate the final notebook revisions. The submitted report is preferred for interpretation. Duplicate delivery folders, archives, course notebooks, templates and build artifacts are omitted. Filenames containing the student identifier are simplified in the publication copy; file contents remain unchanged.

## Reproduction

Start with `reports/report.pdf` and the two final notebooks. Use isolated Python/Jupyter and R environments. Run `python scripts/inspect_dependencies.py` for a static list of imports and R package references. It does not install dependencies or execute the analyses. Review data loading paths, model definitions, data licensing, notebook outputs and any environment-specific references before running the code. Install the packages actually needed for the chosen analysis; exact versions are not yet established. PDF rendering may additionally require Pandoc and LaTeX.

If a dataset has not been included, obtain the approved original version separately and place it in the appropriate study's `Data/` directory, adjusting the legacy paths in a working copy. Geographic files should be kept together with their metadata. Use a separate output directory and do not overwrite archived results.

## Results and limitations

This README is based on the directory inventory, not on a complete source-code or report review. No posterior distribution, sampling method, accuracy, calibration, coefficient, model ranking or numerical result is asserted without inspection. The analysis has not been rerun. Check train/test separation, preprocessing, uncertainty and model diagnostics before interpreting results. In particular, student-level data and notebook outputs require a privacy review; academic dropout analysis is not a production decision system.

## Attribution

Original 2025 academic work. Course materials, third-party data and geographic files retain their applicable rights. No blanket licence is asserted. Publish only files for which redistribution and privacy requirements have been verified.
