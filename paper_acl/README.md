# CoMoR manuscript

Run `./rebuild.sh` from this directory on the original workspace. The wrapper uses the specified Python environment, limits numerical work to one thread, disables GPU access and uses the local Tectonic bundle through a symlink. It needs the system Ghostscript library for PDF text extraction and Droid Sans Fallback for Chinese glyphs. The build reads the experiment records without modifying them.

- `main.pdf` is the anonymous review PDF.
- `anonymous-source.zip` contains only the TeX sources, style, bibliography, generated tables and vector figures. Compile its root `main.tex` with XeTeX and BibTeX or Tectonic. The build scripts and experiment records stay outside this archive.
- `data_summary.json` stores run-level scores, inferred parameter counts, raw comparison entries, paired estimates, interval endpoints, case records and numeric substitutions. Keep this file internal. The scripts and JSON include implementation identifiers.
- `build_tables.py` verifies the checkpoint criterion against every epoch, recomputes scores and intervention differences from predictions, aggregates local references and bootstraps paired clip errors by source. `typeset.py` formats the results. `generate_figures.py` draws the two figures and a Chinese query fragment.
- `audit_paper.py` checks the compiled PDF and its inputs using `pdf_check.py`. The optional command `python pdf_check.py 90` renders page previews under `.cache/`. A warning about a Latin-1 character in a historical comment in the cached lineno package can appear during compilation. The audit checks the displayed text for replacement characters.

## Comparisons

The first four Table 1 rows use the MMSA result statistics, with the Chinese MISA scores from the SentiLLM comparison. ALMT through CACR follow the supplied comparison table. The additional MGSI and CICA records use the original papers. The English binary pair for CICA is the right-hand pair in Table 2. MGSI English binary cells are blank because the neutral-label convention could not be established. A dash denotes a missing or unverified entry. The local SentiLLM results use only the validation MAE selection object and its associated predictions. MSE-Adapter uses all five stored runs and the native validation selector. English binary scores use the explicit Non0 fields. Appendix F gives both conventions.

For the controls a negative difference favors the full model. For the interventions a positive difference favors the original prediction. The intervals condition on training seeds and donor assignments. The resampling families have 22 control contrasts, 24 overall interventions and 8 local SentiLLM comparisons. The descriptive two-way conflict split has a separate family of 12 comparisons in JSON. Intervals and effects in JSON are in native MAE units. The relevant LaTeX tables multiply them by 1,000.

The manuscript distinguishes preflight and run-level memory measurements. The MSE-Adapter count is checked from ZIP storage sizes without unpickling tensors. Avoid distributing the entire working directory, which contains the cache symlink and non-anonymous build files.
