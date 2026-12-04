# Reported experiment data

These tables are transcribed programmatically from the user-provided blog, not reconstructed from raw measurements. `reported_results.json` records the source URL, immutable source commit, blob SHA, source hash, row line numbers, stated experimental design, and missing metadata. The CSV files retain only reported numerical values and source line numbers. `source_excerpts.txt` contains the corresponding source passages.

Use the reported correlations descriptively: the blog does not identify how within-prompt statistics or p-values were aggregated. The FID reference comparison holds generated samples fixed within each setting, but changing to VIRTUAL does not isolate reference sample count. The real-real resampling standard deviations cannot be transferred to generator FID uncertainty. Do not add checkpoint, guidance, solver, preprocessing, or sample-count details that the source does not state.

No raw experiment scripts or data for these three analyses were linked in the article or found among relevant public-site repository paths. The website repository is an auditable source for the reported tables, not a reproducible experiment-code repository. The separately verified research-code repository is https://github.com/a-little-hoof/diffusion-pass-k; its available scope should be described accurately.
