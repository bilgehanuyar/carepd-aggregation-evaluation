# Figures and tables of the Physiological Measurement manuscript

These two scripts regenerate the figures and tables of the revised manuscript from the public aggregate results only.

```bash
python code/manuscript_pmea/make_figures.py results_aggregate out/figs
python code/manuscript_pmea/prep_tables.py . out/tables.json
```

- `make_figures.py` writes Figures 1–4 and S1–S2 (PNG and PDF).
- `prep_tables.py` writes the content of Tables 1–6 and S1–S7 as JSON.

Both scripts read `results_aggregate/` and `manuscript/tables/` and never need clinical data.
