# HL-Gauss runs with the PDF targets (superseded)

These 21 runs (`m1_hl`, `s_run`, `s_ath`, `s_castle`, `era_early`, `era_late`, `gen_hl`; 3 seeds each) used the
first HL-Gauss implementation, with sigma_ratio 1.5 (the CDF runs use 1.0). Its Gaussian target is the density evaluated at 51 bin centres spaced from -70 to
620, then normalised. The study now uses the paper-exact CDF version from branch `manar-exp-cdf` (`use_cdf: true`):
the probability mass the Gaussian puts inside each of the 51 bins, between bin edges. The two give practically the
same targets, except within about 25 of the range ends.

They are kept for reference and for the PDF vs CDF comparison (report section 4.6, RESULTS_MULTILEVEL.md):
the two versions perform about the same. The baseline runs did not change; they are in
`results_multilevel/`. To rebuild the earlier (PDF) tables:

    python ml_summarize.py results_multilevel_pdf results_multilevel results_multilevel_eval

The checkpoints (`*.pt`) are not in git.
