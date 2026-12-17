.PHONY: pdf clean overleaf-zip

pdf:
	@if command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then \
		tectonic --keep-logs main.tex; \
	else \
		echo "Error: neither latexmk nor tectonic is installed." >&2; exit 1; \
	fi

clean:
	@if command -v latexmk >/dev/null 2>&1; then \
		latexmk -C; \
	fi
	rm -f main.aux main.log main.bbl main.blg main.out main.xdv main.pdf overleaf_bundle.zip

overleaf-zip:
	cd .. && zip -r manuscript/overleaf_bundle.zip \
		manuscript/main.tex \
		manuscript/references.bib \
		reports/step2_1/confusion_matrices.png \
		reports/step2_1/ibl_ccg_validation.png \
		reports/step2_1/laminar_profiles.png \
		reports/step2_2/confusion_matrices.png \
		reports/step2_2/ibl_ccg_validation.png \
		reports/step2_2/laminar_profiles.png \
		reports/step2_3/nemo_pretraining_curves.png \
		reports/step2_3/embedding_alignment.png \
		reports/step2_3/confusion_matrices.png \
		reports/step2_3/ibl_ccg_validation.png \
		reports/step2_3/laminar_profiles.png \
		reports/step2_4a/inlp_ablation.png \
		reports/step2_4a/frontal_wt_ccg_validation.png \
		reports/step2_4a/frontal_vs_visual_proportions.png \
		reports/step2_4b/integrity_audit.png \
		reports/step2_4b/test_a_firing_ei_balance.png \
		reports/step2_5/stage2_5_synaptic_efficacy_audit.png \
		reports/step2_5/stage2_5_unit_axis_and_firing_hardened.png \
		reports/step2_5/stage2_5_population_prior_decoding.png \
		reports/step2_6/stage2_6_behavior_subjective_prior.png \
		reports/step2_6/stage2_6_confirmatory_12_panel.png \
		reports/step2_6/stage2_6_controls_and_unit_axes.png
