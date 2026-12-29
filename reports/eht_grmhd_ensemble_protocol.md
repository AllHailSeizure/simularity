# KHARMA v3 matched snapshot model-family experiment

The Illinois v3 GRMHD library is a separate model source, not the exact
Prather et al. 2023 SANE validation dump required by the earlier M8
benchmark. All twelve original 151,038,200-byte files were independently
downloaded, SHA-256 checked and decoded using the Simularity HDF5 reader.
Pinning the actual header spin matters: label +0.94 is 0.9375, while
+0.5 is exactly 0.5. The two MAD and two SANE families have matched spins
and 288×128×128 FMKS grids extending to 1000 M.

Use indices 05000, 05500 and 06000 (start/middle/end of the public
1001-file sequence) in each family. Header times are approximately
25000, 27500 and 30000 M. Selection preceded any rendering or fitting.
Do not attach a snapshot to a different spin or change its flow class.
Three widely spaced samples provide a finite model-variability control,
not a demonstrated sufficient sample of the turbulent distribution.

Native scalar thermal transfer uses the full compatible GRMHD flow,
fixed R_low=1 and sigma_cut=1 (high-magnetization funnel excluded under
this prescription), species gamma_p=5/3, gamma_e=4/3; the dump bulk EOS
is separate. Vary the mass unit (density and magnetic-field units
change together and absorption is recomputed) and R_high, with broad
declared mass, distance and inclination model constraints. No independently
normalized flux or separate analytic jet is added. Strict thermal
domain failures stay invalid; a candidate with an invalid snapshot
cannot silently drop it from the mixture.

Compare exactly the same frozen training rows as the analytic model.
For each candidate and session, compute the conditional amplitude and
closure objective for every snapshot. The finite equal-weight
predictive mixture is -log(mean(exp(-NLL))) rather than the minimum
score; explicit equal sampling weights are a model assumption. Default
separate session latent mixtures and shared-state mixtures are both
reported; the same station nuisance gains apply to all snapshots
within one session. Report conditional mixture weights, raw fluxes,
score matrix, source/engine identity and all failures. A model mixture
can be concentrated in one frame: this is a limitation, not proof
that the library reproduces the source. Independent session latent
states are an approximation, not measured temporal covariance.

Start with an explicit 64² grid, mass units 3e25, 1e26, 3e26 g, and
R_high=1,10,40 with predeclared PA grid. Broaden or adapt on training
only, compare at matched refined numerical settings and freeze the
family/parameter decisions before evaluating independent observations.

Files are expected under SNAPSHOT_DIR/<spin label>/<family>/<snapshot
filename>. Full byte/metadata hashes are pinned in the source catalog;
do not commit the raw HDF5s.

Source: https://thz.astro.illinois.edu/v3_grmhd.html (CC BY 4.0),
https://doi.org/10.3847/1538-4365/adaea6; EHT physical model comparison:
https://arxiv.org/abs/1906.11242.

Example training-only command:

    python scripts/fit_eht_grmhd.py --directory data/eht_m15 --snapshots data/ensemble --cache data/grmhd_cache --output data/mad094_coarse.json --model-revision FULL_COMMIT --family MAD --spin-label +0.94 --pole south --stage coarse --size 64 --fov-m 24 --rtol 1e-8 --atol 1e-10 --workers 4 --fractional-systematic .02 --log-gain-sigma .1 --seed 20261229
