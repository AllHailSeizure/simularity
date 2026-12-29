# Forward-model inference workflow

Simularity's inference utilities are independent of the ray-tracing engine
and the instrument. A caller defines named, bounded parameters in physical
units, chooses a linear or logarithmic coordinate transform, and declares
whether each parameter changes a physical render or only instrument-side
prediction. Uniform, log-uniform (density with respect to the physical
parameter), and normal priors contribute a separate negative-log-prior
term. Add any gain prior only once: for example, an EHT score adapter can
return amplitude plus conditional-closure negative log likelihood, with
gain priors handled by the parameter definitions.

## API

- Parameter, DatasetIdentity, ModelIdentity: explicit immutable contracts.
  Model revision and native engine revision must be full commit IDs (the
  engine revision may be 'none' for analytic models). Dataset files are
  SHA-256 identified; all members of FitProblem must be training data.
- RenderCache: local physical render cache. Provide the complete fixed
  numerical configuration (resolution, integrator tolerances, camera
  geometry, frequency, seed and snapshot identity where applicable).
  Observation-role nuisance changes reuse the same render only because
  the renderer receives render-role parameters, not nuisance parameters.
  Render arrays and embedded key/metadata are verified on cache read;
  never reuse a mismatched or corrupt cache. No pickle. Separate caches
  may be used at distinct frequencies or for different numerical grids.
- InstrumentAdapter and ForwardObjective: an instrument supplies a
  data-only DataScore computed from the physical arrays and declared
  parameters. Multiple observations share an identical cached render;
  dataset-specific instrument scores and cache identities are recorded.
  ForwardObjective.training_problem constructs a training-only FitProblem.
- FitProblem, evaluate_grid, fit_multistart: physical grid exploration
  and bounded normalized-coordinate optimization, no hidden widening of
  bounds. Explicit known invalid domains raise InvalidModelError and
  retain a reason in the trial log. Unexpected software exceptions
  propagate rather than being treated as low-scoring physical models.
  Set the evaluation budget per start and seed; results record all
  starts and unique evaluated points, including nonconvergence.
- profile_objective: fix a declared physical parameter at a grid value
  and reoptimize all remaining parameters. Report data and prior terms
  and delta objective relative to the nominal best, including negative
  deltas (a better alternative) or invalid points. A prior-penalized
  profile is not automatically a likelihood-ratio confidence interval.
- refinement_check: score identical candidate parameters on different
  frozen numerical configurations with unchanged model/data identity
  and a predeclared tolerance appropriate to the intended physical
  discrimination scale. Report both numerical scores and rank order;
  do not silently change tolerances or drop inconvenient candidates.
- write_report: write finite JSON to a new file; do not overwrite an
  existing result. Evaluate validation/external data separately after
  fitting choices are frozen.

### Example

    from simularity.inference import (
        Parameter, ModelIdentity, DatasetIdentity, DataScore, fit_multistart,
        profile_objective, write_report,
    )
    from simularity.render_cache import RenderCache
    from simularity.forward_model import InstrumentAdapter, ForwardObjective

    # Replace these illustrative IDs with verified actual commit/file IDs.
    model = ModelIdentity("toy", "a"*40, "none")
    train = DatasetIdentity("toy observations", "b"*64, "train", "toy")
    params = (Parameter("temperature", "K", 1., 3.),
              Parameter("gain", "1", .8, 1.2, role="observation",
                        prior="normal", mean=1., sigma=.1))

    def render(physical, config):
        return {"field": [physical["temperature"]]}

    def score(fields, values):
        residual = (fields["field"][0] * values["gain"] - 2.) / .1
        return DataScore(.5 * residual**2)

    cache = RenderCache("data/toy_render_cache", model, params,
                        {"frequency_hz": 1e9, "resolution": 1}, render)
    forward = ForwardObjective([InstrumentAdapter(train, cache, score)])
    problem = forward.training_problem({"noise": .1})
    fit = fit_multistart(problem, [{"temperature": 1.5, "gain": 1.}],
                         seed=42, random_starts=2, max_evaluations=150)
    best = fit["attempts"][fit["best_index"]]["trial"]["parameters"]
    profile = profile_objective(problem, name="temperature",
                               grid=[1.7, 2., 2.3], best_parameters=best)
    write_report("data/toy_fit.json", {"fit": fit, "profile": profile})

Independent offline tests check known least-squares/profile curvature,
repeat Gaussian noise trials against analytic profile coverage, an
unidentifiable combination, intentional model misspecification,
numerical refinement rejection, strict budget/role boundaries, and
physical cache invalidation/corruption. These do not establish coverage
for correlated, model-dependent real EHT data. The following physical
case must do its own convergence and predictive validation.
