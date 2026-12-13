# SEA HMM experiments

## Environment

From the repository root, run `uv sync --locked --extra test` to create the local `.venv` with the Python version in `.python-version` and the dependencies in `uv.lock`. Use `uv run --locked --extra test pytest` to run the tests and `uv run --locked python` to try the examples.

Sampling and inference use CUDA when the installed PyTorch build and the host driver support it. Set `device="cpu"` to run on CPU.

## State-emitting HMMs

```python
from sea_hmm.config import load_hmm

model = load_hmm("cfg/process/mess3.yaml")
batch = model.sample([128, 64, 0])
filtered = model.filter(batch.observations, lengths=batch.lengths)
smoothed = model.smooth(batch.observations, lengths=batch.lengths)
log_likelihood = model.log_likelihood(batch.observations, lengths=batch.lengths)
```

Each trajectory has one sampled hidden state per observation. At position `i`, filtering conditions on observations through `i` and smoothing conditions on the entire valid sequence. Posteriors have shape `[batch, observation_width, num_states]`. Observations and posteriors use zero padding and hidden paths use `-1`. Empty sequences have log likelihood zero.

### Process YAML

```yaml
type: discrete
name: Two-state example
num_states: 2
transition_probs:
  - [0.9, 0.1]
  - [0.2, 0.8]
emissions:
  - [0.7, 0.3]
  - [0.1, 0.9]
```

The optional `name` is a display label available as `model.name`. The type and matrices define the process.

- `transition_probs[i][j]` is the probability of moving from state `i` to state `j`. The matrix must have `num_states` rows and columns, and each row must sum to one.
- For `type: discrete`, `emissions[i][a]` is the probability that state `i` emits symbol ID `a`. Use one row per state and one column per symbol, with each row summing to one.
- For `type: continuous`, use one `[mean, standard_deviation]` row per state for scalar observations. For vector observations, use an `emissions` mapping with `means` and `stds` matrices of shape `[state, feature]`. Vector Gaussians have diagonal covariance and positive standard deviations.
- Set `initial_probs` to choose the initial state distribution. If omitted, the model uses the unique stationary distribution.

The examples are [Mess3](cfg/process/mess3.yaml), [CpG Island Model](cfg/process/cpg_island.yaml), and [Gaussian Regime-Switching HMM](cfg/process/gaussian_regime_switching.yaml). Mess3 emits IDs `0–2`. CpG emits IDs `0–3` for `A, C, G, T`, with states `0–3` for background and `4–7` for island in the same base order.

## Latent intent and external targets

```python
from sea_hmm.config import load_experiment

anchored = load_experiment("cfg/anchored_mess3.yaml")
pair = anchored.sample([8, 12], k=4)
observations = pair.trajectory.observations
short = anchored.predict_target(observations, lengths=pair.prefix_lengths, anchors=pair.anchors)
long = anchored.predict_target(observations, lengths=pair.trajectory.lengths, anchors=pair.anchors)
targets = pair.targets

static = load_experiment("cfg/static_mess3.yaml")
pair = static.sample([8, 12], k=4)
observations = pair.trajectory.observations
regime_probs = static.intent_posterior(observations, lengths=pair.prefix_lengths)
suffixes = static.sample_continuations(observations, k=4, lengths=pair.prefix_lengths, num_samples=16)
```

In the [anchored example](cfg/anchored_mess3.yaml), the intent is the hidden state at the end of the short prefix. The stored zero-based anchor selects that same state for both views. The anchor can also be configured as a fixed integer. In the [static example](cfg/static_mess3.yaml), the intent is the HMM component chosen for the whole episode. Its hidden path IDs are local to that component. Both constructions sample one target per episode from the configured `target_probs` row for that intent.

Use `displacement` to set an anchor relative to the end of the prefix. A positive value moves the anchor earlier and a negative value moves it into the future. If the anchor is beyond the observed trajectory, the sampled target still uses its hidden state. The oracle propagates the last filtered state distribution to the anchor.

Experiment HMMs can be specified inline or loaded from a file relative to the experiment YAML. An anchored experiment needs one `target_probs` row per state. A static experiment needs one row per component, and all components must share the observation space. Loaders accept `device` and `dtype` arguments. To reproduce samples, pass a `torch.Generator(device=model.device).manual_seed(42)` to the sampling methods for that device.

Conditional sampling returns suffixes shaped `[batch, num_samples, k]`. For short categorical suffixes, compute exact conditional probabilities by subtracting the prefix log likelihood from the extended sequence log likelihood and exponentiating.

## Run a SEA experiment

```sh
uv run --locked python -m sea_hmm.experiments generate cfg/exp/mock/static_mess3_transformer.yaml
uv run --locked python -m sea_hmm.experiments run cfg/exp/mock/static_mess3_transformer.yaml
uv run --locked python -m sea_hmm.experiments run cfg/exp/mock/anchored_gaussian_lstm.yaml
```

The [static recipe](cfg/exp/mock/static_mess3_transformer.yaml) trains a four-layer, one-head Transformer on two Mess3 components with three target labels. The [anchored recipe](cfg/exp/mock/anchored_gaussian_lstm.yaml) trains an LSTM on scalar observations with a feature marking the anchor position. Both train on short and extended views of each episode with the same sampled target.

Set `data.mode` to `pre_generated` and run `generate` once to reuse a dataset. Set it to `online` for fresh training episodes each epoch and fixed validation and test splits. The YAML's `prefix_lengths` are sampled uniformly per episode and `lookahead` determines the additional length. Paths are relative to the YAML files that declare them. Set `device: cpu` for CPU execution, or leave `device: auto` to use CUDA when available.

`evaluation.modes` selects `oracle`, `ensemble`, or `single`. The oracle reports full specification uncertainty and exact classifier excess risk at the prefix. The ensemble and single-model estimators report a partial-clarification estimate and use HMM-conditional extensions. Ensemble epistemic disagreement is zero in single-model mode. The static recipe enumerates all 27 suffixes of length three. The Gaussian recipe draws 64 suffixes per prefix, so the oracle lookahead gain and gap carry Monte Carlo error. The estimated gain can exceed full specification uncertainty on individual prefixes with finite samples.

Each run writes `resolved.yaml`, `training_history.json`, `checkpoints/`, `metrics.json`, and `per_episode.csv` to `output_dir`. The metrics use natural logarithms and include short and full classifier accuracy and negative log likelihood, alongside the selected SEA estimators.

## TensorBoard

Both experiment recipes enable TensorBoard. Add this block to another recipe to enable it there.

```yaml
tensorboard:
  enabled: true
  log_every_n_steps: 10
```

Each invocation writes a new session under `output_dir/tensorboard/`, with a run for each ensemble member and a `summary` run. Member runs show prefix, full, and combined NLL and accuracy by epoch, plus training windows measured in optimizer steps. The final window of every epoch is logged, including when an epoch is shorter than the interval. Validation adds balanced accuracy, macro F1, and the change in accuracy and NLL after clarification. Member runs also show learning rate, timing, throughput, peak allocated CUDA memory when applicable, seed, and best checkpoint epoch.

The summary uses the best checkpoints' held-out predictions. It includes confusion matrices and 10-bin calibration tables in **Text**, one-vs-rest precision–recall curves for classes with positive and negative examples in **PR Curves**, and class metrics, Brier score, expected calibration error, and SEA metrics in **Scalars**. Balanced accuracy and macro F1 average over the classes represented in the split. The selected continuation method, suffix length, and continuation count are recorded with the summary.

Use these commands from the repository root to view the local event files.

```sh
uv sync --locked
uv run --locked tensorboard --logdir runs --host 127.0.0.1
```

For a SLURM run, download the job's `tensorboard/` directory from its artifact directory and point `--logdir` at the local copy. Open the loopback address printed by TensorBoard in your browser. Set `enabled: false` under `tensorboard` to disable tracking.

## Run the selection suite on Nils

[The selection catalog](cfg/selection.yaml) defines the production sweep and a small smoke profile. Production runs the oracle gates before creating any neural training tasks. A `stage1_failed` report lists the missing groups. A final `unresolved` report identifies unsupported operating points, split sizes, or model gates. The smoke profile uses small deterministic seeds and fallback selections to exercise every stage.

### Local smoke

```bash
suite=$(mktemp -d /tmp/sea-hmm-selection.XXXXXX)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked python -m sea_hmm.selection --root "$suite" prepare --profile smoke
for phase in oracle search repeat scale sizing refit benchmark test; do
    uv run --locked python -m sea_hmm.selection --root "$suite" work
    uv run --locked python -m sea_hmm.selection --root "$suite" collect
done
```

The final `report.json` links the decisions through the three stage manifests. `oracle.csv` and `scaling.csv` are the sources for the SVG plots. Each task directory contains its configuration, metrics, and validation or test episode scores where applicable.

### Slurm

The `sea_hmm` project in the `scripts-sea_hmm` worktree points at this checkout. Its Slurm scripts live under `projects/sea_hmm/scr/` and invoke the [experiment launcher](scr/selection.sh) from this checkout. Keep both repositories clean and synchronized with their Git upstreams before transferring.

```bash
scripts=/home/chernogor/workspace/local/scripts-sea_hmm
"$scripts/myhpc/cli.py" sync nils sea_hmm "$scripts/projects/sea_hmm/scr/selection-smoke.slurm"
"$scripts/myhpc/cli.py" start nils sea_hmm "$scripts/projects/sea_hmm/scr/selection-smoke.slurm"
```

After sync, record both Git revisions and the cluster paths in the smoke experiment's artifact `README.md` before submitting so the job can include them in suite provenance. Smoke output is under `agent/art/sea_hmm/sea-hmm-selection-smoke/suites/smoke-<job-id>`. Check for a complete report, three stage manifests, and CUDA benchmark results. Use the smoke timing and peak CUDA memory in the per-trial records to refine the production allocation.

For production, sync `selection-oracle.slurm` and `selection-gpu.slurm` to the same `sea-hmm-selection` artifact directory. Run the oracle script first and rerun it if the phase has outstanding oracle tasks. Once it publishes the search queue, run the GPU script with up to four workers, accounting for your other Nils jobs. After each GPU phase, run the oracle script to collect results and publish the next phase. The production suite defaults to `suites/production-v1`. Use a new suite ID in the wrappers when source or configuration changes. The worker uses filesystem claims and resumes unfinished training at the next epoch after its checkpoint. A new worker with an abandoned claim checks Slurm before resuming it.

### One-command predictor sweep

The Stage 2 sweep uses the five fixed candidates in `cfg/selection.yaml` and trains separate models at lookaheads 2, 4, 8, 16, and 32. Use a fresh suite ID for each submission. Both the experiment and scripts branches need to be clean and pushed before launch.

```bash
launcher=/home/chernogor/workspace/local/scripts-sea_hmm/projects/sea_hmm/scr/launch_predictor_sweep.py
python3 "$launcher" predictor-smoke-v1 --profile smoke
python3 "$launcher" predictor-sweep-v1
```

Inspect the smoke report before launching production. Smoke exercises a Slurm requeue and checks the longest input against the four-shard memory budget. The production command queues preparation, four search workers, promotion, four repeat workers, benchmarking, and reporting. After it prints the final report job ID, the chain continues on Nils. To finish a partially submitted chain, rerun the same invocation with its original suite ID. Pass `--force` when replacing differing remote files is intended.

Results appear under `agent/art/sea_hmm/sea-hmm-predictor-sweep/suites/<suite-id>/`. Start with `report.md` for the five lookahead comparisons and `report.json` for complete metrics, job IDs, and checkpoint locations. The suite records unfinished work if a job exhausts its retry budget.

## Run Experiment 2

List the 40 production cells or run the 20-cell CPU smoke matrix from this checkout.

```bash
uv run --locked python -m sea_hmm.experiments.exp2 list
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked python -m sea_hmm.experiments.exp2 \
    smoke --root "$(mktemp -d /tmp/sea-hmm-exp2.XXXXXX)" --attempt local --device cpu
```

Each production cell uses the configured base process and model. The training set is the first `N` episodes of a shared per-process cohort. Validation and test use independent streams, and evaluation uses a separate CPU stream for the 128 HMM continuations. Member 0 supplies both single-model estimates. The two endpoint sizes also report the three-member ensemble estimates. Scores are in nats.

### Experiment 2 on Nils

With both Git worktrees clean and matching upstream, sync the smoke script, record the Git revisions in the remote artifact README, and launch the smoke and timing pilots. Each pilot fits all three members for one epoch and evaluates the full test cohort on the longest process.

```bash
scripts=/home/chernogor/workspace/local/scripts-sea_hmm
hpc="$scripts/myhpc/cli.py"
jobs="$scripts/projects/sea_hmm/scr"
"$hpc" sync nils sea_hmm "$jobs/nils_exp2_smoke.slurm"
"$hpc" start nils sea_hmm "$jobs/nils_exp2_smoke.slurm"
"$hpc" start nils sea_hmm "$jobs/nils_exp2_smoke.slurm" --arg pilot --arg lstm
"$hpc" start nils sea_hmm "$jobs/nils_exp2_smoke.slurm" --arg pilot --arg transformer
```

Under the remote `agent/art/sea_hmm/sea-hmm-exp2` directory, the smoke results are in `validation/smoke/<job-id>` and the training time, evaluation time, and peak GPU memory are in `validation/pilot/cells`. The previous longest-process pilots used about 636 MiB of peak allocated CUDA memory for the LSTM and 576 MiB for the Transformer. The worker requests one shard for both workers and retains a 24-hour wall time.

Submit the production suite as one Slurm array with five process tasks and a four-task concurrency cap. Each process task runs one LSTM worker and one Transformer worker concurrently. Each worker handles all four training sizes in order and gets four CPU threads. The two workers share the task's GPU shard and the process's fixed cohort.

```bash
bash "$jobs/launch_exp2.sh" exp2-v2
```

The launcher syncs through `myhpc` and prints the array job ID. Use `--force` when replacing differing remote files is intended. Repeating the same command returns the original submission. To retry incomplete cells in the same suite, pass `--retry-after ARRAY_JOB_ID` with the most recent array ID. The retry waits for that array to finish, skips compatible cells with complete artifacts, and writes new attempts to separate Slurm job directories.

On a machine with access to the suite artifacts, run the following command to select the latest complete attempt per cell and write `summary.json`. Its exit status is 1 while any cell is missing.

```bash
uv run --locked python -m sea_hmm.experiments.exp2 summarize --root /path/to/suites/exp2-v2
```

## Run exp2b on Nils

Exp2b keeps the five Experiment 2 processes and base architectures at 100 and 100,000 episodes. Each process, architecture, and size trains three members. Each epoch draws one independent uniform lookahead per training episode from zero through the configured maximum. Validation uses a separate draw per episode and holds those lengths fixed across epochs. All views keep the original labels and anchors.

```bash
uv run --locked python -m sea_hmm.experiments.exp2b list
```

Production and pilots read the original Experiment 2 cohorts from suite `exp2-101446`. Production also matches the original test prefixes and rollout stream to compare with the saved Experiment 2 scores at lookaheads $0$ and $k$. Check both worktrees are clean and match their upstreams before launching.

```bash
scripts=/home/chernogor/workspace/local/scripts-sea_hmm
hpc="$scripts/myhpc/cli.py"
jobs="$scripts/projects/sea_hmm/scr"
"$hpc" sync nils sea_hmm "$jobs/nils_exp2b_smoke.slurm"
"$hpc" start nils sea_hmm "$jobs/nils_exp2b_smoke.slurm"
"$hpc" start nils sea_hmm "$jobs/nils_exp2b_smoke.slurm" --arg pilot --arg anchored_gaussian
"$hpc" start nils sea_hmm "$jobs/nils_exp2b_smoke.slurm" --arg pilot --arg anchored_mess3
```

Under `agent/art/sea_hmm/sea-hmm-exp2b`, review the smoke summary in `validation/smoke/<job-id>` and the pilot metrics in `validation/pilot/cells`. Each pilot trains both architectures for one epoch per member and evaluates all horizons on the full test set. Review training and evaluation times and peak GPU memory before production. The worker requests one shard, eight CPUs, and 32 GiB of host memory per process.

```bash
bash "$jobs/launch_exp2b.sh" exp2b-v1
```

The launcher submits five process tasks with a four-task concurrency cap. Each task runs both architectures concurrently and gives four CPU threads to each. Use `--retry-after ARRAY_JOB_ID` to queue a retry behind the previous array. Complete compatible exp2b cells are reused. Pass `--force` when you intend to overwrite differing files during synchronization.

On a machine with the suite artifacts, regenerate the suite summary and plots. Aggregation exits with status 1 while any cell lacks its checkpoints or its full set of per-prefix horizon scores.

```bash
uv run --locked python -m sea_hmm.experiments.exp2b summarize --root /path/to/exp2b-v1
```

Start with `horizons.csv` and the gain and prediction plots in `figures/`. Compare the learned gain against the finite-horizon HMM gain at the same horizon. The exact specification uncertainty provides a separate reference for the information that could be resolved in principle. `exp2_endpoint_comparison.csv` gives paired changes in prefix KL at zero lookahead and in gains at the maximum lookahead. To browse training curves, point TensorBoard's `--logdir` at the suite's `cells/` directory.

## Run Experiment 7

Experiment 7 checks independent uncertainty controls on Anchored Mess3 and mean-separated static Gaussian switching. Every production condition uses 20 members per LSTM or Transformer ensemble. The [experiment design](mds/exp/03batch/03batch_exp_09_12.md) gives the control grids.

Run the CPU smoke suite from the project root.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m sea_hmm.experiments.exp7 oracle --profile smoke --root runs/exp07-m20-staged-smoke
python -m sea_hmm.experiments.exp7 work --profile smoke --root runs/exp07-m20-staged-smoke
python -m sea_hmm.experiments.exp7 score --profile smoke --root runs/exp07-m20-staged-smoke
python -m sea_hmm.experiments.exp7 summarize --profile smoke --cached-only --root runs/exp07-m20-staged-smoke
```

For the full suite, use `--profile production` and a separate output root. Run `work --device cuda` for training and `score --device cuda` for inference. `summarize --cached-only` assembles the precomputed scores on CPU after `oracle`. The runner skips completed members and scored cells on restart. Use `work --limit N` to cap the number of new members trained in an invocation.

On Martin, run `bash projects/sea_hmm/scr/launch_exp7.sh exp7-m20-v1` from the cluster scripts checkout after both repositories are committed, pushed, and clean. The launcher uses myhpc to queue a training array, a scoring array, and a CPU report job. Results go under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp7/suites/exp7-m20-v1`. Use the same suite name with `--retry-after JOB_ID` to resume after a prior job has finished.

- `oracle_checks.csv`, `temperature.csv`, and `factorized_checks.csv` cover the exact controls and the coupled reference. The learned isolation matrix is in `sensitivity.csv` and `sensitivity.svg`.
- `metrics.csv` and `per_prefix.csv` contain the risk decomposition, continuation estimates, and finite-horizon references. The oracle gain based on exact prefix probabilities carries Monte Carlo standard errors. The matched gain applies the learned estimator's centering rule to the same draws with oracle probabilities.
- `priority.csv` compares the two first moves on test prefixes within each process and architecture. `priority_grid.csv` and `priority_paths.csv` give the intermediate conditions, both orders, and model costs. Intervals resample paired prefixes conditional on the fitted ensemble. Use the smoke reports to verify the pipeline.

## Run Experiment 8

Experiment 8 compares member 0, within-member, and ensemble-marginal clarification gains against the HMM on shared validation and test continuations. Static CpG uses catalog candidate `b2-cpg`. Anchored Mess3 uses the Experiment 7 cohort and compatible checkpoints from members 0–2. Production evaluates 48 weight settings across two splits and four horizons, giving 384 evaluations.

For an end-to-end smoke run from the project root, run:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m sea_hmm.experiments.exp8 smoke --root runs/exp08-smoke
```

Smoke creates a small Experiment 7 source ensemble inside its output directory. Pass `--exp7-root PATH` to use an existing compatible Experiment 7 smoke suite read-only.

On Martin, run `bash projects/sea_hmm/scr/launch_exp8.sh exp8-v1` from the cluster scripts checkout once both repositories are clean and synchronized with their upstream branches. The launcher queues CPU preparation, four GPU training workers, four GPU scoring workers, and CPU report assembly. Use the same suite with `--retry-after JOB_ID` to resume after the previous chain. Outputs are under `/shared/home/fedor.chernogorskii/agent/art/sea_hmm/sea-hmm-exp8/suites/exp8-v1`.

- `members.csv` records checkpoint provenance, member seeds, selected epochs, and optimizer steps. `per_prefix.csv` contains paired gains, oracle Monte Carlo errors, direct-prefix BALD, and both oracle KL risks.
- `oracle.csv` separates uncertainty due to continuation sampling from variation across prefixes. In `metrics.csv`, `mae` and `bias` use the sampled finite-horizon oracle. The `matched_` columns use the self-consistent oracle on identical draws.
- `thresholds.csv` reports validation-selected cutoffs and coverage on each split. Empty conditional metrics indicate zero coverage. `phase.csv` and `figures/` show the three estimators by validation BALD tercile.
- `order.csv` compares the first epoch meeting the full-validation violation target with earlier epochs. Changes are selected minus earlier. Steps sum optimizer updates across the three members. `correlations.csv` distinguishes within-setting prefix correlations from correlations across fixed-epoch means.
