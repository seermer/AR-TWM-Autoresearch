# AutoResearcher: setup and run guide

Follow the steps in order, in one terminal, copying the commands as written.
Every step ends with a check; do not continue if it fails.

## 0. What you need

| | |
|---|---|
| OS | Linux x86_64 |
| GPUs | 4 NVIDIA cards of one model, at least 24 GB each: RTX 4090, A100 or H100 (tested: RTX 4090), all idle. A run takes the first `gpus.num_gpus` idle cards (`configs/kernel.yaml`: 4, a multiple of 4). Or 8 H100 80 GB cards with `configs/h100.yaml` (every step below names it where it applies) |
| Driver | `nvidia-smi` shows `CUDA Version: 13.0` or higher |
| RAM | 144 GB minimum, 256 GB recommended; 8 x H100: 768 GB, and 128 GB of `/dev/shm` |
| Disk | 950 GB free on one disk (downloads about 690 GB); 8 x H100: 1.3 TB (downloads about 690 GB) |
| Software | `conda` (Miniforge), `git`, unprivileged user namespaces allowed (agents run in bwrap sandboxes; `ffmpeg` and `bwrap` come with the envs), and `curl`, `wget`, `unzip`, `gcc` (the sandboxes use them from the host) |
| Accounts | GitHub (SSH key), Hugging Face, an LLM API key (see step 3) |

Check:

```bash
nvidia-smi
conda --version && git --version && which curl wget unzip gcc
unshare --user true && echo user namespaces ok
ulimit -Hu                     # processes+threads per user: thousands needed; `ar` raises its own limit to this
ssh -T git@github.com          # must say "Hi <your-user>!"
df -h .
```

## 1. Get the code

The three folders must sit side by side, with exactly these names.

```bash
mkdir WM-AutoResearch && cd WM-AutoResearch
git clone git@github.com:seermer/AR-TWM-Autoresearch.git AutoResearcher
git clone git@github.com:seermer/AlayaWorld-TWM-Autoresearch.git WorldModel
git clone --recurse-submodules git@github.com:seermer/WBench-TWM-Autoresearch.git WBench
git clone https://github.com/aigc3d/ViGeo WorldModel/third_party/ViGeo
git -C WorldModel/third_party/ViGeo checkout 87ee8fb
cd AutoResearcher
```

All later commands run in `WM-AutoResearch/AutoResearcher`.
Check: `ls ../WBench/third_party/mega-sam/base/setup.py` prints the path.

## 2. Create the environments

Eleven conda environments, all created inside `AutoResearcher/.envs/`. Takes 30 to 60 minutes and about 73 GB.

```bash
scripts/setup_envs.sh
```

Check: `ls .envs` lists `agent alayaworld autoresearcher bwrap gen-lightx2v gen-ltx25 gen-wan22 gen-zimage panel vllm wbench-main wbench-vp`.
If it stops on an error, fix the cause and run it again: environments that already exist are skipped.
To rebuild one, delete `.envs/<name>` and run `scripts/setup_envs.sh <name>`.
Last, it builds the run panel (step 8): Node in `.envs/panel` and the web app in `panel/web/dist`. If that fails, it prints a warning and carries on; runs do not need the panel. `scripts/setup_envs.sh panel` retries it.
The simple panel's env (step 8) is not built by default and needs neither the run panel nor Node: `scripts/setup_envs.sh simple-panel`.

From here on, every terminal starts with:

```bash
cd WM-AutoResearch/AutoResearcher
conda activate $PWD/.envs/autoresearcher
export HF_HOME=$PWD/.cache/huggingface
```

## 3. Keys and `.env`

| What | Where to get it | Used for |
|---|---|---|
| LLM API key | your provider (OpenAI, OpenRouter, DeepSeek, ...) | the agents that improve the model. Must speak the OpenAI Chat Completions API |
| Hugging Face token | https://huggingface.co/settings/tokens (type: Read) | downloading weights |
| GitHub repo for the run | create an empty private repo, e.g. `<you>/AR-run-1` | backup of every agent branch |

Accept the licences on these Hugging Face pages while logged in (gemma is approved manually and can take a while):
- https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized
- https://huggingface.co/Lightricks/LTX-2.5

Log in once:

```bash
hf auth login            # paste the Hugging Face token
```

Create `.env` (never commit it) and the two links the other repos need:

```bash
cat > .env <<'EOF'
# Agent LLM (required)
OPENAI_API_KEY=<your LLM API key>
OPENAI_BASE_URL=<provider base URL, e.g. https://api.openai.com/v1>
OPENAI_MODEL=<model name as the provider spells it>
OPENAI_EFFORT=<reasoning effort the provider accepts, e.g. high; empty = not set>
OPENAI_MAX_OUTPUT=<output token limit per reply, sent as max_tokens; empty = the provider's default>

# Optional. With a key, the six VLM metrics are answered by that API (VLM_API_URL, VLM_MODEL_NAME).
# Empty: a local server of the captioner's model answers them instead (step 4). Both work, but
# scores from the two judges are not comparable, and a run refuses to resume with the other one.
VLM_API_KEY=

# Optional. A Hugging Face token with write access: after every phase the run uploads what changed to a new private
# dataset repo <token's user>/<run id>-<00001, 00002, ...> (step 8), and agents use it for gated repos. Empty: no upload.
HFK=
EOF
chmod 600 .env
ln -s ../AutoResearcher/.env ../WorldModel/.env
ln -s ../AutoResearcher/.env ../WBench/.env
```

Check: `ls -l ../WorldModel/.env ../WBench/.env` both show `-> ../AutoResearcher/.env`.

Optional model context size: `agents.context_window_tokens` in `configs/kernel.yaml` is set to 1000000 tokens, and the agent compacts its conversation at `agents.compact_at` (0.6) of it. Lower it if your model's context window is smaller.

## 4. Download weights and data (about 690 GB)

The script downloads what the config needs: the AlayaWorld weights, WBench's data and metric weights,
the tools' models (generators switched off in the config are skipped) and the captioner's model
(Qwen4-35B-A3B in bf16, into `.cache/huggingface`).
It can be re-run: what it finished is skipped, and an interrupted download resumes.

```bash
python scripts/download_weights.py                              # 4 x 24 GB
python scripts/download_weights.py --config configs/h100.yaml   # 8 x H100
python scripts/download_weights.py --check [--config ...]       # lists anything missing
python scripts/download_weights.py --config configs/h100.yaml configs/rain_start.yaml   # also a skill benchmark's data
```

Then, once on one GPU, build rollout_h3's AdaLN cache (again after changing infer_steps in configs/h3_lightx2v.json):

```bash
CUDA_VISIBLE_DEVICES=0 DTYPE=BF16 conda run -p .envs/gen-lightx2v python \
  third_party/LightX2V/tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py --model_path weights/minimax-h3 \
  --config_json configs/h3_lightx2v.json --model-variant fl2av       # writes weights/minimax-h3-adaln
```

`401` or `403` errors mean the token is wrong or a licence in step 3 was not accepted.

## 5. Build the text cache (optional, about 4 minutes)

Every evaluation first encodes the prompts of its cases that are not in the cache yet, so this step only
saves the first evaluation that time.

```bash
cd ../WorldModel
CUDA_VISIBLE_DEVICES=0,1 ALAYA_GEMMA_MAX_MEMORY="0=13GiB,1=13GiB" \
  ../AutoResearcher/.envs/alayaworld/bin/python -m scripts.tools.precache_wbench_text_embeds \
  --config configs/wbench_full.yaml --device-map auto
cd ../AutoResearcher
```

Check: the last line says `[Precache] done`.

## 6. Pre-flight checks

```bash
ar doctor --gpu                 # must end with "0 failed"; on 8 x H100 add --config configs/h100.yaml
nvidia-smi --query-gpu=index,memory.used --format=csv     # every GPU near 0 MiB
pytest -n 16                    # optional: unit tests in 16 processes (pytest-xdist), no GPU needed, about 12 minutes
```

`ar doctor` names anything missing (weights, environments, broken links); `--gpu` also runs a small GPU op in every environment (cards, driver, compiled packages). Fix what it names and run it again.

On a machine the setup has not run on before (the first 8 x H100 run, say), also run the riskiest GPU paths
once before starting a real run: one captioner server answering caption, locate_events and judge requests, a
few training steps, the render of the longest proxy cases, and LTX-2.5 at its longest clip. It needs the three
repos committed; `--steps` also runs the other tools (images, annotate, alayaworld, h3).

```bash
python scripts/preflight.py --config configs/h100.yaml     # must end with "all 6 steps passed"
```

Each step prints its peak GPU memory per card and the job's host memory at its start and peak (`runs/preflight-<time>/preflight.json`).
Preflight records its work like a run: `ar trace --run-id preflight-<time> --check` must print `no findings`.

Host RAM and GPU counts are set in the config, never guessed at run time: each GPU tool's `workers`,
`captioner.tensor_parallel`, and `host.ram_gib` (at most the job's memory limit, e.g. Slurm `--mem`). `ar run`
and `ar doctor` refuse a config where one tool's `workers` x `peak_rss_gib` + `shared_gib` +
`host.kernel_reserve_gib` exceeds `host.ram_gib`. On a Slurm cluster, `sbatch scripts/sbatch_measure.sh` (from
AutoResearcher/) measures these values for `configs/h100.yaml` and checks that LTX-2.5 without CPU offload and
H3 with its DiT on the GPU render the same clips as with offload (`runs/measure-<job>/summary.json`).

## 7. Start the experiment

1. Choose a run name you have not used before (`ar` refuses to overwrite one), and the number of new nodes to try. Commit any changes in the three repos first: a new run refuses to start with uncommitted changes, so that its recorded commits fully name the code it ran.
2. Start it in the background, so it survives closing the terminal:

```bash
export RUN=exp1                                  # your run name
export REMOTE=git@github.com:<you>/AR-run-1.git  # the empty repo from step 3
nohup ar run --run-id $RUN --max-nodes 6 --git-remote $REMOTE \
  > runs/$RUN.console.log 2>&1 &
```

The run takes the first `gpus.num_gpus` cards (`configs/kernel.yaml`, 4) that have no memory in use, and refuses to start while `CUDA_VISIBLE_DEVICES` is set.
On 8 x H100 add `--config configs/h100.yaml` (eight cards, the captioner and local judge across all of them, the
80 GB training recipe `configs/base_recipe_h100.yaml` and render settings); a skill config goes after it,
e.g. `--config configs/h100.yaml configs/rain_start.yaml`. The files apply in that order.

The loop first measures the starting model (the "root", about 2 hours), then improves it node by node
(about 9-14 hours per node measured on 4 GPUs). The root is measured once: it is kept in `root_cache/`
and reused by every later run with the same cases, metrics, judge and WorldModel/WBench commits. A run
scores the first `eval.proxy_size` (50) cases of `configs/proxy_cases.txt`, and the score is a weighted
mean of the metrics those cases list, all 22 here (`eval.score_weights` in `configs/kernel.yaml`).

To score another benchmark, add `--config <file>` to `ar run`. The file holds only the `kernel.yaml`
keys that differ, and the run keeps it, so `--resume` takes no `--config`. Nine are provided, one per
skill benchmark (built by `../SkillWBench`, kept in `../WBench/data_<benchmark>`; `download_weights.py` with the
same `--config` fetches it from the HF dataset in `eval.data_repo`):

| Config | Scores | Cases | Skill metric |
|---|---|---|---|
| `configs/rain_start.yaml` | rain starts | 60 | `event_edit_adherence`, half the score |
| `configs/animal_appears.yaml` | a land animal appears | 60 | `event_edit_adherence`, half the score |
| `configs/style_change.yaml` | the scene turns into another art style | 60 | `event_edit_adherence`, half the score |
| `configs/pick_up.yaml` | the subject picks up an object | 60 | `subject_action_adherence`, half the score |
| `configs/rain_start-navskill.yaml` | rain starts, with navigation in the same turn | 60 | `event_edit_adherence`, half the score |
| `configs/animal_appears-navskill.yaml` | a land animal appears, with navigation in the same turn | 60 | `event_edit_adherence`, half the score |
| `configs/pick_up-navskill.yaml` | the subject picks up an object, with navigation in the same turn | 60 | `subject_action_adherence`, half the score |
| `configs/object_transform.yaml` | an object changes color or material, or becomes another object | 60 | `event_edit_adherence`, half the score |
| `configs/object_transform-navskill.yaml` | an object changes color or material, or becomes another object, with navigation in the same turn | 60 | `event_edit_adherence`, half the score |

Each sets the benchmark folder (`eval.data`), its case list (`eval.cases`, `eval.proxy_size`), the
skill's weight, and how the data roles are told the skill the run aims to improve (`eval.target_skill`). The
other 16 metrics these cases list share the other half; a listed metric missing from an eval fails it.

Run only one loop at a time on a machine.

## 8. Monitor

```bash
ar status --run-id $RUN                 # nodes, scores, spend, alerts, spans with no end
ar trace --run-id $RUN --node <id>      # what the kernel did for a node, as a tree (below)
tail -f runs/$RUN.console.log           # raw log
nvidia-smi                              # GPU use
```

Everything the kernel does is recorded under `runs/$RUN/telemetry/`. `records/` holds spans (an action from its start
to its end, nested), decisions (each choice with its inputs and reason), handled errors, output lines, alerts, and GPU
and host samples; `payloads/` holds their inputs and outputs by content; `files/` holds the bytes of each file a kernel
tool read from an agent or handed to one, except ingested clips (kept in the run's archive, `store/`) and Hugging Face
downloads (recorded by their hashes). A span with no end was still open when its process stopped; it is never
closed afterwards.

`ar trace --run-id $RUN` prints the records as trees of spans, in order. `--node N` narrows it to one node (with
`--attempt K`, to its phase attempts numbered K), `--from SEQ` starts at a record, `--depth D` limits the nesting, and
`--full` prints payloads whole. `ar trace --run-id $RUN --check` lists telemetry bugs instead (an end with neither
output nor error, a record without a parent, an unregistered name, a span ended twice, a torn line) and exits 1 if
there are any.

Web panel (every conversation, tool call, record, code edit, training curve, video and score), on a second terminal:

```bash
.envs/autoresearcher/bin/python -m panel --run-id $RUN --port 7860
```

Open http://<server>:7860 (the panel listens on every interface, without a login), or from another computer through
`ssh -L 7860:127.0.0.1:7860 <user>@<server>` at http://127.0.0.1:7860. It updates live while the run goes on.

Simple panel, to share a run: nodes, scores, alerts, up to 10 training clips and 10 eval renders per node, agent
conversations, their tokens (cached, uncached, output) per turn, conversation, node and run, and edit_self diffs, from a scrubbed snapshot (host paths, user and host names, keys and emails
replaced), on a public gradio share link behind a login. It needs its own env (`scripts/setup_envs.sh simple-panel`),
not the run panel's, and a login file:

```bash
printf 'user:password\n' > .simple_panel_auth && chmod 600 .simple_panel_auth
.envs/simple-panel/bin/python -m simple_panel --run-id $RUN   # prints the share link; --no-share: this network only
```

The snapshot is taken at start; Refresh takes a new one.

With `HFK` set, another machine with this setup (step 1, the `autoresearcher` and `panel` envs, and `.env`) can download the run
and open the panel on it (or the simple panel, with the `simple-panel` env and its login file); run it again to catch up with later phases:

```bash
ar fetch --run-id $RUN            # into runs/$RUN, from <HFK's user>/$RUN-00001, -00002, ... in order
ar fetch --run-id $RUN --delete   # the same, then deletes from Hugging Face every upload repo this copy holds
```

The fetched copy is for viewing and analysis (and its checkpoints), never for resuming. Fetch refuses to skip a
missing upload, so a new copy needs every upload from the first. An upload it already holds whose repo changed
since (the run retried it) is applied again. `--delete` first checks each repo against the
checksums of what this copy applied and deletes nothing if one differs. The run keeps uploading from where it was,
also after a resume: deleting its repos does not disturb it.

A run that stopped (or crashed) between uploads: `ar upload --run-id $RUN` on its machine sends what changed
since the last one (it refuses while the loop runs). `scripts/sbatch_run.sh` runs it when `ar run` ends.

## 9. Stop and resume

```bash
ar stop --run-id $RUN                   # stops after the current node finishes (can take hours)
ar stop --run-id $RUN --force           # stops now, waits until the loop has exited
ar doctor --gpu --run-id $RUN           # checks under the run's own config before a resume
nohup ar run --run-id $RUN --resume >> runs/$RUN.console.log 2>&1 &
```

Resume keeps every finished node; a node that was still in progress starts again at the phase it stopped in (that phase from scratch, with the same attempt number).
If WorldModel, WBench or AutoResearcher changed since the run started, resume prints a warning and records a `run.code_changed` alert: later nodes are then not built and scored like the earlier ones.
Do not delete files under `runs/$RUN` by hand.

## 10. Results

- `ar status --run-id $RUN`: every node with its score and the best one.
- `ar score-node --run-id $RUN --node <id>`: scores a node of the run again. It reads the run and writes only under `scores/`, and is refused while a loop is running (the loop holds the GPUs); besides `ar run`, `ar stop` and `ar upload` (its upload state), no command changes a run.
- Code of each node: the branches `$RUN/node/<id>` in the GitHub repo from `$REMOTE`.
- Everything else (logs, conversations, checkpoints, videos): `runs/$RUN/`. Keep this folder; it is the record of the experiment.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `OPENAI_API_KEY is empty` | Fill `.env` (step 3). Run `ar` from `AutoResearcher`. |
| `run ... exists; use --resume` | Use a new `--run-id`, or add `--resume` to continue it. |
| `Hugging Face already holds uploads of a run named ...` | Another run of that name uploaded there (`HFK` set): use a new `--run-id`. |
| `need 4 free GPUs` / GPU out of memory at start | Fewer idle cards than `gpus.num_gpus`. Check `nvidia-smi` for other processes. |
| `unset CUDA_VISIBLE_DEVICES` | The run picks its own cards: `unset CUDA_VISIBLE_DEVICES` in that shell. |
| `loop.phase_failed` alert in `ar status`, and the run stopped | A phase failed twice for a reason that is not the agents' (machine, kernel or LLM provider); the alert carries the error. Fix it, then `--resume`: the phase starts again. |
| `loop.node_faults` alert in `ar status`, and the run stopped | Two nodes in a row ended because their training or evaluation failed twice (`train_failed` / `eval_failed`); the alert carries the last error. Fix it, then `--resume`. |
| `loop.invalid_code` alert in `ar status`, and the run stopped | Under linear selection, two nodes in a row from the same parent failed to edit the agent's code; the alert names the parent and carries the last error. If the parent's own `edit_self` is broken, set `selection.method: tree` in `runs/$RUN/config/kernel.yaml` so another parent can be picked, then `--resume`. Otherwise just `--resume`. |
| `enabled tools do not fit this machine` | A tool needs more GPU memory than the run's cards have, in total (`min_total_gpu_gib` in `configs/kernel.yaml`) or on each card (`min_gpu_gib`). Give the run more or larger GPUs, or switch that generator off before starting a new run. |
| `permission denied (publickey)` for the git remote | `ssh-add` your key in the shell that runs `ar`; check with `ssh -T git@github.com`. It shows up as a `git.push_failed` warning in `ar status`. |
| `Resource temporarily unavailable` from ffmpeg/decord, `pthread_create failed` from OpenBLAS, or a `KeyboardInterrupt` nobody sent | The per-user process limit is too low. `ar` and `scripts/preflight.py` raise it to the hard limit (`ulimit -Hu`), so that one is too low, or the command was started without them: run `ulimit -u "$(ulimit -Hu)"` in that shell first. |
| `ar doctor` fails at `bwrap` | Run `scripts/setup_envs.sh bwrap`; if a sandbox does not start, an administrator must allow unprivileged user namespaces. |
| Hugging Face `401` / `403` | Re-run `hf auth login` and accept the licences in step 3. |
| `ar doctor` reports missing weights or a broken link | Re-run the download command for that folder (step 4). |
| Evaluation fails with a missing text embedding | Redo step 5. |
| Env build stops with `unsupported or mixed GPUs` | Only one kind of RTX 4090, A100 or H100 per machine is supported. |
| `ar doctor --gpu` says torch is built for a CUDA version newer than the driver supports | Update the NVIDIA driver (step 0). |
| `ar doctor --gpu` reports `no kernel image` for an env | It was built on another kind of card: delete `.envs/<name>` and run `scripts/setup_envs.sh <name>`. |
| `ar doctor --gpu --config configs/h100.yaml` fails `gpu.gen-lightx2v` with `'NoneType' object is not callable` | The env has no FlashAttention 3 (built before it was added): delete `.envs/gen-lightx2v` and run `scripts/setup_envs.sh gen-lightx2v`. |
| Disk fills up | Alerts start below 50 GB free. Free space, then `--resume`. |
