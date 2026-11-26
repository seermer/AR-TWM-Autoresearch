---
name: node_files
description: Use when looking into what earlier nodes did: their transcripts, workspaces, training logs, and configs under /nodes.
---

# What earlier nodes left behind: /nodes

`/nodes/<node>/` holds, read-only, what each finished node of the run produced. The root node only has an evaluation, so its directory is empty.

- `recipe.yaml`: the tunable values the node trained with.
- `rationale.md`: the recipe rationale the improve_recipe phase returned with its snapshot.
- `summary.md`: the node's summary, as the improve_recipe phase returned it.
- `edit.json`: what the edit_self phase returned: `snapshot_id` (the commit of the edited code) and `summary`.
- `transcripts/<phase>-<attempt>/NN-<role>.jsonl`: every conversation of every role, in order, one message per line as JSON: `role`, `content`, `reasoning`, `tool_calls` (each with `function.name` and `function.arguments`), and, on a tool result, `tool_call_id`. A file is named by the role label the agent sent with its model calls, or `unlabeled`.
- `attempts/edit_self-<k>/agent/`: the agent code as that attempt left it.
- `attempts/<phase>-<k>/workspace/`: the files the agent wrote.
- Each improve_recipe attempt either trained, failed, or submitted its work for a later attempt; only the one that trained has `train/`, `train_config.yaml`, and `view/`. The attempt that trained may have built nothing: the snapshot it names can come from an earlier attempt, whose workspace holds that work.
- `attempts/improve_recipe-<k>/train/train.log`: the full training log. Each `[Train] step=` line is one optimizer step with the dataset `source`, `sigma`, `loss`, `grad`, and `lr`; its `time=` covers only the last micro-batch of the step. The loss depends mostly on `sigma`, so compare losses at similar sigma.
- `attempts/improve_recipe-<k>/train_config.yaml`: the full training config that ran.
- `attempts/improve_recipe-<k>/view/<dataset>/`: the data commit as the trainer saw it: `videos/`, `captions/`, and `poses/`, one file per clip, named by clip id.
- `attempts/<phase>-<k>/context/context.json`: the complete context that attempt received.
- `contract/attempt-<k>/`: the kernel's checks of the edited code.

Useful ways in:
- `ls /nodes`, then `ls -R /nodes/<parent> | head -200` for the shape; read the parent first.
- Count turns, calls, and errors from the transcripts with a short Python script (`json.loads` per line); `grep -c '"name": "<tool>"' /nodes/*/transcripts/*/*.jsonl` counts one tool's calls.
- To follow the loss, extract `sigma` and `loss` from train.log with a short Python script and group by sigma.
