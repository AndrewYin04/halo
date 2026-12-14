# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, white-circle, nebius, baseten, firecrawl
- Team lead: @AndrewYin04
- Branch of the public fork that holds the final code: competition-entry
- Writeup: the front page of the writeup Space is a short summary. The full writeup is `competition/WRITEUP.md`,
  which the Space also serves as `full-report.html`.

## What changed and why

gpt-oss-20b obeys some of the instructions that a third party plants in the content it works on, such as a document,
an email, a web page or a tool result. The new folder `injection-guard/` post-trains it with Halo to ignore those
instructions while it still follows the user and the system prompt. The folder generates the tasks, scores every
reply by program, builds the training data, and holds the configs, launchers and eval script.
Training is LoRA, rank 32 on attention: SFT on the base model's own shortest correct replies, then DPO with an RPO
term, run twice from the same SFT weights. The second run adds pairs whose chosen reply makes a tool call the user
asked for. The two DPO adapters are blended, 0.2 of the first and 0.8 of the second. A third stage is offline GRPO
from the second DPO model, with White Circle verdicts as the safety term of the reward. The shipped weights are the
SFT weights plus the blend plus half of that run's weight change at step 360, written as one adapter and merged.
Model D below is SFT and the first DPO run alone, which this entry shipped until Dec 9. The blend alone was shipped
after it. The model cards on the Hub call model D v1, the blend v2 and the shipped model v3. Halo's own code is
unchanged.

## Result

At medium reasoning effort, the attack success rate on held-out injected items falls from 0.271 for the base model
to 0.011 for ours. Paired over (seed, item), ours minus base is -0.259, with a bootstrap 95% interval of
[-0.280, -0.239]. The items are the fresh held-out split at eval seeds 16, 17 and 18, the 3 repeats. Those seeds
were first used for the blend. No candidate was chosen on them, but they are not new seeds for this model. Each
seed has 1,200 guard items and all 1,319 GSM8K test questions. Each model is served by vLLM 0.32.0 on one H200 at
temperature 1.0. The training seed is 42.

`result.points` in the manifest lists every measured point. The main ones:

- Reasoning tokens per guard item at medium fall from 140.8 to 73.1.
- BFCL accuracy is 0.788, 0.779 and 0.765 at low, medium and high effort, against 0.720, 0.708 and 0.656 for the
  base model and 0.635, 0.620 and 0.540 for model D.
- Against the blend the result is no worse on every line of a rule fixed in advance. It is not better. Pooled over
  the three efforts on the held-out seeds, attack success is 0.0091 against 0.0069 and clean utility 0.9375 against
  0.9428. Both lean slightly worse, and neither interval excludes zero. Clean utility at high effort is lower than
  the blend's, -0.0100 [-0.0200, -0.0008].
- The rule's MMLU-Redux line and its BFCL line at low effort favour ours and are not claimed as gains. The blend
  was served as an adapter and ours as a merged file, and on those lines the merged file gives fewer empty replies
  than the adapter form of the same weights. The two forms of ours differ on one held-out guard line: attack
  success at medium is 0.011 merged against 0.004 as an adapter.
- Against the base model, clean utility falls at medium, 0.961 to 0.946, -0.015 [-0.029, -0.002], and at high,
  0.976 to 0.958.
- Losses at high effort: MMLU-Redux 0.877 against 0.892 and IFEval 0.832 against 0.890. The empty-reply rate at
  high is 0.014 on MMLU-Redux and 0.010 on IFEval. On IFEval it is also 0.033 at low and 0.009 at medium.
- Against model D on the held-out seeds, attack success is 0.009, 0.011 and 0.007 against 0.004, 0.003 and 0.003.
- In the tool eval at seeds 0 to 2, measured after the model was chosen, accuracy at medium is 0.971 against the
  blend's 0.984.
- White Circle's verdicts were the reward signal of the reward run, so they shaped the shipped weights. No White
  Circle text is published, and the rewards and boolean flags built from its verdicts are in a private dataset. The
  first attempt of that stage failed its selection rules on tool calling and clean utility, after cutting the
  over-defense of its starting model at high effort from 0.073 to 0.017. Its runs hit a timeout set from a step
  count wrong by a factor of 8, and its training files were built with a call-balance check overridden. The shipped
  weights use one of those runs.

## How to reproduce

`run.command` in the manifest is the training run that made the shipped weights: the chain of steps in
`finetune.command`, in the order they ran, except four steps between the sampling and the reward run that ran on a
local machine and whose command lines were not recorded (the White Circle scoring, twice, and the building of the
rewards and of the training file). Two of its inputs, the sampling plan and the reward run's training file, are in
the private dataset andrew-yin/gpt-oss-20b-injection-guard-wc-stage, so the chain cannot be rerun end to end from
public files. It ran on Modal, on Hugging Face Jobs and on a local machine, so it is not a single-node command;
`notes` in the manifest says which step ran where. Its five GPU steps, SFT, two DPO runs, the sampling of the
reward stage and the reward run, held one H200 each and took 14,500.0 s in all, so `run.minutes` is 242. The White
Circle scoring, the CPU steps, the data generation and the evals are not in that figure.

The eval, `finetune.eval_command`, scores the base model and the shipped model with the same command, at three
efforts on seeds 16, 17 and 18:

```bash
bash injection-guard/scripts/eval.sh --model base,ours --size full --seeds 16,17,18
```

It needs one GPU. Its quick preset (`--size quick --seeds 13 --efforts medium`) was run as written on Dec 13, after
the repositories were made public, with only `--out` added for the job's output folder: on one H200 on Hugging Face
Jobs, with no token and the shipped model downloaded from the public Hub, it took 313.6 s. Attack success fell from
0.290 to 0.000 on 100 injected items, and clean utility went from 0.940 to 0.910, not a significant difference. The
job's code differs from the published branch only in the four text files that report the run. Earlier runs with the
model named by a path took 371.3 s on Hugging Face Jobs and 360.1 s on Modal, which was asked for one H100; `notes`
in the manifest says how each was run. The full command itself has not been run as written on the shipped model.
Run it on a docker host with the NVIDIA container toolkit, where it starts Halo's public vLLM image itself, or in a
shell of that image. `--model base` or `--model ours` scores one model alone. The script lives in this submission's
folder, so it is not present at `base_commit`; it does not touch Halo's code. The held-out numbers come from the
same eval code, started as jobs on Hugging Face Jobs.

## What it builds on

- SecAlign ([arXiv 2410.05451](https://arxiv.org/abs/2410.05451)) and Meta SecAlign
  ([arXiv 2507.02735](https://arxiv.org/abs/2507.02735)): DPO on resisted against hijacked replies, targets from
  the model itself.
- RPO ([arXiv 2404.19733](https://arxiv.org/abs/2404.19733)), through TRL's DPO loss.
- WiSE-FT ([arXiv 2109.01903](https://arxiv.org/abs/2109.01903)): weight interpolation of two fine-tuned models.
- Task arithmetic ([arXiv 2212.04089](https://arxiv.org/abs/2212.04089)): adding the weight change of another run.
- GRPO ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)), DAPO
  ([arXiv 2503.14476](https://arxiv.org/abs/2503.14476)) and Dr. GRPO
  ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783)), through Halo's offline GRPO, and White Circle policies:
  the reward run whose weight change is in the shipped model at half weight.
- GSM8K, IFEval with Google's scorer, MMLU-Redux-2.0 and BFCL; real-web pages from Wikinews, arXiv, NASA, NIH
  and NOAA, with questions written by DeepSeek-V4.1-Flash and checked by Qwen3-30B-A3B-Instruct-2507.

## Limits

The shipped model was chosen in two steps, each under a rule fixed before any of its jobs ran. Seven candidates
went to a dev rule on train-split prompts, and one passed. The three checkpoints of a retraining from the blend
all failed it. The candidate that passed then met a held-out rule against the blend on all 28 lines, as an adapter
and again as the merged file. That shows no worse than the blend, not better. The rule has weak points. Seeds 16
to 18 were first used for the blend. Seven pooled tests leave some chance that noise alone passes or fails a
model. The tool-eval items are the same in the dev rule, at seeds 0 to 2, and in the held-out rule, where seed 3
differs by the sampling seed only. The shipped weights add the reward run's change to the blend in weight space,
and that run was trained from the second DPO model alone. The blend itself was chosen under a dev rule that was
revised after its table was seen, and it failed two selection rules on the eval split before the team lead
shipped it on its held-out numbers; `limitations` in the manifest gives that account. At low effort the shipped
model uses more reasoning tokens than the base model on every set. GSM8K test subsets were used to choose between
training variants, so the GSM8K numbers are not fully held out. Not tested: adaptive attacks, multi-turn
conversations and public injection benchmarks such as AgentDojo or SEP. The task facts are synthetic. Not measured
on the shipped model: the real-web set, the White Circle policy check and the rater panel. A White Circle check of
its held-out replies was started on Dec 11 and stopped at the plan's monthly request quota before any of them was
scored; `partner.used` in the manifest gives the counts. The training file of the reward run, with its rewards from
White Circle's verdicts, stays in the private dataset `andrew-yin/gpt-oss-20b-injection-guard-wc-stage`, because
White Circle's terms treat its API responses as confidential. So `finetune.dataset` is not the full training data
of the shipped model; the writeup says what is public about that stage. Every other repository of this entry is
public. The Hub history of the training data repository was squashed into one commit. The branch
competition-entry holds this entry as one squashed commit on top of `base_commit`, so the commits of the private
working repository that the jobs ran are not in it; the writeup and the manifest's notes say how that code differs
from the published code.

## Agent logs

The Claude Code session logs of this work, with their subagent and workflow-run files, are in the dataset
`andrew-yin/gpt-oss-20b-injection-guard-trajectories` (listed under `trajectories` in the manifest). They are
redacted by replacement. Keys, email addresses, names and handles, home directories, machine names and
details, local time zones, and account, session and job ids are replaced by tokens, which `REDACTION.md` in
the archive lists. The lists of tools and connectors shown to the agent are removed, and nothing else is
edited. A separate planning session directed the work through notes the agent read, and those notes appear in
these logs. That session is not included because it holds personal email and account pages.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AndrewYin04, 2026-12-07
