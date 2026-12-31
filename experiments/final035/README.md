# Decoder and chat tails on 0.35.0

This branch is the reproducibility archive. Use the regular trainer on main for new runs.
Commit c750e409 is the experiment as launched from 164ab57c. The harness is specific to
the six languages of the C-e10 S, M and L configs, seed 0. The archive has its own
input collection hook in training/train.py and a cloud packaging hook in training/cloud/ship.py.

## Outcome

Use mild + EMA (vg3). The main comparison gained 22, 7 and 37 correct replies
on S, M and L over vg2.1, a mean of 910 versus 888 out of 2,098.
[Summary](summary.json) contains the ten candidates, diagnostics and timing
breakdowns. Offline validation found one input group and 30 complete sets
of responses. Regrading the shared questions at 95c8ea44 produced the same
score for all 30 sets. The nine instance charges, including one host replaced
at boot, totaled about $2.23 after the last two invoices settled.

## Decision rule

Compare correct greedy answers on 2,098 bench 6.0.0 checks, weighting S, M and L
equally. Use one recipe across sizes. The full baseline is vg2.1 with the early learning
rate boost, constant 0.0001 chat learning rate, and the original eager chat pass.
The diagnostic questions, transfer test and step timings are reported separately.
One seed is a screen. Small differences in the means are not estimates of a reliable
gain on future runs. Comparisons among different machines describe observed training
times. Only chatbench measures alternative implementations on the same GPU.

## What changes

- base, wide, mild, relu2 each train all ten epochs. The width variants add one head
  and adjust depth and the FFNs within the original parameter budget. Mild keeps
  one more layer than wide. ReLU² replaces both the GELU and the multiplicative
  gate with one wider projection, then squares the positive part.
- At half the chat updates, copy the parameters. After each subsequent update move
  the copy 1% toward the current parameters. Grade this EMA separately for each model.
- On the control only, branch twice from the exact post-text parameters and AdamW state.
  One branch reduces the learning rate from 0.0001 to 0.00001 on a half cosine over
  chat. The other reuses the already compiled text decoder for full chat batches.
- The paired implementation check covers the decoder, deferring the device-to-host
  token count and their combination. The timed blocks use fresh optimizers and
  restored model weights. They are separate from the benchmark training branches.
  The timer for each regular chat run includes collecting the EMA when applicable.
- For each model also score 480 held prompts in six languages and the distinct
  rule/event transfer suite. The 480 prompts come from the access inventories.
  Their exact-match counts have separate denominators. They do not contribute to
  the main benchmark.

## Reproduce

Use the repository's normal environment, 0.35.0 datasets, the release-pinned access
inventories and the bpe8k-de-en-es-fr-pl-uk-d0.35.0-chat-digits tokenizer. For
access inventory generation see the [previous experiment](https://github.com/Nayjest/llm-training-corpus-nsm/blob/88f7e59d2f1320bc7fe1c82390237574341ceb4d/experiments/fused_steps/README.md#reproduction).
The same preparation on a local CPU and the GPU hosts produced the following
SHA-256 over contiguous int16 text ids and bool masks by epoch followed by int16
chat ids and targets.

`55c6096359d49efba5e55c1cef5f7876230e62cba2cd9d30207851a5fa9aa812`

```sh
python -m unittest discover -s experiments/final035 -p 'test_*.py'
python -m experiments.final035.prepare
# A fresh result directory, on a Linux GPU with BF16 and Inductor
python -m experiments.final035.run example s:base
```

Preparation executes the production data pipeline, skips the gradient updates
and saves packed tensors in training/checkpoints/_final035. Reuse those tensors
only with the same revision and recipes. The trainer replays each text and chat
batch with the original loss, optimizer, clipping and LR equations, skipping
validation, sampling and exports. Each result includes the per-epoch timers and
the input hash. The cloud manifest records the original job allocation.

## Review without training

```sh
python -m experiments.final035.analyze
# In a separate checkout at 95c8ea44, with the path to this archive
python /path/to/archive/experiments/final035/shared.py
```

The analysis verifies the input groups and regrades the compressed responses
against the original release. The second command matches every check by content,
including its answer keys, and scores only those same checks with the 7.0.0 grader.
The extra 720 checks in 7.0.0 were introduced after the launch. They have no answers
in this experiment.

