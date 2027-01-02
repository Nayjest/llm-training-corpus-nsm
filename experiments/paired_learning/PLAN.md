# E40–E45 · Paired learning pilot

Freeze before training. Compare changes to the answer loss and exposure
on the two real English object swap worlds in `nsm.branches`. This small
test concerns role binding. It makes no claim of transfer to books.

Generate both plots with fresh simulation salts. Check the original
English rendering, reject reserved records, use `nsm.branch_release.split`
on the unordered object pair, discard repeated setups. Use a fixed-width
event notation derived from the simulated scenes, with atomic object,
holder and relation-place names. The final two moves determine all four
answers. A prompt has 23 tokens, followed by a single indivisible answer
token (including punctuation). Train by causal next-token prediction
on that answer. Evaluate by argmax over the entire vocabulary.

Test 64 groups per plot per split, 512 prompts each for valid and probe.
Each group has two worlds times four questions, with opposite answers
for every question. The control swaps the order of the owner's initial
list, leaving both decisive moves and the question intact. It tests
invariance within this notation.

For each arm use three seeds 11, 29 and 47 for initialization and
permutation. Same generator stream across seeds. No repeated prompt
within a run. Use deterministic PyTorch, 3 layers, width 64, four heads,
AdamW 0.002, 1,024 steps of 64 rows. No restart, padding or extra
examples. Each run has 1,507,328 input positions and 65,536 answer
tokens. All arms compute the same forward and loss operations.

* E40 shuffles answer-LM examples. Half the prompts have their opposite
  counterpart elsewhere in the stream. The other half use one branch
  each of twice as many fresh setups.
* E41 raises twin exposure to all prompts at fixed cost. E40 and E41
  shuffle examples inside windows of 32 batches.
* E42 keeps both branches of a question in the same batch. The examples
  in every window match E41 exactly.
* E43 also gives weight 0.5 to softplus of the negative signed
  difference in Yes-minus-No logits between the two branches.
* E44 uses E41's ordering. For the first 256 steps, prompts ask which
  of the final moves mentions the item or the target, with First. or
  Second. answers. Later steps ask the independent final question.
  Intermediate answers are never provided at test time.
* E45 combines the role phase with the best paired schedule. Select
  once across seeds by the sum of correctly answered validation pairs
  at step 1,024. Choose full exposure if E41 ties or beats E40.
  Enable the margin if E43 beats E42. Mask the margin on standalone
  and intermediate prompts. Write the decision before scoring probe.

Record first sampled step to 90% validation exact, per-seed best and
final validation, final probe answer accuracy, both branches correct,
all eight correct and sensitivity to the irrelevant list order.
The test uses the same canonical templates as practice. The object-pair
split is narrow and prompts sharing a world or pair are dependent.
