# Blocksworld's actions, in PlanBench's words

PlanBench (Valmeekam et al., 2023) gives the Mystery Blocksworld domain to the model in
English sentences ("To perform Attack action, the following facts need to be true: ...").
For plain Blocksworld its prompts describe the actions in free prose instead, which the
templates do not read. `blocksworld_domain.txt` tells the same four actions (Pick-up,
Put-down, Stack, Unstack) in the Mystery form. It was written by hand from PlanBench's
PDDL domain file, so plain-Blocksworld results rest on this telling, not on PlanBench's
own prose.

    python ../../planbench.py <plan-bench> --domain blocksworld --limit 20
