# Full-text replication

Follow up the arm with most jointly correct validation pairs summed
over seeds at step 1,024. Use validation exact then the cheaper design
to break ties. E45 won outright (50 of 1,536). Compare with E40 on
the English branch records of datasets-v0.37.0. Freeze this plan and
the release data hashes before training. No changes to the main trainer.

Use the same small answer-LM architecture, optimizer, 1,024 steps,
64 examples per step and three seeds. Train on all 1,024 records of
the release in 64 passes. Shuffle all records in E40 and keep twins in
the same batch in E45. The fixed release pool means all twins occur
each epoch for both. In E45 the first 16 epochs replace final answer
supervision with a task marker asking which of actions 4 and 5 mentions
the item or the target. Alternate the tasks across epochs. Keep the
original question visible. Test both arms with the independent question.
Count canonical Yes./No. and intermediate First./Second. as one token
each. Keep line breaks, number labels, punctuation, case, and turn
boundaries. Check exact reconstruction. Add one task token to every
prompt. Right pad, read at the last non-pad token, never truncate.

Report training, the small published valid and probe sets separately,
and 1,024 questions in the full rendering of the earlier probe setups
for a larger check. Separate these re-renderings from published records.
Also record how well the role questions are learned at epoch 16.
Only the final step counts toward the release comparison. No changes
or selection based on release results.
