# HF Spaces Migration and Maintenance Guide Set

This folder contains a beginner-oriented, link-friendly guide set for moving a Hugging Face Space from ZeroGPU to paid GPU hardware and then maintaining it with a practical troubleshooting workflow.

All files are designed to work both as **standalone Markdown documents** and as a **same-folder relative-link set**.

## Start here

### If you are new to this topic
1. [Part 1: Moving a Hugging Face Space from ZeroGPU to Paid GPU](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md)
2. [Appendix: Common misconceptions](./appendix_common_misconceptions.md)
3. [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
4. [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md)
5. [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)

### If something is already broken
1. [Part 2: Fixing ZeroGPU → Paid GPU Space Migrations](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
2. [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
3. [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md)
4. [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
5. [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
6. [Appendix: Further reading](./appendix_further_reading.md)

### If you want to use AI as a maintenance helper
1. [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md)
2. [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
3. [Part 1: Moving a Hugging Face Space from ZeroGPU to Paid GPU](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md)
4. [Part 2: Fixing ZeroGPU → Paid GPU Space Migrations](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)
5. [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
6. [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
7. [Appendix: Further reading](./appendix_further_reading.md)

## First 15 minutes

If you only have a short window, do this:

1. Decide whether the problem is **build** or **runtime** using [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md).
2. Run the environment, hardware, and CUDA checks from [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md). If your symptom is already obvious, jump straight to the matching starter pack in that appendix.
3. Use [Appendix: Symptom to cause](./appendix_symptom_to_cause.md) to narrow the likely cause.
4. Read [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md) if the failure started after an upgrade, restart, or unexplained behavior shift.
5. Use [Appendix: Further reading](./appendix_further_reading.md) when you want the matching official doc and a few real-world cases for the exact symptom you see.
6. If the source Space is public and you want AI help, package the evidence using [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md).
7. If storage, large assets, or repeated downloads are involved, read [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md) before moving files around.

## First 30 minutes for a duplicate that fails immediately

Use this flow when a duplicated Space builds or boots differently from the source:

1. Confirm the duplicate is on the intended hardware, not free CPU.
2. Re-check Secrets and any required Variables.
3. Confirm whether the problem is in **build logs** or **run logs**.
4. Capture `ACCELERATOR`, `MEMORY`, `SPACE_ID`, and `torch.cuda.is_available()`.
5. Check whether `README.md` YAML still matches the app and whether current hardware matches requested hardware.
6. If the behavior still feels random, try a **small control test** or a **Factory Reboot** before rewriting application code.

## When to suspect a platform-side issue

Suspect a platform or infra issue sooner when one or more of these are true:

- multiple unrelated Spaces fail in the same way
- logs are empty or stop progressing
- restart, duplicate, or Factory Reboot changes behavior without a code change
- a tiny control Space behaves differently from your main Space for no clear reason
- community reports show the same symptom in the same time window

When that happens, capture evidence first. Then use [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md), [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md), and [Appendix: Further reading](./appendix_further_reading.md).

## Which appendix should I open?

- Open [Appendix: Symptom to cause](./appendix_symptom_to_cause.md) when you need to classify a failure quickly. It now includes real-world example links for many symptoms.
- Open [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md) when you need commands, tiny diagnostic code, drafting templates, or symptom-specific starter packs such as **Building stuck**, **No CUDA GPUs are available**, **repo limit**, or **private API mismatch**.
- Open [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md) when a previously working Space broke after an upgrade, restart, or environment shift.
- Open [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md) when the source Space still shows ZeroGPU-only behavior or the original app still carries ZeroGPU-era assumptions.
- Open [Appendix: Common misconceptions](./appendix_common_misconceptions.md) when something “should have worked” but did not.
- Open [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md) before changing where code, weights, caches, or outputs live.
- Open [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md) when you want to turn URLs, logs, code, and guide files into a strong AI prompt or choose the right evidence package for a specific failure class.
- Open [Appendix: Further reading](./appendix_further_reading.md) when you want a symptom-first index of official docs, migration guides, selected issue threads, and a small maintainer watchlist.

## Files in this folder

### Main guides
- [Part 1: Moving a Hugging Face Space from ZeroGPU to Paid GPU](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md)
- [Part 2: Fixing ZeroGPU → Paid GPU Space Migrations](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)

### Appendices
- [Appendix: Symptom to cause](./appendix_symptom_to_cause.md)
- [Appendix: Copy-paste snippets](./appendix_copy_paste_snippets.md)
- [Appendix: ZeroGPU-specific failures](./appendix_zerogpu_specific_failures.md)
- [Appendix: Common misconceptions](./appendix_common_misconceptions.md)
- [Appendix: Maintenance basics and handling change](./appendix_maintenance_basics_and_handling_change.md)
- [Appendix: Storage and repo layout patterns](./appendix_storage_and_repo_layout_patterns.md)
- [Appendix: Using AI to help maintain HF Spaces](./appendix_using_ai_to_help_maintain_hf_spaces.md)
- [Appendix: Further reading](./appendix_further_reading.md)
