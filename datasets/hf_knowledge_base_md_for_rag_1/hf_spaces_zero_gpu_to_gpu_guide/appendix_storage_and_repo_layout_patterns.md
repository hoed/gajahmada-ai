# Appendix: Storage and Repo Layout Patterns

[Roadmap](./00_roadmap.md) · [Part 1](./part1_moving_a_hugging_face_space_from_zerogpu_to_paid_gpu.md) · [Part 2](./part2_fixing_zerogpu_to_paid_gpu_space_migrations.md)

## What this appendix is for

This appendix explains how to think about storage and file placement when working with Hugging Face Spaces.

Many beginners mix up:

- the Space git repo
- the runtime disk inside the Space
- persistent storage mounted on `/data`
- model repos and dataset repos used as external storage

## Safe default model

Unless you know you need something more specific:

- keep the **Space repo** small
- keep large reusable weights in a **model repo**
- keep durable outputs or app data in a **dataset repo**
- treat runtime cache as disposable by default
- use persistent storage only when the app really benefits from it

## Ephemeral disk vs persistent storage

Every Space has some local disk space, but it is ephemeral by default.

That means:

- restarts can wipe it
- rebuilds do not guarantee old files remain
- cold-start downloads may happen again

When you deliberately enable persistent storage, the durable mount is `/data`.

## What belongs where

### Good candidates for the Space repo
- app code
- lightweight config files
- small startup assets
- README and guide files

### Better candidates for a model repo
- large model weights
- reusable adapters
- checkpoints

### Better candidates for a dataset repo
- generated outputs you want to keep
- app data that should outlive restarts
- evaluation artifacts
- user uploads that must survive beyond one runtime

### Better candidates for `/data`
- downloaded caches you want to reuse across restarts
- local indexes that are expensive to rebuild
- runtime state that belongs to one deployed Space instance

## Why not put everything in the Space repo

Large repos make cloning, duplicate builds, cold starts, and debugging harder.

If a migration is already unstable, a heavy Space repo makes it harder to isolate the real problem.

## A simple rule for beginners

Ask this before committing a file:

> Is this file really part of the app, or is it data that the app happens to need?

If it is data, it probably should not live in the Space repo by default.

## Useful cache pattern

If you enabled persistent storage, a common pattern is:

```bash
export HF_HOME=/data/.huggingface
```

This keeps Hugging Face library caches in a persistent location instead of re-downloading them after every restart.

## Docker-specific warning

If you are using a Docker Space, do not assume `/data` is available during the Docker build step.

Treat `/data` as a runtime storage concept unless you have verified otherwise in your exact setup.

Also keep these two rules separate:

- build-time Variables are passed as Docker `ARG` values
- build-time Secrets use Docker secret mounts, not plain environment variables

## Storage strategy by situation

### Small demo or beginner migration
- keep the repo light
- avoid persistent storage unless repeated downloads are clearly painful
- prefer model and dataset repos for large durable assets

### App with expensive cold starts
- enable persistent storage if repeated downloads dominate startup time
- move `HF_HOME` to `/data/.huggingface`
- keep only true app code in the repo

### App with growing outputs
- write durable outputs to a dataset repo
- use `/data` only when the output is Space-local operational state

## Warning about deletion

Persistent storage is durable across restarts, but deleting that storage deletes the stored data. Treat deletion as destructive.

## Persistent storage tier warning

Persistent storage is not as flexible as ordinary temp disk.

A practical beginner rule:

- choose the smallest tier that clearly solves the problem
- do not “just try larger” unless you have evidence
- remember that lowering the tier later may require deleting the storage first

## Real-world examples

- [`/data` confusion in persistent storage](https://discuss.huggingface.co/t/accessing-data-folder-of-persistent-storage/46681)
- [Using persistent storage on Spaces](https://discuss.huggingface.co/t/using-persistent-storage-on-hf-spaces/114926)
- [Space repo hard limit: `Repository storage limit reached (Max: 1 GB)`](https://discuss.huggingface.co/t/error-repository-storage-limit-reached-max-1-gb/128910)
- [Another repo-limit thread from force-push maintenance work](https://discuss.huggingface.co/t/spaces-force-push-getting-repository-storage-limit-reached/130269)
