# Developer context

This directory is the durable decision guide for maintaining AMES. It records
the contracts and reasoning that are easy to lose between sessions but costly
to rediscover incorrectly.

## Refresh protocol

Read only what the task needs:

| Task | Read first |
|---|---|
| Data, SMARTS, masks, caching | [architecture.md](architecture.md), then [methodology.md](methodology.md) |
| Model, CAM, metrics | [architecture.md](architecture.md), then [methodology.md](methodology.md) |
| Training, evaluation, Hydra, outputs | [workflows.md](workflows.md) |
| Notebooks, dashboards, exports | [workflows.md](workflows.md), then [decisions.md](decisions.md) |
| Scientific interpretation or experiment design | [methodology.md](methodology.md), then [decisions.md](decisions.md) |
| Broad refactor | all four guides, plus root `AGENTS.md` |

The source and tests remain authoritative. If documentation disagrees with
tested behavior, verify the implementation, fix the discrepancy, and update the
guide in the same change.

## Documentation roles

- [architecture.md](architecture.md): stable data shapes, class ordering,
  model/CAM invariants, and ownership boundaries.
- [workflows.md](workflows.md): reliable commands, Hydra path semantics,
  artifacts, notebooks, and validation sequence.
- [methodology.md](methodology.md): what each metric establishes, known SMARTS
  limitations, and safe scientific claims.
- [decisions.md](decisions.md): deliberate choices, compatibility constraints,
  deferred work, and triggers for revisiting a decision.

Avoid turning these files into a chronological diary. Record the current rule,
why it exists, and what evidence would justify changing it.
