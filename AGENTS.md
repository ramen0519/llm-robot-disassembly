# Disassembly research workspace

Read README.md, IMPLEMENTATION_STATUS.md, and PUBLICATION_CHECKS.md first. Documents may describe earlier development stages; do not treat a plan as an implementation or a historical result as a new run.

Use upstream ASAP gravity for new Astra and GNN comparisons. With cm-g geometry, a loaded residual-stability scene must report (0, 0, -9.8) cm/s^2. Check gravity_preflight.json and the runtime stability records. Use tools/run_disassembly.py or tools/run_asap_gnn.py. Reproduce historical Earth runs only with --stability-gravity earth (-980.665 cm/s^2). Keep the case domains separate.

Preserve official ASAP and previous results. Use a new run directory for any experiment. Do not publish credentials, raw API logs, CAD assets or private experience libraries. E drive must never be accessed or enumerated. Do not follow symlinks/junctions into forbidden paths.

Paid API requests and long physics experiments require explicit scope, model, call/cost/time caps and user authorization. Existing historical budgets do not authorize new runs. Offline tests must not silently call a provider or load stored keys.

Use the current --run CLI and caseplanner package. Astra ranks valid parts; native ASAP owns DFS, pose, direction, supports and the final pair. The active case library is .cases/astra_20261122_clean/asap_gravity/. A verified recovery and its grounded guideline may become available to the next run. Offline test records have a separate domain. Keep past run reports as evidence. See docs/ASTRA_CASES_V1.md.

The current planner exports the verified part-level chain and a reversed assembly candidate in export_v1.json. Robot grasp, motion, and physical execution remain later work.

This public snapshot excludes most local run data. Report missing data and portability limits instead of silently substituting a mock or changing the original verifier. Record actual changes and verification in IMPLEMENTATION_STATUS.md and CHANGELOG.md.
