# Plan: TabPFN-4 Thinking on the v1 protocol

User request (2026-12-09): run TabPFN v4 Thinking via the API and include it in the benchmark, same setup as TabPFN-3.5-Thinking.

1. New system `TABPFN-V4-THINKING` (effort `high`, like `TABPFN-V3.5-THINKING`): the Thinking system with `model_path="v4_default"`
   pinned, one thinking fit per outer fold, no bagging, paced to the account's thinking limit (125 s per fit).
   The timeout cap is read for the v4 thinking limits, not the server's default thinking model.
2. Tests against the fake client (init arguments, pacing, result dir). Metadata, scope list, CHANGELOG.
3. Smoke on one small task at effort `micro` on HTW (real API, key stays on the cluster), then the full 405 folds on HTW.
4. Results: copy to the PVC, aggregate, HF backup, Space refresh only with the user's go.
Open: effort `max` as a second arm (v3.5 had both); not run unless asked, it doubles the API token use.
