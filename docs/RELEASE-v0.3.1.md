# ImageVault AI v0.3.1: classification and reliability

## Changes
- **Structured category rules (D-25).**
  - Rule types: required conditions (AND/OR), hard exclusions, preferred and avoided evidence, people min/max, required/excluded objects, folder/filename context, sensitivity, and a verification strategy.
  - Unknown detector results give "review", never a silent match.
  - Hard rules always win over boosts and learned examples.
- **Categories page.**
  - Counts per tier (strong, possible, review, conflicts, stale).
  - A rules editor with a preview (samples per tier, hard reasons, before/after counts).
  - Confirm or reject sample images.
  - Apply a single category from cached analysis.
- **AI actions.** Five clearly described operations, each showing whether it uses cached analysis and how many images it affects. Counts and galleries refresh when a job finishes.
- **Search.**
  - Strict, Balanced and Broad relevance with strong/possible/weak tiers.
  - Category include and exclude.
  - A people filter that treats "not yet checked" separately from zero people.
  - Stable pagination; stale responses never replace newer results.
- **Consolidation.**
  - Applies exactly the preview you approved, or refuses when the data changed.
  - Scopes: selected images, filtered results, categories, sources, or the whole library.
  - The chain stops at the first failure.
- **Stability.**
  - An unchanged rescan no longer re-runs duplicate analysis.
  - The review queue links to the exact items.
  - Bulk-review test corrected.
  - Version 0.3.1 everywhere.

## Results
- **Backend:** full suite, run once: **242 passed, 0 failed**. The v0.3.0 baseline was 191 passed, 2 skipped. 7 of the new tests cover the managed-archive move primitive added for v0.4.0.
- **Migration:** a copy of the production database upgraded from schema 3 to 4. Integrity ok, every row preserved, automatic `pre-migration-v3-*.db` backup.
- **Garment-only demo** on a copy of the production library, using cached analysis only:

| "Ice dyes (Diamond Dyes)" | Images assigned |
|---|---|
| v0.3.0 definition | 2,296 |
| Concrete garment rules | 1,980 |
| Garment rules plus `people.max = 0` and person exclusions | 1,915 |

  Images with garment score 1.00 and a detected person are rejected with the hard reason `people.max`.

## Upgrading your existing category
Remove "No people wearing a garment" from the prompts. SigLIP matches people for that prompt. Set *People in image: none* instead, and list concrete garment alternatives in "Must show".

## Known limitations
- The UI was verified by type-check, build and API smoke test only. It still needs a browser walkthrough.
- Thresholds use the new score scale. Check one category's preview before applying.
- Object rules for labels other than "person" give "review" until images are re-analyzed (`detector_version` 2).
