# ImageVault AI v0.4.0 development release

The release candidate is on the v0.4.0-dev branch. Production remains on its existing checkout and database. Promotion requires explicit approval.

## What changed

- v0.3.1 adds structured category requirements, semantic and person exclusions, preview and testing, cached evidence invalidation, search filters and relevance, and consolidation plans that preserve manual decisions.
- Managed archives can adopt verified exports without rewriting their files. Synchronization previews classify copies, moves, renames, replacements, quarantines, restores and conflicts. Apply executes the approved selection, and verification and History surface archive state and recovery.
- Organizational categories, subcategories, tags and mapping templates determine archive destinations. Set an individual managed-copy filename under Library image details, then approve its rename in the next archive preview. A project wizard persists parameters, jobs and progress through scan, review, organization, sync and verification.
- Workspace navigation and the unified Review center are wired to library- and project-scoped APIs. Project AI follow-up jobs are scoped to matching content. Duplicate grouping still compares across the active library to preserve cross-source groups and decisions. Project folder criteria become library-level scanner overrides as specified by the project contract.

## Managed archive safety

- Windows directory creation and staging file access use directory-relative opens against retained handles, refusing reparse traversal. Publication and managed moves use a parent handle plus one filename and fail on an existing destination. A synthetic junction-change test changes the destination immediately before the native rename and confirms that nothing arrives under the protected directory. [Windows directory-relative opens](https://learn.microsoft.com/en-us/windows/win32/api/winternl/nf-winternl-ntcreatefile) ? [Windows rename information](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ntifs/ns-ntifs-_file_rename_information)
- Active export and managed archive registration use directory identity as well as paths to check overlap in both directions. Managed archive mutation requires a local Windows NTFS volume. Managed SMB/NAS, ReFS and exFAT destinations are unavailable for mutation. Alias regression coverage uses directory identities, including simulated alternate share names, and the existing Windows short-path cases.
- Archive jobs share the same exclusion as unregister. Unregister reads recovery state and refuses unresolved journals. A data-directory lock prevents two v0.4.0 servers from operating on the same library registry.
- Cached captions, OCR text, filename inputs, primary-category precedence and other desired-state inputs participate in approvals. Replace and undo verify the involved file identities and hashes before deciding whether to commit, roll back or keep an intent unresolved.
- Stage publication and managed moves request a flush on the affected file handle. The archive journal and SQLite effects are flushed separately. Startup rechecks recently recorded archive entries and preserves quarantine ownership when files cannot be examined.

### Findings from the independent safety review

| Finding | Severity before the fix | Conditions and impact |
| --- | --- | --- |
| Destination junction and alias overlap | High | A local process with write access to a destination directory could change its reparse state during a write. A second route to the same directory could let an ordinary export overlap a managed archive. Retained directory handles and identity comparisons close the tested local NTFS paths. |
| Unregister competing with archive recovery | High | Concurrent requests could unregister after the recovery check while a restore, undo or sync was starting. Ownership rows could be lost while archive files changed. Unregister and archive mutation now use the same exclusion. |
| Replace, undo and retained stages | High | A failing post-change check could leave a copy at a different location while the journal was retired. Recovery verifies file locations before retirement and retains ambiguous intents. |
| Stale sync approval | High | A naming input, OCR caption, category score or decision could change after preview without changing the old digest. The plan now uses a consistent snapshot and checks the exact inputs again for approval and execution. |
| Adoption result directory creation | High | An existing junction under writable application data could redirect creation of result directories. Adoption uses guarded creation before opening its journal. |
| Persistence on separate drives | High | Power loss could preserve database or journal updates while losing the archive directory change. Startup rechecks recent ownership, including supported move and undo outcomes. Older or ambiguous outcomes can still need operator recovery. |

## Validation

| Check | Observed result |
| --- | --- |
| Full backend suite | 397 passed in 7m 20s. The Florence GPU test emitted two Windows model-cache symlink warnings. |
| M4 Playwright | 5 passed. Project state survived reload, review used project scope, dismiss/snooze was reversible, the archive was applied and verified, library switching isolated records. |
| Managed archive Playwright | 4 passed. Adoption retained the existing copies, a corrected category moved one copy, a saved filename renamed one copy, conflict files and stale approvals were blocked, and source hashes and timestamps matched. |
| Migration | Two schema-4 test libraries upgraded to schema 7. Both retained manual category and duplicate decisions. SQLite integrity checks passed on both upgraded databases and both pre-migration snapshots. |
| Independent review | The final recheck cleared the local NTFS containment and ownership issues identified in the takeover review. Its 25 focused recovery, snapshot and filename checks passed. |
| Frontend build | Passed. Vite reported a 692 kB main chunk. |

The release tests use temporary databases, synthetic source files and isolated archive destinations. To rerun the backend set, launch pytest from the worktree with `.venv\Scripts\python.exe -m pytest backend/tests -q --basetemp <new-temporary-path>`. The two Playwright scripts are under `frontend/e2e` and verify the test data directory before making changes.

## Limits and promotion decision

A hard power failure can persist a journal or SQLite update while losing a directory change on the separate archive drive. Startup checks the latest executed plan and later entry updates for departures from their recorded locations. If it can prove the file is intact at a previous recorded path by identity and full BLAKE3, it updates the ownership record and invalidates the affected plan. Some cases still require a person to identify a missing copy or an unresolved file before work can continue. Reconnect the drive and run **Verify** to retry recovery. A log of ambiguous operations is retained in the archive journal. Keep the archive registered while a journal is unresolved.

The junction tests exercise local NTFS and the normal Windows trust boundary. Administrator, kernel or storage-driver actions that can replace the app's trusted filesystem or database fall outside that boundary. Managed writes on filesystems without the tested containment guarantees are blocked. The tests simulate interrupted filesystem steps and durability failures through fault injection. Case-only filename changes are treated as unchanged on the case-insensitive archive paths.

## Migration and rollback

1. Stop the old application before a production migration. Back up the entire app data directory, including the library registry and all named libraries. Keep a separate snapshot of any existing export or managed archive you intend to adopt or change.
2. Start v0.4.0 with a copy of that data directory first. The application upgrades libraries to schema 7 as they are opened and keeps each existing database's pre-migration snapshot in that library's backups folder. Open each named library and check its sources, manual category assignments, duplicate decisions and archive status.
3. To roll back, stop v0.4.0 and restart the former application with the original data directory or its complete pre-upgrade snapshot. Preserve the v0.4.0 data separately for recovery. If a sync changed managed copies, reconcile or undo those operations in v0.4.0 before restoring the old database, or restore the matched archive snapshot with the data snapshot.

## Development preview

The local preview runs on http://127.0.0.1:8784 with its own data directory under the v0.4.0 worktree. The production application continues on port 8765.

For another isolated preview, use the existing environment and an unused port.

```powershell
$env:IMAGEVAULT_DATA_DIR = Join-Path (Get-Location) 'data-dev/release-preview'
$env:IMAGEVAULT_PORT = '8784'
npm --prefix frontend run build
.venv\Scripts\python.exe -m uvicorn imagevault.api.app:app --app-dir backend --host 127.0.0.1 --port 8784
```
