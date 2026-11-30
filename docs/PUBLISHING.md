# Private upload and later public release

## First upload

The user-selected target is **private** `z1619450772-ship-it/sum-ovr-mineral-ood`. The local folder and its checksum manifest do not mean the remote exists. No visibility change or public release is authorized by the preparation step.

After package checks pass, authenticate with the official GitHub CLI and use:

```bash
gh auth login --hostname github.com --web
bash scripts/publish_private.sh
```

Do not put tokens/passwords into source files, shell arguments or chat. The upload helper checks the authenticated account, refuses an existing target/origin, stages only curated paths and creates a **private** repository. It never force-pushes, deletes a remote or changes visibility. A genuine local Git author identity is required; no identity is fabricated.

If GitHub CLI is unavailable, create an empty **private** repository through GitHub or GitHub Desktop and upload the extracted folder. Do not use the ZIP as the only repository content. Preserve hidden `.github`, `.gitignore` and `.gitattributes` files. Inspect the staged file list before the first push. Do not upload the parent research workspace.

## Deliberately excluded

Raw photos, feature caches, full DINO weights, optimizer checkpoints, private IDE/agent settings, credentials, SSH/migration scripts, conversation logs, manuscript drafts and third-party PDF papers. Small trained adapters and numeric score evidence are intentional inclusions. No script implicitly downloads data or weights.

GitHub warns for regular-Git files above50MiB and blocks files above100MiB; browser uploads have a25MiB limit. This artifact uses a stricter20MiB per-file preparation policy. External base weights should be distributed under upstream terms through an appropriate model/release storage service, not committed with the source. [Official large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

## Before sharing with reviewers or making public

1. Confirm repository visibility, journal anonymity requirements and actual reviewer access; a private URL is not automatically accessible.
2. Finalize code/model licensing with the project rights holders. `LICENSE_STATUS.md` is not an open-source license. Do not label the project MIT/Apache without approval.
3. Confirm the data access statement and photo reproduction permissions. Metadata and hashes do not grant photo rights. No images are bundled in this artifact.
4. Inspect model adapters, score/label evidence and source provenance; scan pattern checks are not complete security guarantees.
5. Re-run checksum, dataset-metadata, synthetic unit and saved-score replay checks on a clean checkout.
6. Finalize `CITATION.cff` and manuscript bibliographic metadata only when true details are known. Do not invent authors, acceptance or DOI.
7. Tag an immutable submission version and archive its SHA/checksums through a journal-approved route. A DOI/archive is a future action, not created here.
8. Do not change model parameters, thresholds or claimed test independence when reformatting the repository.

For intentional later code/document edits, re-run the tests/replay first and then explicitly run `python scripts/check_release.py --seal --refresh`. The previous checksum list is archived under `release/history/`; commit the reviewed changes and new checksums together. This repository-level packaging revision does not overwrite the original research experiment locks.
