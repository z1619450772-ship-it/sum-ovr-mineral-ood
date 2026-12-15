# Maintaining the public review repository

The canonical repository is [z1619450772-ship-it/sum-ovr-mineral-ood](https://github.com/z1619450772-ship-it/sum-ovr-mineral-ood). Use an ordinary reviewed commit and fast-forward push to update it. The historical `publish_private.sh` helper is for initial creation only. Do not run it to update an existing repository.

Keep the research workspace separate. Only add reviewed paths; never stage local credentials, workspace settings, temporary auth sessions, raw data or draft manuscripts. The 2026-11-30 validation and provenance files document the original preparation, not the current visibility. See the [December snapshot index](../release/research_index.json) for the additional files.

## Deliberately excluded

Raw photos, feature caches, full DINO weights, optimizer checkpoints, private IDE/agent settings, credentials, SSH/migration scripts, conversation logs, manuscript drafts and third-party PDF papers. Small trained adapters and numeric score evidence are intentional inclusions. No script implicitly downloads data or weights.

GitHub warns for regular-Git files above50MiB and blocks files above100MiB; browser uploads have a25MiB limit. This artifact uses a stricter20MiB per-file preparation policy. External base weights should be distributed under upstream terms through an appropriate model/release storage service, not committed with the source. [Official large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

## Before sharing with reviewers

1. Confirm repository visibility, journal anonymity requirements and actual reviewer access; a private URL is not automatically accessible.
2. Finalize code/model licensing with the project rights holders. `LICENSE_STATUS.md` is not an open-source license. Do not label the project MIT/Apache without approval.
3. Confirm the data access statement and photo reproduction permissions. Metadata and hashes do not grant photo rights. No images are bundled in this artifact.
4. Inspect model adapters, score/label evidence and source provenance; scan pattern checks are not complete security guarantees.
5. Re-run checksum, dataset-metadata, synthetic unit and saved-score replay checks on a clean checkout.
6. Finalize `CITATION.cff` and manuscript bibliographic metadata only when true details are known. Do not invent authors, acceptance or DOI.
7. Tag an immutable submission version and archive its SHA/checksums through a journal-approved route. A DOI/archive is a future action, not created here.
8. Do not change model parameters, thresholds or claimed test independence when reformatting the repository.

For intentional later code/document edits, re-run the tests/replay first and then explicitly run `python scripts/check_release.py --seal --refresh`. The previous checksum list is archived under `release/history/`; commit the reviewed changes and new checksums together. This repository-level packaging revision does not overwrite the original research experiment locks.
