## Summary
<!-- What does this PR change and why? -->

## Checklist
- [ ] `./scripts/verify_release.sh --fast` for quick iteration; `./scripts/verify_release.sh` passes locally (`0` lint findings, release tests, `.Git` consumer smoke, `api.golden`, hygiene)
- [ ] Any `pub fn` addition/change/removal updates `tests/invariants/api.golden` (and `lib.blood` + `tests/invariants/manifest.blood` if root public API)
- [ ] New ops/fixes include regression tests (`*_tests.blood` or `tests/`, never inline `verify`/`dbg` in `lib.blood` or `src/**/*.blood`)
- [ ] Architectural decisions recorded in `docs/adr/` if applicable
- [ ] Followed `docs/handbook/CHANGE_PLAYBOOK.md` and appended an entry to `docs/handbook/ENGINEERING_LOG.md` (for notable PRs)
- [ ] If touching `src/ops/` or `src/autograd/`, included `1T` benchmark delta and IEEE-754 parity diff
