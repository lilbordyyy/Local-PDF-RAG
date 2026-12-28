---
name: day-scout
description: 'Read-only Day Shift Scout audit: inspect repo, check prior art, and open up to 3 proposal issues (zero code edits, no copilot).'
---

Run a read-only Scout audit on this repository directly inside Antigravity.

## Rules
- **Scope:** This repository only. Never read, search, or edit external vaults (`Antigravity-Brain`, `Personal`, `Study`) or unrelated repositories.
- **No Copilot (`no copilot`):** Do all inspection, research, and issue drafting directly in Antigravity. Never invoke `copilot.cmd` or assign `@copilot`.
- **Read-only:** Zero code edits, zero branch changes, zero commits, and zero PRs.

## Steps
1. Read root `AGENTS.md` and check existing open issues with `gh issue list --state open --limit 50` so you do not propose duplicates.
2. Inspect the repository structure, source code, tests, docs, and CI workflows read-only.
3. Run a prior-art and docs check (`gh search repos` and `search_web`) for proven patterns, relevant standards, or library gotchas.
4. Select up to 3 highest-value, concrete findings (bugs, security/privacy gaps, test coverage, performance, docs, or small high-impact features).
5. Open at most 3 issues via `gh issue create`:
   - Capitalized prefix (`Feat:`, `Fix:`, `Perf:`, `Docs:`, `Chore:`, `Test:`, `Refactor:`, `Security:`, max ~60 chars).
   - Max 2 labels: 1 type label (`bug`, `enhancement`, `perf`, `documentation`, `chore`, `test`, `security`, or `audit`) + `proposal`.
   - Assignee: `lilbordyyy`.
   - Body sections: `**Problem:**`, `**Goal:**`, `**Done when:**`, and `**Scope/Constraints:**`.
   - Always pass the issue body via `--body-file <temp-utf8-file>` (e.g. `$env:TEMP\scout-issue.md`, never inline `--body` with newlines on Windows PowerShell 5.1) and remove the temp file afterward.
   - Verify each created issue body is non-truncated (`gh issue view <num> --json body`) before reporting.
6. Report the created issue URLs and a 1-line summary for each.
