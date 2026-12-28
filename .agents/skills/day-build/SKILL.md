---
name: day-build
description: 'Day Shift Builder: implement up to 3 open day-shift issues as verified Draft PRs (no copilot, never merge to main).'
---

Execute approved `day-shift` issues in this repository directly inside Antigravity.

## Rules
- **Scope:** This repository only. Never read, search, or edit external vaults (`Antigravity-Brain`, `Personal`, `Study`) or unrelated repositories.
- **No Copilot (`no copilot`):** Do all coding, debugging, and testing directly in Antigravity. Never invoke `copilot.cmd` or assign `@copilot`.
- **Safe Git:** Never merge PRs and never push directly to `main`.

## Steps
1. Read root `AGENTS.md` and confirm the working tree is clean on up-to-date `main`.
2. List open approved issues: `gh issue list --label day-shift --state open --limit 10`. Execute at most 3 issues in sequence.
3. For each issue:
   - Start from clean `main` and create 1 short-lived branch (`fix/...`, `feat/...`, or `chore/...`).
   - Implement the minimal, focused change following `AGENTS.md` guardrails.
   - Run all local tests, linters, and Privacy Gate checks required by `AGENTS.md`.
   - Allow at most 2 fix retries per issue. If verification still fails, comment the exact failure and blockers on the issue, stop without pushing broken code, return to clean `main`, and move to the next issue.
   - Push the branch and open 1 Draft PR (`gh pr create --draft`):
     - Capitalized prefix title (max ~60 chars).
     - Label matching the change type (max 2 labels) and assignee `lilbordyyy`.
     - Body: `Closes #N`, 1-2 `**What & why:**` bullets, and exact `**Verification:**` command output.
   - Switch back to clean `main` before starting the next issue.
4. Report each Draft PR URL, verification result, and any skipped or blocked issues.
