---
name: write-commits
description: Draft or create Git commits in this repository using a type, a file or subsystem scope, a title, and a message body. Use when asked to draft a commit message or commit changes.
---

# Write commits

1. Inspect `git status --short` and the relevant diffs. Base the message on the changes included in the commit.
2. Write the subject as `type(scope): Title`. Use `feat` for a feature, `fix` for a bug fix, `test` for test-only changes, `docs` for documentation, `refactor` for behavior-preserving restructuring, or `chore` for maintenance. Use the filename including its extension for a single-file change. Use the repository-relative path if the filename is ambiguous, or the shared subsystem for changes across several files.
3. Start the title with a capitalized imperative verb and omit the trailing period. Add a blank line, then a short body explaining what changed and why.
4. When asked to create the commit, stage only the intended changes, review `git diff --cached`, then commit with the subject and body as separate `-m` arguments. If the staged changes include unrelated work, leave them staged and clarify the intended selection before committing. When asked for a draft, return the message without staging or committing anything.

## Example

```text
feat(test.py): Add convolution config selection

Accept a config name so each convolution case can be verified independently.
```
