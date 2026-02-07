# AGENTS.md

## Purpose
- This file guides automated coding agents working in this repo.
- It lists build/lint/test commands and style conventions.
- Update this file when toolchains or practices change.

## Stack
- Python
- pyTorch
- Gymnasium
- Numpy

## Repo Status (auto-detected)
- Working directory contained no files besides `.` and `..`.
- No build configuration files were found.
- No language/runtime could be inferred.
- No Cursor or Copilot rules were detected.
- If files are added later, update the sections below accordingly.

## Quick Discovery Checklist
- Run `rg --files` to inventory new files.
- Look for build configs: `package.json`, `pyproject.toml`, `Cargo.toml`, `go.mod`, `Makefile`.
- Look for test configs: `pytest.ini`, `jest.config.*`, `vitest.config.*`, `tox.ini`, `phpunit.xml`.
- Look for formatter configs: `.editorconfig`, `.prettierrc*`, `ruff.toml`, `.eslintrc*`.
- Look for lint configs: `eslint`, `flake8`, `ruff`, `golangci`, `rubocop`.

## Commands (Current)
- Build: not detected (no build config found).
- Lint: not detected (no lint config found).
- Test: not detected (no test config found).
- Single test: not detected (no test runner found).
- If you add a toolchain, replace this section with concrete commands.

## Commands (How to fill in later)
- Python: `python -m build`, `ruff check .`, `pytest`, single test `pytest path/to/test.py::test_name`

## Style Principles
- Follow existing patterns; avoid reformatting unrelated code.
- Prefer small, focused changes that are easy to review.
- Keep functions short and single-purpose.
- Avoid introducing new dependencies without approval.
- Prefer explicit behavior over clever abstractions.

## Imports
- Group imports consistently (stdlib, third-party, local).
- Keep deterministic order; alphabetize within groups if standard.
- Avoid unused imports; remove them in the same change.
- Prefer named imports that clearly describe usage.

## Formatting
- Use the repository formatter if present.
- Otherwise, preserve existing whitespace and line length.
- Avoid mixing tabs and spaces in the same file.
- Keep trailing whitespace out of committed files.
- Wrap long lines only if the file's style already does.

## Types and Interfaces
- Use the most specific type that fits the data.
- Avoid `any`/dynamic types unless existing code uses them.
- Prefer type aliases or interfaces for complex structures.
- Keep type definitions close to their usage.

## Naming Conventions
- Match the file's existing naming style.
- Use descriptive, intent-revealing names.
- Avoid one-letter variable names except in tight loops.
- Use `camelCase` for variables/functions where applicable.
- Use `PascalCase` for types/classes where applicable.
- Use `SCREAMING_SNAKE_CASE` for constants where applicable.

## Error Handling
- Check and handle errors at the boundary of operations.
- Prefer returning informative errors over silent failures.
- Include contextual details when wrapping errors.
- Avoid swallowing exceptions unless explicitly documented.
- Keep error messages user-focused and actionable.

## Logging
- Do not add logging unless required for the task.
- If logging exists, follow the existing levels and format.
- Avoid logging secrets or personally identifiable information.

## Configuration
- Keep configuration centralized; do not duplicate constants.
- Use environment variables only if the repo already does.
- Document new config keys in relevant docs if added.

## Dependencies
- Prefer built-in libraries when sufficient.
- Vet new dependencies for license and size concerns.
- Update lockfiles if the ecosystem requires them.

## Testing Guidelines
- Add tests only when a test framework exists.
- Keep tests focused on behavior rather than implementation.
- Name tests clearly for the scenario they cover.
- Avoid flaky timing-based assertions.
- Use the smallest fixture data that demonstrates the case.

## Single-Test Guidance (Generic)
- Prefer runner-supported selectors (test name or path).
- Keep selection flags in the command section once known.
- If no selector exists, use file path scoping.

## Documentation
- Update docs only when user requests or behavior changes.
- Keep README changes concise and factual.
- Do not add new docs unless explicitly asked.

## Commit/PR Hygiene
- Do not commit unless the user asks.
- Keep commit messages concise and purpose-focused.
- Avoid formatting-only commits unless requested.

## Security
- Never introduce secrets or credentials in code.
- Avoid logging secrets and redact if necessary.
- Validate external inputs where applicable.

## Performance
- Avoid premature optimization.
- Prefer simple, readable code that meets requirements.
- Consider algorithmic complexity when handling large datasets.

## Accessibility (UI/UX)
- Maintain existing accessibility patterns.
- Keep contrast and keyboard navigation intact.
- Do not remove labels or aria attributes.

## Internationalization
- Preserve existing localization keys.
- Do not hard-code strings if i18n system exists.

## Cursor/Copilot Rules
- No `.cursorrules`, `.cursor/rules/`, or `.github/copilot-instructions.md` found.
- If such files are added, merge their rules into this document.

## Updating This File
- Update command sections when toolchains appear.
- Keep style guidance aligned with real code patterns.
- Add repo structure overview once folders exist.

## Notes for Agents
- Confirm file existence before editing.
- Use `rg` or `glob` for discovery, not `find`/`grep`.
- Prefer `edit` tool over rewriting entire files.
- Avoid large refactors unless explicitly requested.
- Ask for clarification if requirements are ambiguous.
- Keep responses concise and actionable.
- End.
