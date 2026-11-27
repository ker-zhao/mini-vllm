## What changed

<!-- A short summary of the change. -->

## Why

<!-- The problem this solves, or the motivation. Link an issue if applicable. -->

## Testing

<!-- Commands you ran and their results. Include benchmark numbers for performance changes. -->

- [ ] `pre-commit run --all-files`
- [ ] `pytest -m "not slow"`
- [ ] Slow model tests, if the change touches real model execution

## Checklist

- [ ] The change follows the conventions in `CONTRIBUTING.md`.
- [ ] New behavior has a test (or the PR explains why no test is practical).
- [ ] No model weights, API keys, `.env.local`, or machine-specific absolute paths are included.
- [ ] Performance claims include hardware, versions, workload, and the benchmark command.
