# Pull Requests

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

A pull request is ready for review when its branch, its title and its description follow this page. Workflows check the branch and the title. Reviewers read the description.

If you work with Claude Code, the [Open a Pull Request](skills/open-pull-request.md) skill does all of it for you: type `/open-pull-request`.

## Branches

The component is the part of the repository that the pull request changes: `core`, `experiment`, `torch`, or `root` for everything outside the three packages. A pull request changes one component.

| Type | Branch name | Starts from | Target branch | Use it for |
| --- | --- | --- | --- | --- |
| **Feature / Fix** | `feature-<component>/<name>`<br>`fix-<component>/<name>` | `dev-<component>` | `dev-<component>` | Features and bug fixes in a package. |
| **Hotfix** | `hotfix-<component>/<name>` | `main` | `main` | Urgent fixes that can't wait for the next merge of the `dev` branch. |
| **Setup / Configuration** | `setup-<component>/<name>` | `main` | `main` | Configuration, workflows and project documentation. |
| **Release of a component** | `dev-<component>` | | `main` | What has gathered on the `dev` branch. Opened by maintainers. |

`feature` and `fix` branches exist for the three packages only. A change to `root` goes through a `setup-root/<name>` or `hotfix-root/<name>` branch.

A branch has to contain the tip of its target branch, and it can't contain merge commits. Rebase it when the target moves.

## Title

Into a `dev` branch, the title is a plain sentence that says what the change does:

- `Keep the best model of a run`

Into `main`, the title starts with a bump type, which decides the next version of the component:

| Bump type | Use it for | Example |
| --- | --- | --- |
| `patch` | Backwards-compatible bug fixes | `patch(core): draw precision at its own threshold` |
| `minor` | Backwards-compatible features | `minor(torch): add a callback for gradient norms` |
| `major` | Breaking changes | `major(experiment): rename the tracking clients` |
| `no-bump` | Changes without a release | `no-bump(torch/docs): correct the example of a trainer` |

The scope in parentheses is optional. Setup branches, and all branches of `root`, use `no-bump`.

## Description

GitHub fills a pull request with the [template](https://github.com/vasileios-ektor-papoulias/artifact-ml/blob/main/.github/PULL_REQUEST_TEMPLATE.md). Keep its sections in their order, and fill in all of them except the last two, which you remove when they are empty.

| Section | The question it answers |
| --- | --- |
| **Description** | What does this pull request deliver, in one or two sentences? |
| **Changes** | What would a user or a maintainer notice? One bullet for each change. |
| **Reason** | Which problem does it solve, or which use does it allow? |
| **Solution** | What is the idea, and which decisions need an explanation? |
| **Affected areas** | Which component changes, and which parts of it? |
| **Risks** | What breaks or behaves differently? What deserves a closer look? |
| **Tests** | What was checked, and why was the rest left out? |
| **Linked issues** | Which issues does it close or belong to? |
| **Screenshots** | What does the result look like? |

### Example

```markdown
## Description

The precision-threshold plot shows the precision of each threshold at that threshold.

## Changes

- Each point of the plot pairs a threshold with its own precision. The curve was shifted by one threshold.

## Reason

A user who picks a threshold from the plot gets a different precision from the one that they read.

## Solution

`precision_recall_curve` returns one precision more than there are thresholds. The extra value is the last one,
so the plot leaves out the last value instead of the first.

## Affected areas

`core`: `PRECISION_THRESHOLD_CURVE` of the binary classification toolkit.

## Risks

The plot differs from the one of the previous version for the same data.

## Tests

- [x] Unit tests added or updated, and passing
- [x] `ruff`, `pyright` and `mypy` pass
- [x] Documentation and demos follow the change
```

## Checks Before You Open It

Run the checks of a package in its directory, e.g. `artifact-core`. All of them but the format check also run on the pull request.

```bash
uv sync --locked
uv run ruff check --no-fix .
uv run ruff format --check .
uv run pyright
uv run mypy .
uv run pytest
```

On the pull request, SonarCloud also asks for 80% test coverage of the changed code.

## Relevant Pages

For detailed **contribution guidelines** please consult the relevant [docs](contributing.md).

For a detailed specification of Artifact's **DevOps processes** please consult the relevant [docs](devops_processes.md).

For a detailed specification of Artifact's **CI/CD pipelines** please consult the relevant [docs](cicd_pipelines.md).
