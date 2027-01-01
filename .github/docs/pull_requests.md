# Pull Requests

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

A pull request is ready for review when its branch, its title and its description follow this page. Workflows check the branch and the title. Reviewers read the description.

If you work with Claude Code, type `/open-pull-request`: the [skill](https://github.com/vasileios-ektor-papoulias/artifact-ml/blob/main/docs/skills/open-pull-request.md) follows this page for you.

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

GitHub fills a pull request with the [template](https://github.com/vasileios-ektor-papoulias/artifact-ml/blob/main/.github/PULL_REQUEST_TEMPLATE.md). Keep its sections in their order. Remove only the last three, and only when they are empty.

Write for a reader who knows the package but not your change. They should understand from the description alone what changes, why, how it works and what could go wrong, and then read the diff to check it.

| Section | What belongs there |
| --- | --- |
| **Description** | What the pull request delivers, in one short paragraph. |
| **Changes** | One bullet for each change, with the class, method or page that it concerns. For bug fixes, a table with what a user sees, the cause, and the behaviour after the fix. |
| **Reason** | The problem that it solves or the use that it allows, with an example or a number. |
| **Solution** | The idea, the classes that carry it, and the decisions with the alternatives that you turned down. |
| **Affected areas** | The component, the parts that change, and what stays as it is. |
| **Risks** | Each change in behaviour that a user can notice, as before and after. What deserves a closer look. |
| **Test report** | What you ran, what came out, and what you did not test. |
| **Linked issues** | `Closes #12` or `Part of #12`. |
| **Supporting documentation** | Pages that change, and sources that the work rests on. |
| **Screenshots** | Plots or output that show the change, each with a line of description. |

The [examples](pull_request_examples.md) show the level of detail.

### Diagram

**Solution** contains a [Mermaid](https://mermaid.js.org/) diagram, which GitHub draws. Show how the parts work together, how the data flows, or what happens in which order. Use the names from the code, and keep it to what this pull request is about.

Some changes have nothing to draw, such as a corrected sentence or a raised version. Write that in one line in place of the diagram.

### Test report

CI shows that the checks pass, so a list of them tells a reader nothing. Report what only you know:

- **What ran**, with numbers: "`artifact-core` on Python 3.13: 2250 tests passed".
- **What the added tests prove.** For a bug fix, run them on the code without the fix. Say which of them fail there, and with what result.
- **What you tried by hand**, with the input and the result.
- **What you did not test**, and why. A reader can only judge a gap that they know about.

Report only what you ran. If a check failed, say so and why it doesn't matter for this change.

### A Release of a Component

The pull request from `dev-<component>` into `main` is read on its own, often months later. Describe everything that it brings, with the changes in behaviour for users. Links to the pull requests that it gathers come in addition.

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
