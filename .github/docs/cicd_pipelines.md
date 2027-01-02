# CI/CD Pipelines

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

## Overview

CI/CD for Artifact-ML relies on GitHub actions.

The github actions workflows powering our CI/CD pipeline delegate to shell scripts.

The latter are organized under the `.github/scripts` directory.

All scripts are unit-tested using the [Bats](https://github.com/bats-core/bats-core) framework.

Tests are organized in `.github/tests`. Their directory structure mirrors that of `.github/scripts`.


## GitHub Actions Workflows

<p align="center">
  <img src="../assets/github_actions_logo.png" width="500" alt="Github Actions Logo">
</p>


### Workflow Name Convention

All Github Actions workflows follow the naming convention:

<p align="center">
  <strong><code>AREA_TRIGGER[SCOPE]</code></strong>
</p>

- **AREA** – high level operation spec (e.g. `CI`, `ENFORCE`, `LINT`, `PUBLISH`).
- **TRIGGER** – event that triggers the workflow (`PUSH`, `PR`, `SCHEDULE`).
- **SCOPE** – relevant component or branch (`CORE`, `EXPERIMENT`, `TORCH`).

### GitHub Actions Workflow Registry

#### Push Triggers

##### Feature Branch CI (path-filtered)
- `ci_push_core.yml` (workflow name: CI_PUSH[CORE]): runs CI checks when changes to `artifact-core/**` are pushed to any branch except `main`.
- `ci_push_experiment.yml` (workflow name: CI_PUSH[EXPERIMENT]): runs CI checks when changes to `artifact-experiment/**` are pushed to any branch except `main`.
- `ci_push_torch.yml` (workflow name: CI_PUSH[TORCH]): runs CI checks when changes to `artifact-torch/**` are pushed to any branch except `main`.

**Note:** These workflows **skip execution if an open PR exists** for the branch (to avoid duplicate CI runs). For example, `CI_PUSH[CORE]` on `dev-core` skips if a `dev-core → main` PR is open (since `CI_PR[MAIN]` will handle testing).
 
##### Branch: main
- `ci_push_main.yml` (workflow name: CI_PUSH[MAIN]): unified post-merge workflow with the following job chain:
  1. **`validate-and-extract`**: single job with 4 steps: (a) lints merge commit message, (b) lints merge commit description, (c) extracts component name via `get_component_name.sh`, (d) extracts bump type via `get_bump_type.sh`. Outputs `component` and `bump_type`.
  2. **`ci-component`** (needs: validate-and-extract): runs CI checks (lint, type checks, test, Codecov, SonarCloud, build) for **all components**.
  3. **`bump-version`** (needs: ci-component, validate-and-extract): calls `job.sh` directly with the extracted component and bump type to update `pyproject.toml` and push version tag (format: `<component>-v<version>`, e.g., `core-v1.2.3`). Skipped if component is root or bump type is no-bump.
  4. **`publish`** (needs: bump-version, validate-and-extract): triggers `PUBLISH[PYPI]` via `gh workflow run` with the component name after bump completes successfully. The publish workflow reads the current version from the component's `pyproject.toml` and creates a GitHub Release for the version tag that was pushed by bump-version.
  5. **`sync-dev-branches`** (needs: ci-component, bump-version): triggers `SYNC[DEV_BRANCHES]` via `gh workflow run`. Skipped if the CI checks or the version bump failed.

#### Dev Branch Synchronization

- `sync_dev_branches.yml` (workflow name: SYNC[DEV_BRANCHES]): fast-forwards the dev integration branches (`dev-core`, `dev-experiment`, `dev-torch`) to the current tip of `main` via `sync_dev_branches.sh`. It has a single trigger, **`workflow_dispatch`**, with a `target` input (`all` | `core` | `experiment` | `torch`). It is started in two ways:
  - **By `CI_PUSH[MAIN]`**, after a successful run: the dev branches follow `main` after every merge, *including* the `Bump version to ... [skip ci]` commit pushed during that run (a plain `push` trigger would miss it, since `[skip ci]` suppresses push-triggered workflows).
  - **By hand**, for selective syncing.

  Pushes authenticate via `PAT_TOKEN` (the same identity as the version bump automation), so the workflow operates under that account's ruleset bypass. Syncs are idempotent no-ops when the dev branches are already at `main`'s tip; diverged dev branches are skipped and reported (see `sync_dev_branches.sh`).

#### Schedule Triggers

- `ci_schedule.yml` (workflow name: CI_SCHEDULE[NEWEST_DEPENDENCIES]): runs the tests of all components every Monday, and by hand via `workflow_dispatch`, with the newest versions of their dependencies that `pyproject.toml` allows, on the oldest and the newest supported Python. The other CI workflows install the versions of `uv.lock`, so they don't notice a release of a dependency that breaks a package for its users. A failed run blocks no pull request. GitHub reports it to whoever last edited the schedule.

#### Manual Workflows (workflow_dispatch only)

##### Version Bumping
- `bump_component.yml` (workflow name: BUMP_COMPONENT): manual fallback workflow for version bumping via `workflow_dispatch` only—accepts `component` and `bump_type` as inputs, updates the relevant `pyproject.toml`, and pushes a git tag (format: `<component>-v<version>`, e.g., `core-v1.2.3`). **Note:** Version bumping normally happens automatically via `CI_PUSH[MAIN]` after PR merge. This workflow is provided as a fallback should the need arise (e.g., CI_PUSH[MAIN] bump-version job failure requiring manual intervention, or testing version bump logic in isolation).

##### Publishing
- `publish.yml` (workflow name: PUBLISH[PYPI]): publishes packages to PyPI via `workflow_dispatch` only—triggered explicitly by `CI_PUSH[MAIN]` after bump-version completes (via `gh workflow run`), or manually via the Actions UI. Consists of two jobs: (1) **`get-version`**: extracts the current version from the component's `pyproject.toml` using `get_version_from_pyproject.sh`; (2) **`publish`**: builds the package using uv, publishes to PyPI using Trusted Publishing (OIDC), and creates a GitHub Release for the existing version tag (format: `<component>-v<version>`, e.g., `core-v1.2.3`) that was created by the bump-version job, attaching the built artifacts and auto-generated release notes.
- `publish_test.yml` (workflow name: PUBLISH[TEST_PYPI]): publishes packages to TestPyPI when manually triggered via workflow dispatch. Single job that builds the package using uv and publishes to TestPyPI using Trusted Publishing (OIDC) for testing purposes before production release.

#### PR Triggers

##### dev-core
- `ci_pr_dev_core.yml` (workflow name: CI_PR[DEV_CORE]): runs full CI (lint, type checks, test with coverage, Codecov, SonarCloud, build) for PRs targeting `dev-core` (pre-merge gating). **Skips CI if `artifact-core/` has no changes** (uses `check_component_changed.sh`),
- `enforce_branch_naming_pr_dev_core.yml` (workflow name: ENFORCE_BRANCH_NAMING_PR[DEV_CORE]): ensures that branches being PR'd to `dev-core` follow the naming convention: `feature-core/<descriptive_name>`, `fix-core/<descriptive_name>`,
- `enforce_change_dirs_pr_dev_core.yml` (workflow name: ENFORCE_CHANGE_DIRS_PR[DEV_CORE]): ensures PRs to `dev-core` only modify files in their corresponding directories,
- `enforce_no_merge_commits_pr_dev_core.yml` (workflow name: ENFORCE_NO_MERGE_COMMITS_PR[DEV_CORE]): ensures PR head branches contain no merge commits (stale branches must be rebased, not back-merged),

##### dev-experiment
- `ci_pr_dev_experiment.yml` (workflow name: CI_PR[DEV_EXPERIMENT]): runs full CI (lint, type checks, test with coverage, Codecov, SonarCloud, build) for PRs targeting `dev-experiment` (pre-merge gating). **Skips CI if `artifact-experiment/` has no changes** (uses `check_component_changed.sh`),
- `enforce_branch_naming_pr_dev_experiment.yml` (workflow name: ENFORCE_BRANCH_NAMING_PR[DEV_EXPERIMENT]): ensures that branches being PR'd to `dev-experiment` follow the naming convention: `feature-experiment/<descriptive_name>`, `fix-experiment/<descriptive_name>`,
- `enforce_change_dirs_pr_dev_experiment.yml` (workflow name: ENFORCE_CHANGE_DIRS_PR[DEV_EXPERIMENT]): ensures PRs to `dev-experiment` only modify files in their corresponding directories,
- `enforce_no_merge_commits_pr_dev_experiment.yml` (workflow name: ENFORCE_NO_MERGE_COMMITS_PR[DEV_EXPERIMENT]): ensures PR head branches contain no merge commits (stale branches must be rebased, not back-merged),

##### dev-torch
- `ci_pr_dev_torch.yml` (workflow name: CI_PR[DEV_TORCH]): runs full CI (lint, type checks, test with coverage, Codecov, SonarCloud, build) for PRs targeting `dev-torch` (pre-merge gating). **Skips CI if `artifact-torch/` has no changes** (uses `check_component_changed.sh`),
- `enforce_branch_naming_pr_dev_torch.yml` (workflow name: ENFORCE_BRANCH_NAMING_PR[DEV_TORCH]): ensures that branches being PR'd to `dev-torch` follow the naming convention: `feature-torch/<descriptive_name>`, `fix-torch/<descriptive_name>`,
- `enforce_change_dirs_pr_dev_torch.yml` (workflow name: ENFORCE_CHANGE_DIRS_PR[DEV_TORCH]): ensures PRs to `dev-torch` only modify files in their corresponding directories,
- `enforce_no_merge_commits_pr_dev_torch.yml` (workflow name: ENFORCE_NO_MERGE_COMMITS_PR[DEV_TORCH]): ensures PR head branches contain no merge commits (stale branches must be rebased, not back-merged),

##### main
- `ci_pr_main.yml` (workflow name: CI_PR[MAIN]): runs full CI (lint, type checks, test with coverage, Codecov, SonarCloud, build) for PRs targeting `main` (pre-merge gating). **Skips CI for components that have no changes** (uses `check_component_changed.sh` to detect),
- `lint_title_pr_main.yml` (workflow name: LINT_TITLE_PR[MAIN]): ensures PR titles to `main` follow the appropriate semantic versioning prefix convention (see *Versioning and PRs to `main`*),
- `lint_workflows_pr_main.yml` (workflow name: LINT_WORKFLOWS_PR[MAIN]): checks the workflow files themselves, with [actionlint](https://github.com/rhysd/actionlint) for mistakes and [zizmor](https://docs.zizmor.sh) for security (rules switched off in `.github/zizmor.yml`, each with its reason),
- `enforce_branch_naming_pr_main.yml` (workflow name: ENFORCE_BRANCH_NAMING_PR[MAIN]): ensures that branches being PR'd to `main` follow the naming convention: `dev-<component>`, `hotfix-<component>/*`, or `setup-<component>/*`
- `enforce_no_merge_commits_pr_main.yml` (workflow name: ENFORCE_NO_MERGE_COMMITS_PR[MAIN]): ensures PR head branches contain no merge commits (stale branches must be rebased, not back-merged). PRs from `dev-*` branches are exempt: dev integration branches legitimately contain the merge commits of feature/fix PRs,
- `enforce_change_dirs_pr_main.yml` (workflow name: ENFORCE_CHANGE_DIRS_PR[MAIN]) - Ensures:
  - PRs from `dev-core` to `main` only modify files in the `artifact-core` directory
  - PRs from `dev-experiment` to `main` only modify files in the `artifact-experiment` directory
  - PRs from `dev-torch` to `main`only modify files in the `artifact-torch` directory
  - PRs from `hotfix-core/*` branches to `main` only modify files in the `artifact-core` directory
  - PRs from `hotfix-experiment/*` branches to `main` only modify files in the `artifact-experiment` directory
  - PRs from `hotfix-torch/*` branches to `main` only modify files in the `artifact-torch` directory
  - PRs from `hotfix-root/*` or `setup-root/*` branches to `main` only modify files outside the component source code directories (`artifact-core/artifact_core/`, `artifact-experiment/artifact_experiment/`, `artifact-torch/artifact_torch/`).


## Branch Protection Rulesets

### `main-protection` Ruleset

**Target branch pattern:** `main`

| Rule | Setting |
|------|---------|
| Restrict deletions | ✅ Enabled |
| Require pull request before merging | ✅ Enabled |
| Required approvals | 0 (configurable) |
| Require status checks to pass | ✅ Enabled |
| Block force pushes | ✅ Enabled |

**Required status checks:**

| Check Name | Source Workflow |
|------------|-----------------|
| `ci-component (artifact-core, artifact_core, core)` | `CI_PR[MAIN]` |
| `ci-component (artifact-experiment, artifact_experiment, experiment)` | `CI_PR[MAIN]` |
| `ci-component (artifact-torch, artifact_torch, torch)` | `CI_PR[MAIN]` |
| `lint-pr-title` | `LINT_TITLE_PR[MAIN]` |
| `enforce-branch-naming` | `ENFORCE_BRANCH_NAMING_PR[MAIN]` |
| `enforce-change-dirs` | `ENFORCE_CHANGE_DIRS_PR[MAIN]` |
| `CodeFactor` | CodeFactor (GitHub app) |

**Note:** SonarCloud is required through `ci-component`: the job waits for the quality gate and fails with it. SonarCloud's own check is **not** in the list, because it reports only for a component that has changes. A pull request without such changes would wait for it forever.

**Note:** CodeFactor is an app and not a workflow. It reports on every pull request into `main`, whatever files it changes.

**Note:** For matrix jobs, use the job name with matrix values (e.g., `ci-component (artifact-core, artifact_core, core)`), NOT the workflow name prefix. Use GitHub's autocomplete when adding required checks.

### `dev-protection` Ruleset

**Target branch pattern:** `dev-*` (covers `dev-core`, `dev-experiment`, `dev-torch`)

| Rule | Setting |
|------|---------|
| Restrict deletions | ✅ Enabled |
| Require pull request before merging | ✅ Enabled |
| Required approvals | 0 (configurable) |
| Require status checks to pass | ✅ Enabled |
| Block force pushes | ✅ Enabled |
| Bypass list | Repository admins (allows force push for rebasing) |

**Required status checks:**

| Check Name | Source Workflow |
|------------|-----------------|
| `ci-component` | `CI_PR[DEV_CORE]`, `CI_PR[DEV_EXPERIMENT]`, `CI_PR[DEV_TORCH]` |
| `enforce-branch-naming` | `ENFORCE_BRANCH_NAMING_PR[DEV_*]` |
| `enforce-change-dirs` | `ENFORCE_CHANGE_DIRS_PR[DEV_*]` |

**Note:** SonarCloud is required through `ci-component`, as on `main`. CodeFactor is not in the list: it reports on pull requests into `main` alone.

**Note:** For `dev-*` branches, each component has its own CI workflow. The ruleset pattern `dev-*` covers all three. Since dev workflows don't use a matrix, the check name is simply `ci-component`.

### `dev-no-deletion` Ruleset

**Target branches:** `dev-core`, `dev-experiment`, `dev-torch`

| Rule | Setting |
|------|---------|
| Restrict deletions | ✅ Enabled |
| Bypass list | Empty |

Repository admins bypass `dev-protection`. This ruleset has no bypass, so nobody can delete one of the three branches by mistake.


## CICD Scripts

The github actions workflows powering our CI/CD pipeline delegate to shell scripts.

The latter are organized under the `.github/scripts` directory.

<p align="center">
  <img src="../assets/shell_logo.png" width="500" alt="Shell Logo">
</p>

### Execution Context

All scripts are designed to run from the repository root.

This means:

- Workflow files (`.github/workflows/*.yml`) execute scripts using paths relative to the repository root (e.g., `.github/scripts/linting/check_is_merge_commit.sh`),
- Scripts reference other scripts using paths relative to the repository root (e.g., `.github/scripts/linting/lint_commit_description.sh`),
- CICD script functional tests run scripts from the repository root context.

This approach aligns with GitHub Actions' standard execution context, where workflows run from the repository root.

### Script Registry

#### Linting Scripts (`.github/scripts/linting/`)

- `check_is_merge_commit.sh`:
  - **Given:** the currently checked-out commit (typically `$GITHUB_SHA`/`HEAD`).
  - **Does:** counts parent commits; if >1, it’s a merge commit. Prints the parent count to stdout.
  - **Outcome:** exits `0` for merge commits (multi-parent), `1` otherwise.

- `detect_bump_pattern.sh`:
  - **Given:** a text string (e.g., PR title or commit body).
  - **Does:** lowercases the text and checks if it **starts with** a `bump_type` prefix i.e. `patch:`, `minor:`, `major:`, `no-bump:` or their scoped counterparts e.g. `patch(scope):`.
  - **Outcome:** prints the bump type (`patch` | `minor` | `major` | `no-bump`) to stdout; exits `1` if no valid prefix.

- `extract_branch_info.sh`:
  - **Given:** a branch name following the repository’s branch-naming convention.
  - **Does:** validates the **shape** and parses `branch_type` and `component_name`. Rules:
    - `dev-<component>` *(no trailing `/…` allowed)*
    - `<branch_type>-<component>/<descriptive-name>` for **non-dev** types
  - **Outcome:** prints JSON `{"branch_type":"…","component_name":"…"}` to stdout on success; exits `1` if the branch name doesn’t follow one of the valid shapes.
  - **Examples:**
    - `dev-core` --> `{"branch_type":"dev","component_name":"core"}`
    - `dev-experiment` --> `{"branch_type":"dev","component_name":"experiment"}`
    - `dev-torch` --> `{"branch_type":"dev","component_name":"torch"}`
    - `hotfix-core/fix-ci` --> `{"branch_type":"hotfix","component_name":"core"}`
    - `hotfix-torch/patch-loader-crash` --> `{"branch_type":"hotfix","component_name":"torch"}`
    - `setup-core/seed` --> `{"branch_type":"setup","component_name":"core"}`
    - `setup-experiment/init-config` --> `{"branch_type":"setup","component_name":"experiment"}`
    - `feature-torch/add-dataloader` --> `{"branch_type":"feature","component_name":"torch"}`
    - `feature-core/improve-logging` --> `{"branch_type":"feature","component_name":"core"}`
    - `fix-core/harden-ci` --> `{"branch_type":"fix","component_name":"core"}`
    - `fix-experiment/typo-in-docs` --> `{"branch_type":"fix","component_name":"experiment"}`

- `lint_branch_name.sh`:
  - **Given:** `<branch_name>` and optional space-separated lists:
    - **`<ALLOWED_COMPONENTS>`** (default: `root core experiment torch`)
    - **`<ALLOWED_BRANCH_TYPES>`** (default: `dev hotfix setup`)
  - **Does:**
    1) Calls `extract_branch_info.sh` to **validate the branch shape** and parse `branch_type` + `component_name`. Shape rules:
       - `dev-<component>` *(no trailing `/…` allowed)*
       - `<branch_type>-<component>/<descriptive-name>` for **non-dev** types (e.g., `hotfix`, `setup`; plus any others your extractor supports)
    2) Verifies **`branch_type ∈ ALLOWED_BRANCH_TYPES`** and **`component_name ∈ ALLOWED_COMPONENTS`**.
  - **Outcome:**
    - **Success (`exit 0`)** → prints the parsed JSON to **stdout** (e.g. `{"branch_type":"dev","component_name":"core"}`)
    - **Failure (`exit 1`)** → prints guidance (allowed components/types and example shapes) to **stderr**.

- `enforce_no_merge_commits.sh`:
  - **Given:** `<head_ref>` (PR source branch) and `<base_ref>` (PR target branch).
  - **Does:** exempts `dev-*` head branches (their history legitimately contains feature/fix PR merge commits); otherwise fetches `origin/<head_ref>` and `origin/<base_ref>` and scans the range `origin/<base_ref>..origin/<head_ref>` for merge commits (deliberately avoiding `HEAD`, since pull_request checkouts use GitHub's synthetic merge ref, which would false-positive).
  - **Outcome:** exits `0` when the branch contains no merge commits on top of the base (or is exempt); exits `1` listing the offending merge commits with guidance to rebase (e.g., after GitHub's default *Update branch* button merged the base back into the branch). This keeps PR branch history linear---see *Branch Hygiene and Merge Cadence* in `devops_processes.md`.
  - **Usage:** used by `ENFORCE_NO_MERGE_COMMITS_PR[MAIN]` and `ENFORCE_NO_MERGE_COMMITS_PR[DEV_*]` workflows.

- `lint_pr_title.sh`:
   - **Given:** `"PR Title"` and optionally `[branch_name]`.
   - **Does:** enforces that the title starts with a `bump_type` prefix (`patch:`, `minor:`, `major:`, `no-bump:` or their scoped counterparts e.g. `patch(scope):`). If a `branch_name` is provided and its component parses to `root`, then only `no-bump:` is allowed.
   - **Outcome:** prints the `bump_type` to stdout on success; exits `1` with a clear message if the prefix is missing/invalid or the root rule is violated.

- `lint_commit_description.sh`:
  - **Given:** the **body/description** of the last commit (merge commit in typical PR merges).
  - **Does:** ensures the description begins with a semantic prefix by passing it to `detect_bump_pattern.sh`.
  - **Outcome:** prints the resolved bump type to stdout (`patch` | `minor` | `major` | `no-bump`) and exits `0`; if empty or missing the prefix, prints errors and exits `1`.

- `lint_commit_message.sh`:
  - **Given:** the **subject** of the last commit (expected GitHub merge subject like `Merge pull request #123 from user/branch` or `... user:branch`).
  - **Does:** extracts the `branch` from the subject and validates its naming via `extract_branch_info.sh`.
  - **Outcome:** prints the `component_name` to stdout on success; exits `1` if the subject isn’t a merge format or the branch naming is invalid.

- `lint_merge_commit_description.sh`:
  - **Given:** current commit context (CI).
  - **Does:** confirms the commit is a **merge commit** (`check_is_merge_commit.sh`), then validates the **merge commit description** by invoking `lint_commit_description.sh`.
  - **Outcome:** prints `bump_type` to stdout on success; exits `1` if not a merge commit or the description/prefix validation fails.

- `lint_merge_commit_message.sh`:
  - **Given:** current commit context (CI).
  - **Does:** verifies that the current commit **is a merge commit** (`check_is_merge_commit.sh`), then validates the **merge commit subject** by invoking `lint_commit_message.sh`.
  - **Outcome:** prints the parsed **component_name** to stdout on success; exits `1` if the commit isn’t a merge or if the subject validation fails.



#### Publishing Scripts (`.github/scripts/publishing/`)

- `extract_component_from_tag.sh`:
  - **Given:** `<event_name>` (`workflow_dispatch`), `<ref_name_or_tag>` (unused for workflow_dispatch), and `<manual_component_input>` (component name).
  - **Does:** extracts the component name from workflow_dispatch input. (Tag parsing code is retained for backward compatibility but not used since `PUBLISH[PYPI]` only uses workflow_dispatch.)
  - **Outcome:** prints JSON object with `component` and `version` fields to stdout (e.g., `{"component":"core","version":"manual"}`); exits `1` with `::error::` prefixed diagnostics if validation fails or required parameters are missing.
  - **Examples:**
    - `extract_component_from_tag.sh "workflow_dispatch" "" "experiment"` → `{"component":"experiment","version":"manual"}`

- `get_version_from_pyproject.sh`:
  - **Given:** `<component>` (component name: `core`, `experiment`, or `torch`).
  - **Does:** validates the component name, locates the component's `pyproject.toml` file (e.g., `artifact-core/pyproject.toml`), and extracts the version field using regex pattern matching.
  - **Outcome:** prints the version string to stdout (e.g., `1.2.3`); exits `1` with `::error::` prefixed diagnostics if the component is invalid, `pyproject.toml` is missing, or the version field cannot be extracted or has invalid format.
  - **Usage:** used by `PUBLISH[PYPI]` and `PUBLISH[TEST_PYPI]` workflows to read the current version from the component's `pyproject.toml` after version bump.
  - **Examples:**
    - `get_version_from_pyproject.sh "core"` → `1.2.3`
    - `get_version_from_pyproject.sh "experiment"` → `0.5.1`

#### Path Enforcement Scripts (`.github/scripts/enforce_path/`)

- `check_component_changed.sh`:
  - **Given:** `<component_dir>` (e.g., `artifact-core`) and optional `[base_ref]` (default: `HEAD~1`).
  - **Does:** checks if any files in the component directory changed between the base ref and HEAD using `git diff`.
  - **Outcome:** prints `true` if changes exist, `false` otherwise; exits `0` on success, `1` on missing arguments.
  - **Usage:** used by PR CI workflows (`CI_PR[MAIN]`, `CI_PR[DEV_*]`) to skip CI/SonarCloud/Codecov for components that have no changes (prevents "0% coverage on new code" errors).

- `enforce_change_dirs_main.sh`:
  - **Given:** `<head_ref>` (source branch) and `<base_ref>` (target branch, should be `main`).
  - **Does:** routes to the appropriate directory enforcement check based on the source branch pattern:
    - `dev-<component>` → changes must be in `artifact-<component>/`
    - `hotfix-<component>/*` → changes must be in `artifact-<component>/`
    - `*-root/*` (setup-root, hotfix-root) → changes must be **outside** component source directories
  - **Outcome:** exits `0` if directory check passes, `1` if check fails or branch pattern is unrecognized.
  - **Usage:** used by `ENFORCE_CHANGE_DIRS_PR[MAIN]` workflow to enforce directory restrictions on PRs to main.

- `ensure_changed_files_in_dir.sh`:
  - **Given:** `<component_dir>` (repo-root prefix, e.g., `artifact-core`) and `<base_ref>` (e.g., `main`).
  - **Does:** fetches `origin/<base_ref>`, computes `merge-base(origin/<base_ref>, HEAD)`, and diffs `MB..HEAD`; then verifies every changed path **starts with** `<component_dir>/`.
  - **Outcome:** exits `0` if all changed files are under `<component_dir>/`; otherwise exits `1` and lists the offending paths.

- `ensure_changed_files_outside_dirs.sh`:
  - **Given:** `<base_ref>` and one or more `<dir>` prefixes (repo-root, e.g., `docs`, `packages/app`).
  - **Does:** fetches `origin/<base_ref>`, computes `merge-base(origin/<base_ref>, HEAD)`, diffs `MB..HEAD`; then checks that **no** changed path starts with any forbidden `<dir>/` (regex-escaped, trailing slash normalized).
  - **Outcome:** exits `0` if all changes are **outside** the listed directories; otherwise exits `1` and prints the paths that violate the rule.

#### GitHub API Scripts (`.github/scripts/github/`)

- `check_open_pr.sh`:
  - **Given:** `<branch_name>` (e.g., `feature-core/my-feature`).
  - **Does:** queries the GitHub API via `gh pr list` to check if there is an open pull request with the given branch as its head.
  - **Outcome:** prints `true` to stdout if an open PR exists, `false` otherwise; exits `0` on success, `1` on missing arguments or if `GH_TOKEN` is not set.
  - **Environment:** requires `GH_TOKEN` environment variable for API access.
  - **Usage:** used by `CI_PUSH[CORE/EXPERIMENT/TORCH]` workflows to skip CI when a PR is open (to avoid duplicate runs with `CI_PR[DEV_*]`).

- `sync_dev_branches.sh`:
  - **Given:** optional `[target]` (`all` (default) | `core` | `experiment` | `torch`).
  - **Does:** for each requested component, fetches `origin/dev-<component>` and compares it to `origin/main`: branches already at `main`'s tip are skipped (idempotent no-op); branches that are strict ancestors of `main` are fast-forwarded by pushing `origin/main` to the dev branch ref (never creating merge commits or rewriting history); branches holding commits **not** reachable from `main` (diverged) are left untouched and collected for reporting.
  - **Outcome:** exits `0` when all requested branches are at (or were fast-forwarded to) `main`; exits `1` on an invalid target or if any branch was diverged---after still syncing all healthy branches---listing the diverged branches in `::error::` diagnostics.
  - **Usage:** used by `SYNC[DEV_BRANCHES]` (started by `CI_PUSH[MAIN]`, or via manual dispatch).

#### Version Bump Scripts (`.github/scripts/version_bump/`)


- `get_bump_type.sh`:
  - **Given:** the current commit context (typically the PR merge commit).
  - **Does:** reads the **commit description/body** of the current commit, delegates to `lint_commit_description.sh` to validate and extract the semantic version prefix.
  - **Outcome:** prints the resolved bump type (`patch` | `minor` | `major` | `no-bump`) to stdout; exits `1` if the description is empty or lacks a valid prefix.
  - **Usage:** `get_bump_type.sh` (reads HEAD commit description)

- `get_component_name.sh`:
  - **Given:** the current commit context (expected to be a GitHub **merge commit**).
  - **Does:** verifies HEAD is a merge commit (`check_is_merge_commit.sh`), parses the **commit subject** (e.g., `Merge pull request #123 from user/dev-core`), extracts and validates the branch name via `lint_commit_message.sh`, and returns the component name.
  - **Outcome:** prints the **component name** (e.g., `core`) to stdout, or empty string if not a merge commit or no component found; exits `0` always (consumers check for empty stdout).
  - **Usage:** `get_component_name.sh` (reads HEAD commit message)

- `get_pyproject_path.sh`:
  - **Given:** a **component name** (e.g., `core`, `experiment`, `torch`, or `root`).
  - **Does:** maps the component name to its artifact directory (e.g., `core` → `artifact-core`), resolves the expected `pyproject.toml` location, and verifies the file exists. For `root` or no component, uses the repository root `pyproject.toml`.
  - **Outcome:** prints the repo-relative path to `pyproject.toml` to stdout (e.g., `artifact-core/pyproject.toml`); exits `1` with an error if it cannot find the required file.

- `update_pyproject.sh`:
  - **Given:** `<pyproject_path>` and `<bump_type>` (`patch|minor|major`).
  - **Does:** uses **`uv version`** to bump the version in the given `pyproject.toml` and in the `uv.lock` beside it. uv handles reading the current version, calculating the new version according to semantic versioning rules, and updating the files in place.
  - **Outcome:** prints the **new version** to stdout (e.g., `1.3.0`) and exits `0`; exits `1` if the file is missing, bump type is invalid, or uv encounters an error.
  - **Note:** Requires uv to be installed and available in PATH.

- `get_component_tag.sh`:
  - **Given:** `<version>` and optional `<component_name>` (e.g., `1.3.0` and `core`).
  - **Does:** formats a tag string: `v<version>` if no component, or `<component>-v<version>` (e.g., `core-v1.3.0`).
  - **Outcome:** prints the **tag name** to stdout; exits `1` if inputs are empty or malformed.

- `push_version_update.sh`:
  - **Given:** the modified repo state, `<tag_name>`, and commit message context.
  - **Does:** stages the changes (`pyproject.toml` and the `uv.lock` beside it), creates a commit, creates/updates the Git tag, and pushes commit + tag to the remote (typically `origin`). Can be gated by CI permissions on forks.
  - **Outcome:** prints a short summary (commit and tag) to stderr/stdout and exits `0`; exits `1` on any git error (e.g., auth, non-fast-forward, missing remote).

- `bump_component_version.sh`:
  - **Given:** `<bump_type>`, `<component_name>`, and optionally an explicit `<pyproject_path>`.
  - **Does:** resolves the `pyproject.toml` (via `get_pyproject_path.sh` if needed), uses uv to bump the version (`update_pyproject.sh`), computes the **tag** (`get_component_tag.sh`), and pushes the changes with the tag (`push_version_update.sh`).
  - **Outcome:** prints the **new version** and **tag** to stdout (or logs), exits `0` on success; exits `1` if any step fails (resolve, update, tag, or push).

- `job.sh`:
  - **Given:** `<component_name>` and `<bump_type>` as CLI arguments.
  - **Does:** validates arguments, skips if `bump_type` is `no-bump` or `component` is `root`, derives/locates the component's `pyproject.toml` (`get_pyproject_path.sh`), and invokes `bump_component_version.sh` to perform the version bump and push a version tag.
  - **Outcome:** performs an end-to-end automated version bump; outputs `component=<name>` and `version=<version>` to stdout for logging purposes (workflows do not parse these). Exits `0` on success, `1` on failure (missing arguments, invalid bump type, missing pyproject.toml).
  - **Usage:** `job.sh <component_name> <bump_type>` (e.g., `job.sh core minor`)
  - **Note:** The component and bump type are passed as explicit arguments (not extracted internally), enabling the workflow to control the flow with separate extraction jobs.


## CICD Script Functional Tests

### Implementation Pattern

Unit-tests for the CI/CD scripts are implemented using the [Bats](https://github.com/bats-core/bats-core) framework.

They reside in the `.github/tests` directory. Their organization mirrors that of `.github/scripts`.

Their implementation typically adheres to the following pattern:

1. set up a fake environment with mocked dependencies,
2. run the script under consideration,
3. assert correctness,
4. clean up the test environment.

### Execution

To execute the tests, use the following command (from the monorepo root):

```bash
# Run all tests
bats -r .github/tests

# Run tests for a specific directory
bats -r .github/tests/linting
bats -r .github/tests/version_bump

# Run a specific test file
bats .github/tests/linting/test_lint_pr_title.bats
```

## Relevant Pages

For a specification of the project's **DevOps pipelines** please consult the relevant [docs](devops_processes.md).