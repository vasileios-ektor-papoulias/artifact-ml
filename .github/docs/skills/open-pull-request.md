# Open a Pull Request

<p align="center">
  <img src="../../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

Instructions for an AI program that is asked to open a pull request in this repository, or to write the description of one. The rules for branches, titles and descriptions are in [Pull Requests](../pull_requests.md). Read that page first.

**You need** `git`, `uv` and the [GitHub CLI](https://cli.github.com/), signed in (`gh auth status`).

## Steps

### 1. Find the component and the target branch

Run `git status --short` and `git branch --show-current`, then fetch with `git fetch origin`.

- Derive the component and the target branch from the branch name, with the table in [Branches](../pull_requests.md#branches).
- If the current branch is `main`, a `dev` branch, or has a name that the table doesn't allow, create a branch with a proper name for the change.
- If the changes touch more than one component, stop and propose one pull request for each component.
- If there are uncommitted changes, show them and ask whether they belong to the pull request. Commit only what does.

### 2. Bring the branch up to date

```bash
git log --oneline --merges origin/<target>..HEAD   # has to be empty
git rebase origin/<target>
```

Rebase before the first push, so that no force push is needed. If the branch is already on GitHub and has fallen behind, ask before you force-push it, and use `--force-with-lease`. If the rebase meets a conflict that has more than one sensible solution, stop and ask.

### 3. Run the checks

For a package, run the commands in [Checks Before You Open It](../pull_requests.md#checks-before-you-open-it) in its directory. For `root`, run the tests in `.github/tests` if a script or a workflow changed.

If a check fails, report it and stop. Don't open a pull request that you know to be red, unless you are asked to.

### 4. Write the title and the description

Read the commits and the whole diff:

```bash
git log origin/<target>..HEAD
git diff origin/<target>...HEAD
```

- Write the title by the rules in [Title](../pull_requests.md#title). Into `main`, propose the bump type and give the reason in one line.
- Fill in `.github/PULL_REQUEST_TEMPLATE.md` from the diff. Keep the sections and their order, and remove the comments.
- Tick only the checks that you ran and that passed. For the others, say why they were left out.
- Write for a reader who doesn't know the conversation that led to the change. Use simple, precise words.
- State under **Risks** every change that a user of the package can notice.
- Leave out secrets, local paths and names of private projects: this repository is public.

If you were asked for the description only, return it and stop here.

### 5. Push and open

Save the description in a file outside the repository, then:

```bash
git push -u origin HEAD
gh pr create --base <target> --title "<title>" --body-file <file>
```

Add `--draft` if the work isn't finished. If the branch has an open pull request already, update that one with `gh pr edit`.

### 6. Wait for the checks and report

```bash
gh pr checks <number> --watch
```

Report the address of the pull request, its title, its target branch and the state of its checks. If a check fails, read its log with `gh run view <run> --log-failed`, and say what is wrong and how to fix it.

## Rules

- Opening a pull request doesn't include merging it. Merge only when you are asked to.
- Never push to `main` or to a `dev` branch.
- Never bypass a check or a branch rule.
- When you are asked to merge into `main`, use a merge commit: `gh pr merge <number> --merge`. Before the next merge, wait until the `CI_PUSH[MAIN]` and `SYNC[DEV_BRANCHES]` workflows have finished, because a second merge cancels the run of the first.
