# Open a Pull Request

Steps for an AI program that is asked to open a pull request in this repository, or to write the description of one.

The rules are not repeated here. Read both before you start:

- [Pull Requests](../../.github/docs/pull_requests.md): branches, titles, what belongs in each section, and the checks.
- [The template](../../.github/PULL_REQUEST_TEMPLATE.md): the sections themselves.

**You need** `git`, `uv` and the [GitHub CLI](https://cli.github.com/), signed in (`gh auth status`).

## Steps

### 1. Find the component and the target branch

Run `git status --short`, `git branch --show-current` and `git fetch origin`.

- Derive the component and the target branch from the branch name, by the table in [Branches](../../.github/docs/pull_requests.md#branches).
- If the current branch is `main`, a `dev` branch, or has a name that the table doesn't allow, create a branch with a proper name for the change.
- If the changes touch more than one component, stop and propose one pull request for each.
- If there are uncommitted changes, show them and ask whether they belong to the pull request.

### 2. Bring the branch up to date

```bash
git log --oneline --merges origin/<target>..HEAD   # has to be empty
git rebase origin/<target>
```

Rebase before the first push, so that no force push is needed. If the branch is already on GitHub and has fallen behind, ask before you force-push it, and use `--force-with-lease`. If a conflict has more than one sensible solution, stop and ask.

### 3. Run the checks, and keep the results

Run the commands in [Checks Before You Open It](../../.github/docs/pull_requests.md#checks-before-you-open-it) in the directory of each package that changes. Note the number of tests and the version of Python for the test report.

- **For a bug fix, run the added tests on the code without the fix**, in a separate worktree. Note which of them fail there and how. A test that fails only because a name doesn't exist there shows nothing about the bug. In that case reproduce the bug itself on the old code.
- If demos or examples in the documentation are affected, run them.
- If a check fails, report it and stop, unless you are asked to go on.

### 4. Write the title and the description

Read the commits and the whole diff with `git log origin/<target>..HEAD` and `git diff origin/<target>...HEAD`. Compare your text with the [examples](../../.github/docs/pull_request_examples.md) for its level of detail.

- Fill in the template. Keep the sections and their order, and remove the comments.
- Draw the diagram from the code as it is after the change.
- Write in the test report only what you ran in step 3, with its results. Name what you did not test.
- Into `main`, propose the bump type and give the reason in one line of your reply.
- Use simple, precise words. The reader doesn't know the conversation that led to the change.
- Leave out secrets, local paths and names of private projects: this repository is public.
- Add no signature, such as "Generated with ...", to the description or to commits.

Before you go on, check each statement of the text against the diff or a result. Correct or remove what you can't confirm.

If you were asked for the description only, return it and stop here.

### 5. Push and open

Save the description in a file outside the repository, then:

```bash
git push -u origin HEAD
gh pr create --base <target> --title "<title>" --body-file <file>
```

Add `--draft` if the work isn't finished. If the branch has an open pull request already, update that one with `gh pr edit`.

### 6. Wait for the checks and report

Run `gh pr checks <number> --watch`. Then report the address of the pull request, its title, its target branch and the state of its checks. If a check fails, read its log with `gh run view <run> --log-failed`, and say what is wrong and how to fix it.

If the branch changes after that, bring the description up to date with it.

## Limits

- Opening a pull request doesn't include merging it. Merge only when you are asked to, by the rules in [DevOps Processes](../../.github/docs/devops_processes.md#branch-hygiene-and-merge-cadence).
- Never push to `main` or to a `dev` branch.
- Never bypass a check or a branch rule.
