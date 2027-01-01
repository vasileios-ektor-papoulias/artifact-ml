# Skills

<p align="center">
  <img src="../assets/artifact_ml_logo.svg" width="200" alt="Artifact-ML Logo">
</p>

A skill is a page of instructions that an AI program follows to do a recurring job in this repository. You can also follow it by hand.

| Skill | What it does | In Claude Code |
| --- | --- | --- |
| [Open a Pull Request](open-pull-request.md) | Checks the branch, writes the title and the description, and opens the pull request. | `/open-pull-request` |

## Adding a Skill

1. Write the instructions in `.github/docs/skills/<name>.md`.
2. Add `.claude/skills/<name>/SKILL.md`, which makes the skill available in Claude Code. It holds the name, a description of when to use the skill, and a line that points to the page.
3. Add the page to the table above and to `.github/mkdocs.yml`.

The instructions live in one place, so every AI program reads the same text.
