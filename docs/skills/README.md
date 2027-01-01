# Skills

A skill is a page of steps that an AI program follows to do a recurring job in this repository. You can also follow it by hand.

| Skill | What it does | In Claude Code |
| --- | --- | --- |
| [Open a pull request](open-pull-request.md) | Checks the branch, writes the title and the description, and opens the pull request. | `/open-pull-request` |

## Adding a Skill

1. Write the steps in `docs/skills/<name>.md`. Rules that people follow too belong in the guidelines of the project, in `.github/docs/`. The skill links to them.
2. Add `.claude/skills/<name>/SKILL.md`, which makes the skill available in Claude Code. It holds the name, a description of when to use the skill, and a line that points to the page.
3. Add the page to the table above.

These pages are read in the repository. `mkdocs.yml` keeps the folder out of the documentation site.
