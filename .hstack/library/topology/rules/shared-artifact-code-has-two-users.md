+++
title = "Code behind the artifacts of artifact-core belongs to one toolkit, or is shared by two or more"
kind = "command"
command = "python .hstack/checks/artifact_code.py"
+++

`artifact_core/_libs/artifacts/` holds the calculators and plotters behind the artifacts. It has a
folder for each toolkit, named like the toolkit, and a folder `shared/`.

- `_libs/artifacts/<toolkit>/` is used by that toolkit alone.
- `_libs/artifacts/shared/` has one folder for each subject. Two or more toolkits use it, and it
  imports from no toolkit's folder.
- Code moves into `shared/` when a second toolkit needs it, not in advance.

A change to a toolkit's folder can then affect that toolkit only, and a look at `shared/` shows
what affects several.

The command reads the import lines. It refuses a toolkit that imports from the folder of another,
a shared folder that imports from a toolkit's, and a shared folder that fewer than two toolkits
use. A toolkit also uses a shared folder when it reaches it through another shared folder.
