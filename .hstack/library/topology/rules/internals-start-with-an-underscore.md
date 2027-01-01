+++
title = "Code lives in internal modules, marked by an underscore"
kind = "command"
command = "python .hstack/checks/public_names.py packages"
+++

Every class and function is defined in an internal module: its own name, or that of a folder
above it, starts with an underscore (`table_comparison/_engine/engine.py`,
`table_comparison/_resources.py`). Internal code may be moved, split and renamed freely, since
no user imports it by its path. The `__init__.py` of an internal package is empty.

A package with no underscore in its path is public. It holds an `__init__.py`, the folders
below it, and no other module. Its `__init__.py` imports names from internal modules and lists
them in `__all__`. It defines nothing that users see; a helper of its own, such as the one that
loads the artifacts of a toolkit, starts with an underscore.

**So where a name is defined and where users import it are two separate choices.** A name is
made public, or offered in a second place, by a line in an `__init__.py`. Removing or moving
such a line changes the public interface, even if no class changes.

The command checks the files and their exports. It does not see whether a name ought to be
public.
