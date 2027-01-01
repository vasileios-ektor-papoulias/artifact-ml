+++
title = "Other packages, demos and users import public names; a package imports its own internals"
kind = "command"
command = "python .hstack/checks/public_names.py imports"
+++

`artifact-experiment` and `artifact-torch` import from the public packages of the ones they
build on, as users do (`from artifact_core.spi.artifact import Artifact`). The demos do the
same, in scripts, notebooks and READMEs: a reader copies what they see there. Where a public
name is missing, it is exported in the package that has it.

Inside a package, a module imports a name from the module that defines it and not through a
public package. Public packages can then be rearranged without touching internal code, and no
import goes round in a circle.

Tests may import internal modules. The command reads import lines, not names that are put
together at run time.
