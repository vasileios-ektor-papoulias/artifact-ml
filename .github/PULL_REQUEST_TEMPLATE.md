<!--
Title
  Into dev-<component>: a plain sentence, e.g. "Keep the best model of a run".
  Into main: <bump type>(<scope>): <summary>, e.g. "patch(core): draw precision at its own threshold".
  The bump types are patch, minor, major and no-bump.

Write for a reader who knows the package but not your change. Fill in every section, and remove
only the sections marked "remove if empty". Guidelines and examples:
https://artifact-ml.readthedocs.io/en/latest/Development/pull_requests
-->

## Description

<!-- One short paragraph: what does this pull request deliver, and for whom? -->

## Changes

<!-- "Added / Fixed / Changed ... with:", then one bullet for each change, with the class, method or
     page that it concerns. For bug fixes a table: what a user sees, the cause, the behaviour after
     the fix. -->

-

## Reason

<!-- The problem that it solves or the use that it allows, with an example or a number if you have one. -->

## Solution

<!-- How it works: the idea, the classes that carry it and what each does, and the decisions that a
     reader of the diff would ask about, with the alternative that you turned down.
     Draw how the parts work together, or how the data flows. If there is nothing to draw,
     replace the diagram by one line that says so. -->

```mermaid
graph LR
    Caller --> ChangedPart
    ChangedPart --> Result
```

## Affected areas

<!-- The component (root, core, experiment or torch), the parts of it that change and how,
     and what stays as it is although a reader may expect otherwise. -->

## Risks

<!-- Every change in behaviour that a user can notice, as before and after. Then the parts that deserve
     a closer look, and what you are less sure of. Write "None" and the reason if there is nothing. -->

## Test report

<!-- What you did and what came out, in your own words. CI already shows that the checks pass.
     - What ran: the suites, with the number of tests and the Python version.
     - What the added tests prove. For a bug fix: do they fail without the fix?
     - What you tried by hand, with input and result.
     - What you did not test, and why. -->

## Linked issues

<!-- "Closes #12" for an issue that this pull request completes, "Part of #12" otherwise. Remove if empty. -->

## Supporting documentation

<!-- Pages that this pull request adds or changes, and sources that it rests on. Remove if empty. -->

## Screenshots

<!-- Plots or output that show the change, each with a line of description. Remove if empty. -->
