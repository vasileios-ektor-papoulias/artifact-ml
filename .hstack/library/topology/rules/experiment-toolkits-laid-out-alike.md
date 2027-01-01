+++
title = "Each toolkit of artifact-experiment has the same parts"
kind = "require"
area = "experiment-toolkits"
paths = ["__init__.py", "spi/__init__.py", "_plan.py", "_callback_factory.py", "_callback_resources.py"]
+++

The toolkit of `artifact-experiment` has the name of the one in `artifact-core` that it builds
on. `_plan.py` holds the plan that users subclass, `_callback_factory.py` makes the callbacks of
its artifacts, and `_callback_resources.py` holds what a callback is given. The toolkit itself
exports the plan, together with the types and the spec that a plan needs, so users import from
one place. `spi` exports what is needed to write callbacks.
