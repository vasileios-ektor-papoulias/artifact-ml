+++
title = "Each toolkit of artifact-torch has the same parts"
kind = "require"
area = "torch-toolkits"
paths = ["__init__.py", "_model.py", "_routine.py", "_experiment.py"]
+++

The toolkit of `artifact-torch` has the name of the one in `artifact-core` that it builds on.
`_model.py` holds the model interface that users implement, `_routine.py` the routine that
validates such a model during training, and `_experiment.py` the experiment that ties both to a
trainer. The toolkit itself exports them, together with the types, the spec and the plan that
they need, so users import from one place.
