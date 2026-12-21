"""PAC: the app for MASW profiles, its API and the jobs it runs."""

import os

# The device keras runs sigpipe's Silex model on (the petrophysical inversion): the CPU, PAC's
# choice, a person's own KERAS_TORCH_DEVICE kept. keras reads it once, at its first import: set
# here, before anything of PAC's imports it, in every way PAC runs (its API, the processes its
# jobs start, which inherit it, and its scripts).
os.environ.setdefault("KERAS_TORCH_DEVICE", "cpu")
