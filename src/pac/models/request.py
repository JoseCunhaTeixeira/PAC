"""The base of PAC's request bodies."""

from sigpipe.objects.model import Model


class Request(Model):
    """The base of PAC's request bodies: sigpipe's Model, a field they do not know refused (a 422
    naming it), as sigpipe's objects refuse theirs, never dropped by a form of an older PAC."""
