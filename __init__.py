"""Session Summary: a summary of the chat you are in, in a pane beside the files.

The plugin's whole surface is ``dashboard/plugin_api.py``: it reads this node's
own transcript store, folds a chat into bounded turns, asks a model for one
structured answer and stores it beside the chat's fingerprint, so the pane can
say how current it is without a second route. There is no agent-side tool, no
hook and no middleware, so this module is a marker nothing else imports.

The desktop half lives in ``desktop-plugins/session-summary/plugin.js``.
"""

__all__: list[str] = []
