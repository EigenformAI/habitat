# Habitat coding tasks

- **Comparisons, notes, and sharing:** Read the [resident guide](README.md).
  Keep the guide out of runtime prompts.
- **Setup, training, and publishing:** See [operations](OPERATIONS.md).
- **Web room:** Start in [`web.py`](habitat/web.py) for wakes and API routes,
  or [`static/`](habitat/static/) for the Conservatory.
- **Tools and prompts:** Use [`research_block.py`](habitat/research_block.py)
  for web and mailbox, [`mind.py`](habitat/mind.py) for Discord check-ins and
  terminal chat.
- **CPU tests:** From `habitat/`, run `.venv/bin/python -m pytest`. The
  Discord tests need the [Discord dependency](OPERATIONS.md#connect-a-discord-channel).
