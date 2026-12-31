# IDU-2d attribution

The files in this directory are adapted from [insjhx/IDU-2d](https://github.com/insjhx/IDU-2d)
(commit `9d9faa2`).

- Upstream license: GNU AGPL-3.0 (see `LICENSE` in this directory).
- The 2D game is embedded in the 3D sandbox: this version does not create its own
  window or main loop. It exposes `screen` and `next(events, mouse_pos)` and uses the
  host application's Pygame display.
- Changes include package-relative imports, asset paths resolved from this directory,
  mouse events mapped to the 2D screen coordinates, Chatbox mouse polling replaced
  with that mapped position, and a bundled-font fallback.

The upstream repository is the source of the 2D sandbox design, game logic and art.
