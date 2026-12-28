This package contains DiffOrb's optional data manager, data manifest, and
DiffOrb-maintained data files.

External runtime data files are installed into DiffOrb's platform data
directory that is depended on your computer os, not tracked in the public source repository. Installed files take
precedence over bundled package data. Run `python -m difforb.data dir` to show
the active data directory.
