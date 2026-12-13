"""Where the LOCAL-ONLY design data lives (test and validation harness only).

Some tests and validation scripts read design files that are not in the
repository (Zemax prescriptions, a design-study runner, review outputs).  They
find them through ONE environment variable, never through a path written in
the source and never by walking up from the checkout:

``LUMENAIRY_PRIVATE_DESIGNS``
    the folder that holds the data, in three sub-folders:

    ``designs``     the design files and the design-study runner;
    ``crosscheck``  files of the cross-check environment (third-party Zemax
                    examples);
    ``scratch``     outputs of one-off review runs.

Unset (or blank): every path built here lies under a folder that is never
created (``<tree>/.design-data-unset``), so each existence check is False and
the data-dependent checks skip, exactly as on a machine without the data.

Pure ``os`` only (no pytest, no lumenairy): the validation scripts import it as
well as the tests.  cp1252-safe ASCII only.
"""
from __future__ import annotations

import os

#: The environment variable that names the design-data folder.
DESIGN_DATA_ENV = 'LUMENAIRY_PRIVATE_DESIGNS'

#: The only sub-folders a path may start with.
SUBFOLDERS = ('designs', 'crosscheck', 'scratch')

#: The tree this file belongs to (``tests/support`` -> two folders up).
TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: Stand-in root while the variable is unset: inside the tree, never created.
UNSET_ROOT = os.path.join(TREE, '.design-data-unset')


def design_data_root():
    """The design-data folder named by ``LUMENAIRY_PRIVATE_DESIGNS`` (stripped),
    or None when the variable is unset or blank.  Data only: never a library
    location, and nothing is searched for."""
    return (os.environ.get(DESIGN_DATA_ENV) or '').strip() or None


def design_data_path(subfolder, *parts):
    """``<root>/<subfolder>/<parts...>``; ``subfolder`` must be one of
    :data:`SUBFOLDERS`.  With the variable unset the path lies under
    :data:`UNSET_ROOT`, so it never exists."""
    if subfolder not in SUBFOLDERS:
        raise ValueError(f'design-data sub-folder {subfolder!r} is not one of '
                         f'{SUBFOLDERS}')
    return os.path.join(design_data_root() or UNSET_ROOT, subfolder, *parts)
