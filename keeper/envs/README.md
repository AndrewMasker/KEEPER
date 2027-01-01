# `keeper/envs`

Simulator-agnostic manipulation environment protocol and lazy-imported simulator wrappers (isolated so offline CPU tests never touch MuJoCo or OpenGL).

## Contents

| File | What it holds |
| --- | --- |
| [base.py](base.py) | `torch`-free `ManipEnv` protocol (`reset`, `step`, `check_success`, `close`) |
| [libero.py](libero.py) | Lazy-imported LIBERO MuJoCo `OffScreenRenderEnv` wrapper (`LiberoEnv`, `list_libero_tasks`, `make_env`) |
| [`__init__.py`](__init__.py) | Public export (`ManipEnv`) |
