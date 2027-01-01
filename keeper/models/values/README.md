# `keeper/models/values`

Swappable **Value Head** (`V`) plugins for **KEEPER**, loaded dynamically by `keeper.registry.build_value`.

## Contents

| File / Folder | What it holds |
| --- | --- |
| [base.py](base.py) | `torch`-free `BaseValueConfig` and runtime-checkable `ValueHead` protocol (`forward`, `score`, `loss`) |
| [vlm_value/](vlm_value/README.md) | Perceiver-style Value Tower reading `[H_vlm, K]` with 51-bin HL-Gauss loss and optional multi-tower conservative ensemble |
| [`__init__.py`](__init__.py) | Public re-exports (`BaseValueConfig`, `ValueHead`) |
