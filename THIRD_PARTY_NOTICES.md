# Third-party notices

This repository includes the third-party material listed below. Packages and models that are downloaded during setup are not included here and have their own licenses.

## Unsloth

- **Files:** `afterlife/src/afterlife/trainer/asft.py` and `afterlife/src/afterlife/trainer/asft_trainer.py`
- **Source:** https://github.com/unslothai/unsloth/pull/4239, commit `5dc8ee0b3597c5c78de66db132499b431a0aa8c2`
- **License:** Apache License 2.0. The full text is in [LICENSE](LICENSE).
- **Changes:** Both files were modified by Eigenform. See [afterlife/VENDORED.md](afterlife/VENDORED.md) and the notes in each file.

Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

## Assistant axis steering vector for Qwen2.5-7B-Instruct

- **File:** `modulo/vectors/Qwen_Qwen2.5-7B-Instruct/assistant_axis.pt`
- **Source:** https://huggingface.co/datasets/Butanium/qwen-2.5-7b-instruct-assistant-axis, revision `000264727b2a09c505a5645d7dde5d179ad1ea95`
- **Author:** Butanium, using the assistant axis method by Christina Lu (https://huggingface.co/datasets/lu-christina/assistant-axis-vectors)
- **License:** MIT, as declared on the source page. The source has no license file or copyright line, so the author is named here from the page.
- **Changes:** None

Copyright (c) Butanium

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## unsloth-zoo

- **File:** `afterlife/src/afterlife/trainer/dft_fused.py`
- **Source:** `compute_fused_ce_loss` and `unsloth_fused_ce_loss` in https://github.com/unslothai/unsloth-zoo/blob/main/unsloth_zoo/fused_losses/cross_entropy_loss.py
- **License:** GNU Affero General Public License, version 3 or later, as stated in the source file's header. The full text is in [afterlife/LICENSES/AGPL-3.0.txt](afterlife/LICENSES/AGPL-3.0.txt). The unsloth-zoo repository's own license file is LGPL-3.0; this repository follows the file header.
- **Changes:** `compute_fused_dft_loss` and parts of `unsloth_fused_dft_loss` are adapted from the source functions. Eigenform changed them to compute the DFT loss instead of cross-entropy, and added the faster path and the code that installs them into Unsloth.

This whole file is licensed under AGPL-3.0-or-later, not under the repository's Apache License 2.0. Anyone who shares Afterlife with this file included, or runs a modified version as a network service, should check the AGPL's terms.

Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
