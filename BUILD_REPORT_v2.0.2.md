# AIR Suite v2.0.2 — Repair and validation

This release repairs the user-provided v2.0.2 source archive and preserves its
network, loss and generator plug-ins, checkpoints, preview images, icons and
existing image-file references.

## Source repair

- Resolved **226 Git conflict blocks across 54 files**, using the v2.0.1
  implementation where merge alternatives conflicted.
- Corrected manually interleaved Trainer Settings and Inference Settings
  code and the Inference default-configuration constructor.
- Removed a duplicated Matplotlib `apply_theme()` method while retaining
  metric-history resizing and light/dark figure backgrounds.
- Standardized application metadata in **`air_core/version.py`**. Update its
  version, author and institution fields for all three Python applications.
- Simplified Trainer and Inference GUI header text, unified light appearance,
  and propagated launcher theme preferences at application start.
- Trainer Settings now saves, applies and closes using a single Save button.
- Extended the imprint with an explicit AI-assistance disclosure.

## Testing performed

- Python 3.9 AST grammar check and Python 3.13.5 source compilation.
- CPU integration for the Trainer, multi-loss training and Inference.
- Tkinter GUI smoke/workflow checks on Linux using Xvfb.
- Configuration, plugin, control and batch-probe tests.
- Indexed documentation/link checks (483 trainer parameters and 38 HTML pages).
- Compared all original images with the unpacked files (97 identical).
- CLI help and Trainer plugin discovery.

See `VALIDATION_v2.0.2.json` for the individual test names.

## Remaining target-system checks

Real CUDA/multi-GPU operation, native Windows multiprocessing, a Python 3.9
runtime and long-duration inference on very large TIFF collections **were not
executed here**. Run the included hardware tests on the deployment workstation
before replacing a stable production release.

## Packaging

The supplied `.git` database is omitted intentionally. All other user
project files, including training-run examples and graphical assets, are
preserved. To update the existing GitHub checkout, copy the source files into
that working tree rather than treating this ZIP as a new Git repository.
