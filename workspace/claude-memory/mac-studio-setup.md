---
name: mac-studio-setup
description: "Mac Studio (M4 Max) quirks: SDKROOT linker workaround, actual repo paths, GGUFs fetched manually"
metadata:
  type: reference
---

Setup on the Mac Studio (2026-10-12). Workspace root is ~/code/lattice (same dir as ~/code/Lattice on case-insensitive APFS);
repos are ~/code/lattice/lattice and ~/code/lattice/gemma-e4b-lattice-finetune (NO trailing dash, unlike README paths).
- Command Line Tools' default MacOSX.sdk -> MacOSX27.0.sdk has malformed .tbd files: every Rust link and node-gyp build fails.
  Workaround per command: `export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk` and
  `PATH=/opt/homebrew/bin:$HOME/.cargo/bin:$PATH` (cargo isn't on the default PATH in the tool shell).
- With that, bootstrap_workspace.sh completes and `cargo xtask ci` passes all 7 steps on feat/in-app-assistant (a24bbe3).
- Claude-in-Chrome tools were not available in the session, so the two GGUFs (Drive gguf/) must be placed by the user in
  ~/data/lattice-train/gguf/.
- Rust, gh, npm were installed on the user's OK (rustup default profile + brew gh/node).

Related: [[lattice-assistant-progress]]
