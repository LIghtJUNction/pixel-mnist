# Contributing to pixel-mnist

This project demonstrates model parameters stored in visible image/video pixels. Keep the first-version 3-bit byte-level encoding contract and the second-version CNN demonstration clearly separate.

## Reproduce locally

Use Python 3.11 or 3.12 and an isolated environment as described in README.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python test_ecc.py
```

Exercise the decoder with an original frame or the supplied example.svg in the browser. For an actual original video, use `python one.py demo.mp4` and `python verify.py demo.mp4 --all` with the real input path. The optional --test mode downloads MNIST; do not launch training or a network download solely for a formatting change. CNN implementation and its checks are under cnn/.

## Review evidence

Include the actual version, raw pixel dimensions, frame/index, expected CRC or tensor encoding, and decoded result. Cover valid, corrupted, cropped or compressed inputs when relevant; fail closed on invalid integrity checks. Keep checksum integrity distinct from provenance or accuracy. Report measured predictions/accuracy with dataset split and reproducible command; distinguish first and second model versions. Respect MNIST and third-party licenses, use synthetic tests where possible, and keep model caches and generated videos outside routine patches.


## Contribution workflow

Search existing issues and PRs, then submit a focused branch from the default branch. Use the account's shared issue and pull-request templates. Describe the intended change, a practical reproduction, actual checks and what remains unverified. Security-sensitive details should go through a private vulnerability-reporting channel if enabled or directly to a maintainer privately. Keep credentials, personal content and unrelated changes out of the patch.

Contributions must be yours to submit, compatible with the existing [MIT license](LICENSE), and preserve applicable notices. Human and AI-assisted changes use the same evidence and review standard.
