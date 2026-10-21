# Changes to the vendored TACO code

Upstream: see `UPSTREAM_COMMIT` (Apache-2.0, `LICENSE`). Two portability changes, both
in `compression/rule_cache.py` and marked `# ccbench:`; neither changes behaviour on
Linux, where TACO was developed:

1. `fcntl` is imported only where available. On Windows the cross-process file lock is
   skipped; the ccbench proxy is the only writer of a rule pool.
2. The atomic write of the rule pool uses `Path.replace` (`os.replace`) instead of
   `Path.rename`. Both replace the target atomically on POSIX; on Windows `rename`
   raised `FileExistsError` once the pool file existed, so rule updates were lost.
