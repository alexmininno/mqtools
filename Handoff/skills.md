# New Skills and Scripts

**Date:** 2026-08-26
**Agent:** Antigravity

- **AST Code Refactoring Strategy:** When splitting monolithic files containing complex decorators (like `@numba.njit` with extensive typing), using an AST-based script (such as the one executed during this session) to programmatically segregate classes and functions by name into distinct modules is significantly safer and cleaner than regex or line-replacement.
- **Google Drive Lock Workarounds:** When running long-compute background scripts (e.g., test scripts generating large reports) inside a Google Drive synced directory on macOS, Google Drive may randomly lock the file and throw `TimeoutError: [Errno 60] Operation timed out`. Writing temporary files to `/tmp/` and performing a `diff` from there avoids failing tests unnecessarily.
- **Numba Threading Interaction:** When `numba.set_num_threads` is invoked, it works synchronously on top of `prange`. Moving Numba functions into separate files necessitates ensuring global namespace variables (like static dimensions or fallback functions) are explicitly visible to the JIT compiler inside the module they are evaluated in, as Numba will fail to look up dynamic proxies or nested localized imports.
- **Graceful Shutdown of ProcessPoolExecutor:** To prevent console hangs or detached rogue python processes when hitting Ctrl+C in a script heavily utilizing `ProcessPoolExecutor`, the best practice is to initialize workers ignoring SIGINT (`signal.signal(signal.SIGINT, signal.SIG_IGN)`) and catch `KeyboardInterrupt` in the parent process, where you run `executor.shutdown(wait=False, cancel_futures=True)` followed by forcefully terminating each worker process `for p in executor._processes.values(): p.terminate()`.
