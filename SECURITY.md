# Security Policy

## Supported Versions

Jynuu is at `0.1.x` and ships from this repository's `main` branch. Security
fixes are made on `main`; older builds are not maintained separately.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

---

## Reporting a Vulnerability

If you discover a security vulnerability in Jynuu, please report it responsibly:

- **Send your report to:** hussainnazary475@gmail.com
- **Expected response time:** within 3 business days we will acknowledge your
  report.
- **Process:**
  - We will assess and validate the vulnerability.
  - If confirmed, a fix will be prioritized and released as soon as possible.
  - We will keep you updated on the progress until the issue is resolved.
- **Public disclosure:** we ask reporters to keep the vulnerability
  confidential until a fix is released.

Thank you for helping us keep Jynuu safe.

---

## Scope notes

Jynuu is local-first: the server binds `127.0.0.1` by default, the model runs
as a local child process, and the agent's file tools resolve every path against
the workspace root. The parts most worth a careful read in a report are:

- path resolution and the sandbox (`crates/jynuu-agent/src/tools/sandbox.rs`);
- the approval gate and `full_access` (`crates/jynuu-agent/src/lib.rs`,
  `crates/jynuu-api/src/ws.rs`);
- workspace memory extraction, which excludes secret-bearing names and
  private-key bodies (`crates/jynuu-agent/src/workspace_memory/extract.rs`);
- feedback submission, which can post to GitHub when `JYNUU_FEEDBACK_TOKEN` is
  set (`crates/jynuu-api/src/feedback.rs`).

## Additional Resources

- [GitHub Security Best Practices](https://docs.github.com/en/code-security)
- [Responsible Disclosure Guidelines](https://www.mozilla.org/en-US/security/bug-bounty/)
