# Security policy

Use the latest published version once available. Development builds receive best-effort fixes. No support window or response deadline is promised.

## Reporting a vulnerability

Use the repository Security tab and **Report a vulnerability** if enabled. If unavailable, ask the repository owner for a private contact method in a public issue without technical details. Do not post secrets, private reports, model weights or exploit details. Include the affected version, impact, environment and a minimal synthetic reproduction privately.

## Trust boundaries

Python imports, model constructors, hooks and loss functions execute with the user's permissions. The subprocess timeout and model copy do not provide sandboxing. Inspect trusted code only. Keep the live server on loopback. Use the optional notebook proxy only behind authenticated access, on trusted hosts, over HTTPS for remote sessions.

Reports may expose file paths, module names, messages and scalar loss values. Generated HTML contains executable JavaScript. Prefer JSON from trusted sources, clear private notebook outputs and delete snapshots when no longer needed.
