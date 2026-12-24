# Security policy

Only the latest release receives security fixes.

Please do not report a vulnerability in a public issue. Use [private vulnerability reporting](https://github.com/dmar1n/casewise/security/advisories/new) on GitHub instead, and describe how to reproduce the problem and what an attacker could do with it.

Loading a model is meant to be safe even if the model comes from someone else: the format contains only plain data and never runs code. A model that breaks this promise is a vulnerability. Settings files for logging are different. Python's logging format can run code, so only use files you trust.
