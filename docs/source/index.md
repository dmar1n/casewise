# casewise

**casewise** restores the correct casing of text, for any language that separates words and has upper and lower case.

| Before | After |
|---|---|
| `WE LIVE IN NEW YORK` | `we live in New York` |
| `we need new information` | `we need new information` |
| `she met angela merkel at nasa` | `she met Angela Merkel at NASA` |

You train a model on correctly cased text. The model learns how words are written next to each other, so it can tell *New York* from *new information*.

```{toctree}
:maxdepth: 2

getting-started
usage
settings
command-line
api
troubleshooting
```

The [source code, changelog and benchmarks](https://github.com/dmar1n/casewise) are on GitHub.
