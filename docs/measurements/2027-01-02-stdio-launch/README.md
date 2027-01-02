# Isolate the stdio child from the project's settings file

Integrators can set the server's working directory when an unrelated project
`.env` prevents startup. In two fixed panels, both Morgan servers started in all
six cases per panel from a private empty directory and in four from the project.
See the [launch instructions](../../WIRING.md#choose-a-working-directory-for-stdio)
for how to preserve the intended data paths.

## What changed

Maintainers can trace the failure to the SDK's [FastMCP settings][settings].
Python MCP 1.30.0 attempts to decode a local file even when Morgan's settings
ignore it. The only intervention was a different absolute `cwd` on the
[child parameters][params]. Each project had no file, a UTF-8 decoy or a file
that failed UTF-8 decoding. The parent kept its working directory. Both arms
used the same interpreter, modules and absolute path conventions, with a fresh
private home and store for each case.

| Synthetic panel | Project directory | Private directory | Project file that prevented both starts |
| --- | ---: | ---: | --- |
| [Development](dev.json), ASCII path with spaces | 4/6 | 6/6 | Latin-1 |
| [Confirmation](confirm.json), non-ASCII path with spaces | 4/6 | 6/6 | UTF-16LE with a byte order mark |

A start required a real stdio handshake and enumeration of seven tools. Both
project failures per panel showed `UnicodeDecodeError` before initialization.
The child audit hook observed opens of the project file only when it existed
and the child started in that directory. No fixture file changed.

## What survived a restart

Reviewers can check each case's tool digest and reopen flag in the receipts.
Within each server, all successful sessions advertised identical definitions.
All five successful personal cases per panel stored distinct notes in two
projects and reopened the intended database in a second process. Each project
returned its own note and reported the other ID missing. No decoy database
appeared. The team adapter listed tools with a temporary synthetic credential.
It made no team request. No outbound connection attempt was observed.

## Reproduce and interpret

Independent operators can run the [protocol](protocol.md) with the frozen
[driver](probe.py.txt) on Morgan [`d046439e`][base]. The [design][design]
and [driver revision][driver] preceded the measurements. Both operators used
the same WSL2 host on separate logical CPUs, 5 and 8. Each result below was
byte-identical across operators. Use LF checkouts and compare each output
with its corresponding file here.

| Panel | SHA-256 of the aggregate JSON including the final newline |
| --- | --- |
| Development | `0f533fd9e15847bf82911f4a7d20c579e524206e04f1b7f79b8ff597831c12b0` |
| Confirmation | `a730826bd98c6c1b3d8f8c3a6845aaf647fe1dcc4aaebf236f3563f44a93bec2` |

**Accept the launch guidance** for clients that control the child directory.
The full set of fixed cases passed. Counts describe these fixtures and do
not estimate failure rates in user projects. Changing the server's process
directory or patching the SDK would affect other callers. Neither change was
needed. An invalid per-user config file can still prevent startup. Clients
without a child directory setting, other SDK versions, HTTP, team service
access and production environments remain untested.

[settings]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/fastmcp/server.py#L78-L102
[params]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/client/stdio/__init__.py#L75-L121
[base]: https://github.com/lazarevtill/Morgan/commit/d046439ec52519357627ae08ec51989b933b0056
[design]: https://github.com/lazarevtill/Morgan/commit/891a989bc68baa8874c35ea8d424438f672ff0b0
[driver]: https://github.com/lazarevtill/Morgan/commit/6c19518b5af99877a58c0c902d65ab3d3b643b47
