# Can a caller isolate the stdio launch directory?

MCP integrators can use this comparison to decide whether to set the child working
directory when a project contains an unrelated settings file. Morgan reads its own
configuration, but [FastMCP 1.30.0][settings] also attempts to decode `./.env`.
The [stdio SDK][stdio] lets the caller choose the child's directory. Compare those
directories without changing either server, the parent directory or the SDK.
Use Morgan `d046439ec52519357627ae08ec51989b933b0056`.

## Workload and gates

Reviewers should require all cases to behave as specified, since each represents a
different supported entrypoint, file class or launch mode. The reader simulates
launch from the project by passing its absolute directory as `cwd` for A. For B
the caller supplies an empty private directory instead. The Python executable,
import path, private home, config, data and snapshot paths are absolute in both arms.
Use fresh directories per case, including isolated per-user config and data roots.

| Panel | Project path type | No file | Valid decoy | Invalid UTF-8 |
| --- | --- | --- | --- | --- |
| Development | ASCII with spaces | Empty directory | UTF-8 | Latin-1 with an accented letter |
| Confirmation | Non-ASCII with spaces | Empty directory | UTF-8 with non-ASCII text | UTF-16LE with a byte order mark |

Cross these three file cases with both launch modes and two servers per panel.
Use real SDK initialization and tool listing on stdio. Require all seven expected
tools and an identical digest of the full advertised tool definitions per server
across all successful connections. Use a process-local random synthetic token for
the team adapter. Call no team tool and start no service. On the personal server,
store one synthetic note in each of two projects with embeddings disabled. Disconnect
and open another process to verify exact content and refusal of the other project's
ID in each evidence response. Require the intended database and no decoy database.

An audit hook in each instrumented child records attempts to open its local
`.env` and refuses outbound socket connections. Both servers must succeed for
the clean and valid cases in both modes. For each invalid case, require an A
initialization failure with the SDK's Unicode decoding diagnostic and successful
B initialization, listing and applicable personal checks. Require local file opens
only in A when the file exists. No settings file may change. Reject any unexpected
failure, protocol difference, missing evidence, cross-project result or decoy write.
Any rejected case stops advancement. Retain failures without publishing raw logs.
A result for team startup cannot establish team read access or service connectivity.

## Reproduction

Independent operators should run the same LF [driver](probe.py.txt) from a clean
Linux checkout on WSL2. Use CPython 3.12.3, mcp 1.30.0, pydantic-settings 2.16.4
and python-dotenv 1.2.5. Set `driver` to its absolute path and `out` to a new private
directory outside the checkout. Use one CPU on a Ryzen AI Max+ 395, 650 MiB RAM,
80 MiB scratch and 180 seconds per panel. Use CPU 5 for the first operator and a
different CPU for independent validation. Require byte-identical aggregate receipts.
Keep confirmation sealed until both development runs pass. This is a fixed-case
functional comparison. Timing, retrieval quality, HTTP and other SDKs are excluded.

```bash
set -eu
umask 077
export HOME="$out" USERPROFILE="$out" TMPDIR="$out/tmp"
export XDG_CONFIG_HOME="$out/config" XDG_DATA_HOME="$out/share"
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
export PYTHONPATH="$PWD" PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c "$cpu" timeout 180 python -B -P "$driver" "$panel" > "$out/$panel.json"
```

[settings]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/server/fastmcp/server.py#L78-L102
[stdio]: https://github.com/modelcontextprotocol/python-sdk/blob/v1.30.0/src/mcp/client/stdio/__init__.py#L75-L121
