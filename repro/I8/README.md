# I8: TypeDB HTTP API connections under load (TIME_WAIT, idle keep-alive, lost commit responses)

A client that opens a new connection per request (Python `urllib`, which sends `Connection: close`) makes the
TypeDB HTTP server close every connection, leaving one TIME_WAIT socket per request (about 13,500 in 15 s at 32
clients, almost all held by the server), while a keep-alive pool leaves none and is 1.3 to 1.5 times faster; the
server never closes an idle keep-alive connection (none closed after 91 s, or after 331 s on the alpha) and its
headers say nothing about keep-alive, so `RemoteDisconnected` comes only from a server stop or restart. Separately,
when the client times out on a commit, the commit may or may not have happened, and retrying it returns the same
`TSV12` 404 after a success as after a failure.

## Builds tested

| build | `/v1/version` | HTTP stack (Cargo.lock) |
|---|---|---|
| ALPHA: vector branch `ecb0ed89` (typedb/typedb#8014), `--development-mode.enabled=true --experimental-vector-search-enabled=true` | `{"distribution":"TypeDB CE","version":"3.14.1"}` | axum 0.7.9, axum-server 0.7.3, hyper 1.11.0, hyper-util 0.1.21 |
| RELEASE: 3.14.1 linux-arm64, `--development-mode.enabled=true` | `{"distribution":"TypeDB CE","version":"3.14.1"}` | the same versions; `serve_http` in `server/lib.rs` is identical |

Both builds also answer HTTP/2 over plain TCP when the client starts with HTTP/2 directly (`curl
--http2-prior-knowledge` gets `HTTP/2 200` on the HTTP port).

## Minimal steps

```
bash repro/I8/run.sh alpha      # or: release. About 100 s; starts and stops the server through server.ctl
```

`run.sh` runs `probe.py` (standard library plus `tam/typedb.py`). The probe does the following:

- **Schema:** `define attribute n, value integer; entity item, owns n;`
- **Data:** no seed data. The load writes single rows.
- **(a) Load:** 32 threads for 15 s. Half send `insert $x isa item, has n <random>;` (one-shot `POST /v1/query`
  with commit) and half send `match $x isa item, has n 7; limit 1;`. The load runs through `tam/typedb.py`, first
  with `pooled=True` and then with `pooled=False` (urllib, the original client). TIME_WAIT sockets are counted from
  `/proc/net/tcp{,6}` for sockets that have the server's HTTP port at either end, split by the side that holds them.
- **(b) Idle connections:** four keep-alive `http.client` connections each send one `GET /v1/version` and then stay
  idle for 3, 31, 61 and 91 s. They are checked every 0.25 s for a FIN or RST from the server, then reused for a
  second request.
- **(c) Headers:** a raw `GET /v1/version` is sent four ways: plain HTTP/1.1, HTTP/1.1 with `Connection: close`,
  plain HTTP/1.0, and HTTP/1.0 with `Connection: keep-alive`.
- **(d) Lost commit:**
  - (d1) Insert 2,000 rows in an explicit transaction, then send `POST /v1/transactions/{id}/commit` with a 2 ms
    client timeout.
  - (d2) Send the same insert as a one-shot `POST /v1/query` with `"commit": true` and a 5 ms client timeout.
  - (d3) Make a commit that really fails: `insert $x isa item, has n 1, has n 2;` breaks the default `@card(0..1)`
    on `owns`.

  After each case the probe counts the rows that were written, then retries the commit.
- **(e) Server stop:** one idle keep-alive connection is held, both raw and through the pooled client, while
  `server.ctl stop` runs.

## Expected vs actual (final runs, 2026-11-02, shared 10-core host)

The figures are per run. Request rates vary with the load from other jobs on the host, so compare modes within a
run, not between builds.

**(a) TIME_WAIT, 32 clients, 15 s per mode.** Without keep-alive, every request leaves one socket in TIME_WAIT,
held by the server: urllib sends `Connection: close`, so the server is the side that closes. With a pool there is no
build-up.

| build | mode | requests | req/s | TIME_WAIT before -> after | new per s | held by server / client |
|---|---|---|---|---|---|---|
| RELEASE | no keep-alive (urllib) | 40,259 | 2,601 | 42 -> 13,491 | 869 | 13,485 / 6 |
| RELEASE | keep-alive pool | 52,592 | 3,467 | 8 -> 9 | 0 | 4 / 5 |
| ALPHA | no keep-alive (urllib) | 41,356 | 2,695 | 42 -> 13,598 | 884 | 13,594 / 4 |
| ALPHA | keep-alive pool | 59,175 | 3,910 | 8 -> 9 | 0 | 4 / 5 |

Notes on the table:

- No run had any errors.
- Linux holds a socket in TIME_WAIT for 60 s, so this load would level off at about 52,000 sockets. The original
  report of 4,700 to 11,000 at 350 to 470 per second is the same behaviour at a lower request rate.
- An earlier release run at 800 req/s left +8,675 (555/s), of which the client held 417. Which side holds the socket
  depends on a race when both sides close.
- The pool kept at most 37 server connections open: 32 pooled, 4 idle probes and 1 setup client.

**(b) Idle keep-alive (identical on both builds).**

- Expected: the server closes an idle connection after a set time (Node closes after 5 s, nginx after 75 s), or
  says so in a header.
- Actual: no connection was closed while idle, and every reuse got `HTTP 200 on the same connection` after 3, 31,
  61 and 91 s.
- A manual run on the alpha got the same result after 331 s idle:
  `after 331 s idle: server close=None, reuse HTTP 200 same_conn=True`.
- The server-side socket has no TCP keepalive: its `/proc/net/tcp` timer field reads `00:00000000`.
- The only time the server closed an idle connection was (e) at shutdown. It sent a bare FIN with no response.
  Reusing the connection then gives `RemoteDisconnected: Remote end closed connection without response`, and the
  pooled client reports `ServerDied: GET /v1/version failed and http://127.0.0.1:40080/health does not answer:
  ConnectionRefusedError(111, 'Connection refused')`.

**(c) Headers (identical on both builds).** No response carries a `Keep-Alive` header. A plain HTTP/1.1 response
carries no `Connection` header either:

```
HTTP/1.1 200 OK
content-type: application/json
vary: origin, access-control-request-method, access-control-request-headers
access-control-allow-origin: *
access-control-expose-headers: *
content-length: 47
date: Mon, 02 Nov 2026 09:49:02 GMT
```

The server sends `connection: close` only when the client asked for it, and then closes. It sends
`connection: keep-alive` only when an HTTP/1.0 client asked for keep-alive. A plain HTTP/1.0 request is closed after
the response.

**(d) Lost commit response (identical on both builds).**

| case | what the client saw | rows committed | retrying the commit |
|---|---|---|---|
| d1 `POST /v1/transactions/{id}/commit`, 2 ms client timeout | `TimeoutError: timed out` | 2000/2000 | `HTTP 404 TSV12: [TSV12] Operation failed: no open transaction. [HSR16] Transaction error.` |
| d2 `POST /v1/query` `commit: true`, 5 ms client timeout | `TimeoutError: timed out` | 0/2000 | not possible: no transaction id is returned |
| d3 commit that fails (`@card`) | `HTTP 400 CNT5` (full message below) | 0/1 | `HTTP 404 TSV12: [TSV12] Operation failed: no open transaction. [HSR16] Transaction error.` |

The full d3 message, from the alpha (the IID varies, and the release prints the same text):
`[CNT5] Constraint '@card(0..1)' has been violated: found 2 instances.\n[DVL10] Instance [1E00 0000 0000 0000 000C EB]
of type 'item' has an attribute ownership constraint violation for attribute ownership of type 'n'.\n[COW5] Concept
write failed due to a data validation error.\n[DCT3] Data commit error.\n[SRV19] Data commit failed.\n[TSV5] Data
transaction commit failed.\n[HSR16] Transaction error.`

The client sees the same timeout in d1 and d2, but the outcomes are opposite. A retried commit returns the same
`TSV12` 404 after a success (d1) as after a failure (d3).

In a manual sweep of the one-shot endpoint, 4,000-row inserts with client timeouts of 5 to 600 ms all committed
nothing. One timeout, set at 95% of the measured time, came back as HTTP 200 because the server answered in time.
The window in which a one-shot write commits after the client has given up is the commit phase, about 5% of the
request, and is timing-dependent.

## Reproduces?

- **ALPHA:** yes. TIME_WAIT (a) and the lost-commit ambiguity (d) reproduce. The idle close in (b) does not: the
  server has no idle timeout. Output: `I8 REPRODUCED`.
- **RELEASE 3.14.1:** yes, with the same results. Output: `I8 REPRODUCED`.

## Verdict

**(a) TIME_WAIT is by design, and the client's responsibility.** The server supports HTTP/1.1 persistent
connections and keeps them open by default; it also accepts HTTP/2 when the client opens with it. The build-up came
from the client asking the server to close after every request.

- The vector branch serves HTTP through `axum_server::bind(address).handle(..).serve(router_service)` with default
  settings (`server/lib.rs:383-417`, line 415; identical in 3.14.1).
- axum-server 0.7.3 builds a default `hyper_util` auto builder (`src/server.rs:65-75`), and hyper 1.11 keeps
  connections alive by default (`src/server/conn/http1.rs:246`).
- hyper answers `Connection: close` with `connection: close` and closes (`src/proto/h1/conn.rs:682-695`). The side
  that closes first holds the TIME_WAIT, so here it lands on the TypeDB host.

Worth a line in the HTTP API docs: "use persistent connections; a new connection per request leaves a TIME_WAIT
socket per request on the server".

**(b) The server never closes idle connections. This is not a bug, but it is server behaviour worth changing and
documenting.**

- Nothing in the stack sets an idle timeout.
- hyper's default 30 s header-read timeout (`http1.rs:250`) is silently dropped because axum-server sets no timer.
  The code is `src/common/time.rs:70-78`: "timeout `header_read_timeout` has default, but no timer set".
- Accepted sockets have no TCP keepalive.

As a result:

- Idle connections live until the client closes them.
- Connections from clients that vanished, or that send a partial header and stop, are never reclaimed.
- Clients have nothing to plan around: no limit is documented or sent in a header.

The `RemoteDisconnected` seen in this project therefore comes from server stops and restarts, which the soak
exercises, not from an idle timeout. The `connection: close` and `Keep-Alive` behaviour in (c) is standard hyper
and correct.

Caveat: in hyper 1.11 the header-read timer starts as soon as a connection waits for its next request
(`src/proto/h1/conn.rs:218-233`). If a later TypeDB or axum-server version sets a timer, the 30 s default would
start closing idle keep-alive connections silently after 30 s. Clients that never check for a stale connection would
then see `RemoteDisconnected` again.

**(d) The lost commit is a limitation of the HTTP API, not a bug.** TypeDB's HTTP API has no way to recover a
commit whose response was lost:

- **No idempotency key.**
- **No commit status to look up:** a transaction is forgotten once it is committed or failed, so a retry gets
  `TSV12` 404 either way (`server/service/http/typedb_service.rs:565-586`, `:99-101`).
- **The endpoints behave differently when the client disconnects.** The explicit commit is handed to the spawned
  transaction task (`typedb_service.rs:126`, `:130-150`), so it finishes after the client has gone. The one-shot
  `/v1/query` opens the transaction, runs the query and commits all inside the request handler (`:689-733`).
  hyper drops that handler when it sees the client's FIN in the middle of a request: half-close is off by default
  (`http1.rs:245`, `conn.rs:491-504`). So a one-shot write is cancelled unless the disconnect lands during the
  commit itself.

In 3.14.1 the same handlers are at `typedb_service.rs:104/122/126/561/690`.

## Workaround (client guidance) and suggested fix

**Client side, needed now:**

1. **Use persistent connections and never send `Connection: close`.** Use `http.client` with a pool, as
   `tam/typedb.py` does with `pooled=True`, or `requests.Session` or `httpx.Client`. Size the pool to the
   concurrency; 32 here kept 37 server connections open. An HTTP/2 client (for example `httpx` with `http2=True`)
   sends every request over one connection.
2. **Close pooled connections that have been idle for a long time (for example over 60 s) yourself.** The server
   never will, so an idle pool holds server sockets for as long as the client lives.
3. **Before reusing a pooled connection, check whether the server has closed it.** `tam/typedb.py:_stale` does
   this with a zero-timeout `select`. Treat `RemoteDisconnected`, `ConnectionResetError` or `BrokenPipeError` on a
   reused connection as a sign of a server restart. Retrying once on a new connection is safe for reads and for
   requests the server cannot have read. For a commit, a crash (as opposed to a graceful stop) can lose the response
   after the work is done, so treat the outcome as unknown.
4. **Never retry a commit or a one-shot write blindly after a timeout or a transport error.** A retried commit
   always returns `TSV12`. Make writes idempotent: give each write a client-generated key, for example an `@key`
   request-id attribute, and read it back to decide whether to write again.
5. **Keep commit timeouts generous.** The server's own transaction timeout is 5 minutes
   (`resource/constants.rs:69`). Short client timeouts cause this ambiguity.

**Server side, worth changing and documenting:**

- **Configure the connection builder explicitly in `serve_http`,** with a timer and a stated header-read or idle
  timeout. In hyper 1.11 the header-read timeout also bounds idle keep-alive time:

  ```rust
  let mut server = axum_server::bind(address).handle(shutdown_handle);
  server.http_builder().http1()
      .timer(hyper_util::rt::TokioTimer::new())
      .header_read_timeout(Duration::from_secs(60));
  ```

  Also set TCP keepalive on accepted sockets.
- **Document the chosen timeout,** and optionally advertise it with `Keep-Alive: timeout=60`.
- **Document that the HTTP port also speaks HTTP/2 to clients that open with it,** and that persistent connections
  are expected.
- **Document the lost-commit limitation in the HTTP API reference:** the outcome is unknown if the response is lost,
  and a retry returns `TSV12`. Longer term, consider an idempotency key on commit and `/v1/query`, or keeping a
  committed transaction's status for a short time.

Files: `run.sh` (entry point), `probe.py` (the probe). Runtime output goes to
`var/repro/I8/{alpha,release}/{probe.out,hold.out}`.
