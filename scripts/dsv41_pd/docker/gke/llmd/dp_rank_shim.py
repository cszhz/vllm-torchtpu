#!/usr/bin/env python3
"""One HTTP port per vLLM DP rank in front of a single-port DP vLLM server, for llm-d's data-parallel mode.

llm-d (EPP + routing sidecar) treats every (pod, port) of an InferencePool as an endpoint and expects one model-server
port per DP rank. vLLM with --data-parallel-size N and the internal load balancer has one API port and pins a request
to a rank by the `X-data-parallel-rank` header. This shim listens on BASE + i for i in 0..N-1 and:
  - forwards every request to UPSTREAM with `X-data-parallel-rank: i` (bodies streamed back, SSE included);
  - answers GET /metrics with UPSTREAM's metrics restricted to rank i (series with engine="i", plus series without an
    engine label), so the EPP sees each rank's own queue / KV usage.

--reuse-prompt-ids (on P): the toy proxy's PROXY_REUSE_PROMPT_IDS. For a prefill request from the llm-d sidecar
(kv_transfer_params.do_remote_decode), ask P for the prompt token ids (`return_token_ids`) and copy them into the
response's kv_transfer_params["prompt_token_ids"]. The sidecar (v1.0.0, nixlv2) hands P's kv_transfer_params to D
as-is, so D reuses the ids instead of templating and tokenizing the whole conversation again on the TTFT path.

--decode-router (on D): the toy proxy's PROXY_DECODE_ROUTING, ported. EPP can only add a prefix score and a load score;
the toy rule is a threshold ("the rank holding the longest prefix, unless it runs more than SLACK streams above the
idlest"), which keeps both the D prefix hit (76%) and the lockstep balance (busiest/idlest 13.0/9.7 at AgentX c512).
With it the shim picks the D rank itself for every completion request and overrides the port's rank; every D request
passes through this one process, so its in-flight counts are exact. Same block hashing as the toy proxy
(_PrefixRouter._text, 2048-char blake2b chain), same LRU size per rank (PROXY_DECODE_RANK_TOKENS 8874043), slack 2.

Two-host D (DP16 over two 8-rank hosts, one API on host 0): each host runs a sidecar + shim so the EPP sees all 16
ranks, but the toy D rule has to see all 16 ranks too, or a conversation whose next turn the EPP sends to the other
host loses its D prefix (D hit 76% -> 65% at AgentX c1024 with a router per host). So host 0's shim routes over all of
them (--decode-router --decode-router-ranks 16) and host 1's shim relays its completion requests to host 0's shim
(--decode-relay http://<host 0>:8310) untouched; host 1 still answers /metrics for its own ranks (--rank-offset 8).

Extra arguments are also read from /shim/extra_args.$POD_NAME when that file exists (one ConfigMap for both hosts of
a StatefulSet, per-pod roles; changing them restarts only the shim, not vLLM).

--p-balance CAP (on P): late rank binding for requests without a cached prefix. vLLM queues a request on the rank it
was sent to; under a burst (AgentX warmup: ~1000 cache-busted first turns of up to 875k tokens within 10 s) the router
spreads them by count/tokens, prefill time grows faster than the prompt, and the burst ends only when the unluckiest
rank drains its queue while the others idle (c512 1P1D: 15 min, one rank still 7 deep when the rest were empty; c1024
2P1D: 20 min, one rank holding the tail). The shim keeps its own view of which rank holds which prefix (the toy's block
hashes, recorded at dispatch) and counts in-flight requests per rank:
  - the port's rank has >= 50% of the prompt cached, or no rank has: keep the port's rank while it runs < CAP;
  - another rank has >= 50% cached (the request's earlier turns were moved there): send it there;
  - nothing cached anywhere and the port's rank is full: the idlest rank under CAP, or wait in a FIFO in the shim until
    any rank drops under CAP. Requests with a cached prefix never wait in the shim.
CAP = P's --max-num-seqs (16), so a rank's running set stays full and its waiting queue holds only cached requests.

Packed ids: P's ids cross the Go sidecar, which runs encoding/json over every response and request it relays; a JSON
array of ~10^5 integers is its slowest input (the llm-d path's TTFT gap to the toy proxy grew with request size: +0.04 s
at p25, +0.19 s at p90). The P shim therefore hands them over as kv_transfer_params["prompt_token_ids_b64"] (int32
little-endian, base64), an opaque string to the sidecar, and the D shim turns it back into "prompt_token_ids".

Connection handling (the first version returned a handful of aiohttp 500s per AgentX c512 hour): vLLM closes idle
keep-alive connections after 5 s, so upstream connections idle for 3 s are dropped and a request that loses its
connection before any response byte is retried once; the listener keeps idle client connections for 120 s, longer
than the Go sidecar's 90 s idle timeout (the RST-on-reuse case the llm-d P/D guide warns about).

  python3 dp_rank_shim.py --upstream http://127.0.0.1:8100 --base-port 8110 --ranks 8 [--reuse-prompt-ids]
"""
import argparse
import asyncio
import base64
import collections
import hashlib
import os
import re
import shlex
import sys
import time
import traceback

import aiohttp
import numpy as np
from aiohttp import web

try:
    import orjson
    loads, dumps = orjson.loads, orjson.dumps
except ImportError:  # pragma: no cover
    import json
    loads, dumps = json.loads, lambda o: json.dumps(o).encode()

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length", "content-encoding"}
ENGINE = re.compile(r'engine="(\d+)"')
RETRYABLE = (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError, aiohttp.ClientConnectorError)
STATS = {"requests": 0, "retries": 0, "errors": 0, "ids_reused": 0, "d_routed": 0, "d_moved": 0,
         "p_moved": 0, "p_queued": 0, "p_rehomed": 0, "metrics_errors": 0}


class DecodeRouter:
    """toy_proxy_server._DecodeRouter (PROXY_DECODE_ROUTING=1), same hashing / capacity / slack."""
    BLOCK_CHARS = 2048
    CHARS_PER_TOKEN = 3.5

    def __init__(self, dp: int, rank_tokens: int = 8874043, slack: int = 2, policy: str = "toy"):
        self.dp, self.slack, self.policy = dp, slack, policy
        self.capacity = int(rank_tokens * self.CHARS_PER_TOKEN / self.BLOCK_CHARS)
        self.active = [0] * dp
        self.caches = [collections.OrderedDict() for _ in range(dp)]

    @staticmethod
    def text(req: dict):
        messages = req.get("messages")
        if isinstance(messages, list) and messages:
            parts = []
            if req.get("tools"):
                parts.append(dumps(req["tools"]).decode())
            for m in messages:
                if not isinstance(m, dict):
                    continue
                c = m.get("content", "")
                parts.append(f"\x00{m.get('role')}\x00")
                parts.append(c if isinstance(c, str) else dumps(c).decode())
                if m.get("tool_calls"):
                    parts.append(dumps(m["tool_calls"]).decode())
            return "".join(parts)
        prompt = req.get("prompt")
        return prompt if isinstance(prompt, str) else None

    def hashes(self, req: dict):
        t = self.text(req)
        if t is None:
            return None
        raw = t.encode("utf-8", "surrogatepass")
        step, prev, out = self.BLOCK_CHARS, b"", []
        for i in range(0, len(raw) - step + 1, step):
            prev = hashlib.blake2b(prev + raw[i:i + step], digest_size=8).digest()
            out.append(prev)
        return out

    def assign(self, hashes) -> int:
        matches = []
        for r in range(self.dp):
            cache, n = self.caches[r], 0
            for h in hashes:
                if h not in cache:
                    break
                n += 1
            matches.append(n)
        least = min(range(self.dp), key=lambda r: (self.active[r], -matches[r]))
        home = max(range(self.dp), key=lambda r: (matches[r], -self.active[r]))
        if matches[home] == 0:
            best = least
        elif self.policy == "bounded":
            # Lockstep DP steps at the pace of the busiest rank, so bound a rank's load by the mean, not by the idlest
            # of 16: keep the prefix's rank while it stays within mean + slack, else the longest prefix among the
            # ranks that do (a conversation's earlier ranks still hold older parts of it).
            limit = sum(self.active) / self.dp + self.slack
            if self.active[home] < limit:
                best = home
            else:
                ok = [r for r in range(self.dp) if self.active[r] < limit] or [least]
                best = max(ok, key=lambda r: (matches[r], -self.active[r]))
                STATS["d_moved"] += 1
                if matches[best]:
                    STATS["d_moved_partial"] = STATS.get("d_moved_partial", 0) + 1
        elif self.active[home] - self.active[least] > self.slack:
            best = least
            STATS["d_moved"] += 1
        else:
            best = home
        cache = self.caches[best]
        for h in hashes:
            cache[h] = None
            cache.move_to_end(h)
        while len(cache) > self.capacity:
            cache.popitem(last=False)
        self.active[best] += 1
        STATS["d_routed"] += 1
        return best

    def release(self, rank: int) -> None:
        self.active[rank] = max(0, self.active[rank] - 1)


class PrefillBalancer(DecodeRouter):
    """--p-balance: late binding of uncached P requests (see module docstring). Same hashing / LRU as DecodeRouter."""
    MIN_FRAC = 0.5

    def __init__(self, dp: int, cap: int, rank_tokens: int):
        super().__init__(dp, rank_tokens)
        self.cap, self.inflight, self.waiters = cap, [0] * dp, collections.deque()

    def _match(self, r: int, hashes) -> int:
        cache, n = self.caches[r], 0
        for h in hashes:
            if h not in cache:
                break
            n += 1
        return n

    def _take(self, r: int, hashes) -> int:
        cache = self.caches[r]
        for h in hashes or ():
            cache[h] = None
            cache.move_to_end(h)
        while len(cache) > self.capacity:
            cache.popitem(last=False)
        self.inflight[r] += 1
        return r

    async def acquire(self, port_rank: int, hashes) -> int:
        n = len(hashes) if hashes else 0
        if n:
            m = [self._match(r, hashes) for r in range(self.dp)]
            if m[port_rank] >= self.MIN_FRAC * n:
                return self._take(port_rank, hashes)
            home = max(range(self.dp), key=lambda r: (m[r], -self.inflight[r]))
            if m[home] >= self.MIN_FRAC * n:
                STATS["p_rehomed"] += 1
                return self._take(home, hashes)
        if self.inflight[port_rank] < self.cap:
            return self._take(port_rank, hashes)
        least = min(range(self.dp), key=lambda r: self.inflight[r])
        if self.inflight[least] < self.cap:
            STATS["p_moved"] += 1
            return self._take(least, hashes)
        fut = asyncio.get_running_loop().create_future()
        entry = (fut, hashes)
        self.waiters.append(entry)
        STATS["p_queued"] += 1
        try:
            r = await fut
        except asyncio.CancelledError:
            if entry in self.waiters:
                self.waiters.remove(entry)
            elif fut.done() and not fut.cancelled():
                self.release(fut.result())   # granted a rank just as the client went away
            raise
        if r != port_rank:
            STATS["p_moved"] += 1
        return r

    def release(self, r: int) -> None:
        self.inflight[r] = max(0, self.inflight[r] - 1)
        while self.waiters:
            least = min(range(self.dp), key=lambda x: self.inflight[x])
            if self.inflight[least] >= self.cap:
                return
            fut, hashes = self.waiters.popleft()
            if not fut.done():
                fut.set_result(self._take(least, hashes))


class MetricsCache:
    """One upstream /metrics fetch at a time, shared by all ports, reused for TTL seconds, bounded by TIMEOUT.

    The EPP scrapes every endpoint many times a second. Forwarding each scrape (the first version) let slow upstream
    answers pile up without bound: the DP16 head's /metrics covers 16 engines and serves two hosts' shims, and after
    12 h each D host held ~28k open connections to it, the whole ephemeral port range, so D requests failed with
    "Cannot assign requested address" and the head's /metrics stopped answering.
    """
    TTL, TIMEOUT = 0.5, 5.0

    def __init__(self, holder: dict, url: str):
        self.holder, self.url = holder, url
        self.text, self.at, self.inflight = None, 0.0, None

    async def _fetch(self):
        try:
            async with self.holder["s"].get(self.url, timeout=aiohttp.ClientTimeout(total=self.TIMEOUT)) as r:
                if r.status == 200:
                    self.text, self.at = await r.text(), time.monotonic()
                else:
                    STATS["metrics_errors"] += 1
        except Exception:
            STATS["metrics_errors"] += 1
        finally:
            self.inflight = None

    async def get(self):
        if self.text is not None and time.monotonic() - self.at < self.TTL:
            return self.text
        if self.inflight is None:
            self.inflight = asyncio.ensure_future(self._fetch())
        await asyncio.shield(self.inflight)
        # a failed refresh serves the last good copy for up to 30 s rather than nothing
        if self.text is not None and time.monotonic() - self.at < 30:
            return self.text
        return None


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def make_app(upstream: str, rank: int, holder: dict, reuse_ids: bool, drouter, offset: int = 0,
             pbal=None, relay: str = "") -> web.Application:
    async def metrics(request: web.Request) -> web.Response:
        text = await holder["metrics"].get()
        if text is None:
            return web.Response(status=503, text="dp_rank_shim: upstream /metrics unavailable\n")
        keep = [l for l in text.splitlines() if (m := ENGINE.search(l)) is None or int(m.group(1)) == rank]
        return web.Response(text="\n".join(keep) + "\n", content_type="text/plain")

    async def proxy(request: web.Request) -> web.StreamResponse:
        STATS["requests"] += 1
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        headers["X-data-parallel-rank"] = str(rank)
        body = await request.read()
        if relay and request.method == "POST" and body and request.path.endswith("completions"):
            STATS["relayed"] = STATS.get("relayed", 0) + 1     # host 0's shim unpacks and picks the rank
            return await forward(request, headers, body, relay)
        d_rank = None
        if request.method == "POST" and body and request.path.endswith("completions") and b"prompt_token_ids_b64" in body:
            try:  # D side: unpack the ids the P shim packed (see module docstring)
                req = loads(body)
                kv = req.get("kv_transfer_params")
                if isinstance(kv, dict) and "prompt_token_ids_b64" in kv:
                    kv["prompt_token_ids"] = np.frombuffer(base64.b64decode(kv.pop("prompt_token_ids_b64")), dtype="<i4")
                    body = orjson.dumps(req, option=orjson.OPT_SERIALIZE_NUMPY)
                    STATS["ids_unpacked"] = STATS.get("ids_unpacked", 0) + 1
            except Exception as e:
                log(f"rank {rank}: unpack failed {type(e).__name__}: {e}")
        if drouter is not None and request.method == "POST" and body and request.path.endswith("completions"):
            try:
                hs = drouter.hashes(loads(body))
                if hs is not None:
                    d_rank = drouter.assign(hs)
                    headers["X-data-parallel-rank"] = str(offset + d_rank)
            except Exception:
                d_rank = None
        p_rank = None
        if pbal is not None and request.method == "POST" and body and request.path.endswith("completions"):
            try:
                hs = pbal.hashes(loads(body))
            except Exception:
                hs = None
            p_rank = await pbal.acquire(rank - offset, hs)
            headers["X-data-parallel-rank"] = str(offset + p_rank)
        try:
            return await forward(request, headers, body)
        finally:
            if d_rank is not None:
                drouter.release(d_rank)
            if p_rank is not None:
                pbal.release(p_rank)

    async def forward(request, headers, body, base=None):
        rewrite = False
        if reuse_ids and request.method == "POST" and body and request.path.endswith("completions"):
            try:
                req = loads(body)
                kv = req.get("kv_transfer_params")
                if isinstance(kv, dict) and kv.get("do_remote_decode") and not req.get("stream"):
                    req["return_token_ids"] = True
                    body, rewrite = dumps(req), True
            except Exception:  # not JSON: forward untouched
                pass
        for attempt in (0, 1):
            try:
                async with holder["s"].request(request.method, (base or upstream) + request.rel_url.path_qs,
                                               headers=headers, data=body or None) as r:
                    if rewrite and r.status == 200:
                        data = await r.read()
                        try:
                            resp = loads(data)
                            kv, ids = resp.get("kv_transfer_params"), resp.get("prompt_token_ids")
                            if isinstance(kv, dict) and ids:
                                kv["prompt_token_ids_b64"] = base64.b64encode(np.asarray(ids, dtype="<i4").tobytes()).decode()
                                # The sidecar forwards only kv_transfer_params; dropping the top-level copy halves the
                                # response it has to parse (~150k ids at AgentX lengths).
                                del resp["prompt_token_ids"]
                                STATS["ids_reused"] += 1
                            data = dumps(resp)
                        except Exception:
                            pass
                        out = web.Response(body=data, status=r.status, content_type="application/json")
                        return out
                    out = web.StreamResponse(status=r.status, reason=r.reason)
                    for k, v in r.headers.items():
                        if k.lower() not in HOP:
                            out.headers[k] = v
                    await out.prepare(request)
                    async for chunk in r.content.iter_any():
                        await out.write(chunk)
                    await out.write_eof()
                    return out
            except RETRYABLE as e:
                # Nothing has been sent to the client yet (the response object is created inside the block only
                # after the upstream answered), so one retry on a fresh connection is safe.
                if attempt == 0:
                    STATS["retries"] += 1
                    log(f"rank {rank}: retry after {type(e).__name__}: {e}")
                    continue
                STATS["errors"] += 1
                log(f"rank {rank}: upstream error {type(e).__name__}: {e}")
                return web.json_response({"error": f"dp_rank_shim upstream: {type(e).__name__}: {e}"}, status=502)
            except Exception as e:
                STATS["errors"] += 1
                log(f"rank {rank}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                raise

    app = web.Application(client_max_size=1 << 30)   # AgentX bodies carry up to ~10^6-token prompts
    app.router.add_get("/metrics", metrics)
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app


async def report() -> None:
    while True:
        await asyncio.sleep(300)
        log(f"dp_rank_shim stats {STATS}")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--base-port", type=int, required=True)
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--reuse-prompt-ids", action="store_true")
    ap.add_argument("--decode-router", action="store_true", help="pick the D rank like the toy proxy (D side)")
    ap.add_argument("--decode-slack", type=int, default=2)
    ap.add_argument("--decode-policy", choices=["toy", "bounded"], default="toy",
                    help="toy: move off the prefix's rank when it runs > SLACK above the idlest rank (the toy proxy); "
                         "bounded: only when it runs >= mean + SLACK, to the longest prefix among ranks under that")
    ap.add_argument("--decode-rank-tokens", type=int, default=8874043)
    ap.add_argument("--p-balance", type=int, default=0, metavar="CAP",
                    help="P: late rank binding for uncached requests, CAP in-flight per rank (P's max-num-seqs); 0 = off")
    ap.add_argument("--p-rank-tokens", type=int, default=8874043)
    ap.add_argument("--rank-offset", type=int, default=0,
                    help="first DP rank behind these ports (8 on the headless host of a two-host DP16 server)")
    ap.add_argument("--decode-router-ranks", type=int, default=0,
                    help="ranks the D router chooses among (default --ranks; 16 on host 0 of a two-host DP16 D)")
    ap.add_argument("--decode-relay", default="", help="send completion requests to this shim (host 1 of a two-host D)")
    argv = sys.argv[1:]
    extra = f"/shim/extra_args.{os.environ.get('POD_NAME', '')}"
    if os.environ.get("POD_NAME") and os.path.exists(extra):
        argv += shlex.split(open(extra).read())
    a = ap.parse_args(argv)
    # One router for all ports: it sees every D request, so its in-flight counts are exact.
    drouter = (DecodeRouter(a.decode_router_ranks or a.ranks, a.decode_rank_tokens, a.decode_slack, a.decode_policy)
               if a.decode_router else None)
    pbal = PrefillBalancer(a.ranks, a.p_balance, a.p_rank_tokens) if a.p_balance > 0 else None
    holder = {"s": aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
        connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=3))}
    holder["metrics"] = MetricsCache(holder, a.upstream.rstrip("/") + "/metrics")
    for i in range(a.ranks):
        runner = web.AppRunner(make_app(a.upstream.rstrip("/"), a.rank_offset + i, holder, a.reuse_prompt_ids, drouter,
                                        a.rank_offset, pbal, a.decode_relay.rstrip("/")),
                               access_log=None, keepalive_timeout=120)
        await runner.setup()
        await web.TCPSite(runner, a.host, a.base_port + i).start()
    print(f"dp_rank_shim: ports {a.base_port}-{a.base_port + a.ranks - 1} -> {a.upstream} "
          f"(X-data-parallel-rank {a.rank_offset}-{a.rank_offset + a.ranks - 1}{', reuse prompt ids' if a.reuse_prompt_ids else ''}"
          f"{f', {a.decode_policy} decode routing over {drouter.dp} ranks, slack {a.decode_slack}' if drouter else ''}"
          f"{f', completions relayed to {a.decode_relay}' if a.decode_relay else ''}"
          f"{f', P late binding cap {a.p_balance}' if pbal else ''})", flush=True)
    asyncio.create_task(report())
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
