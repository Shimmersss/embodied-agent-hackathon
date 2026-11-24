#!/usr/bin/env python3
"""Tiny HTTPS CONNECT proxy for the agent's LLM calls (runs on the Mac).

Why: the GPT relay (api.hzapi.vip, behind Cloudflare) answers 403 to the 4090's IP, but works from the Mac.
The 4090 reaches this proxy through an SSH reverse tunnel and opens a CONNECT tunnel through it; TLS stays
end-to-end between the 4090 and the relay (this proxy never sees the key or the content).

  python relay_proxy.py 18890 api.hzapi.vip            # on the Mac
  ssh -N -p 6022 -R 127.0.0.1:18890:127.0.0.1:18890 chase@www.shimmer.help
  DEEPSEEK_PROXY=http://127.0.0.1:18890                  # in the agent's env on the 4090
Only CONNECT to the allowed hosts on port 443 is accepted.
"""
import asyncio
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 18890
ALLOWED = set(sys.argv[2:]) or {"api.hzapi.vip"}


async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def handle(r, w):
    try:
        head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 15)
        method, target, _ = head.split(b"\r\n", 1)[0].decode("latin1").split(" ", 2)
        host, _, port = target.rpartition(":")
        if method != "CONNECT" or host not in ALLOWED or port != "443":
            w.write(b"HTTP/1.1 403 Forbidden\r\n\r\n")
            await w.drain()
            w.close()
            return
        ur, uw = await asyncio.wait_for(asyncio.open_connection(host, 443), 15)
        w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
        await w.drain()
        await asyncio.gather(pipe(r, uw), pipe(ur, w))
    except Exception:
        try:
            w.close()
        except Exception:
            pass


async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", PORT)
    print(f"CONNECT proxy on 127.0.0.1:{PORT} for {sorted(ALLOWED)}", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
