# Gate DEMO-NET-2 — Hugging Face File Endpoint Diagnosis

**Result: PASS for endpoint and ranged-transfer connectivity.** The sandboxed request path returned a connection-refused error, but the same endpoint succeeded when probed outside that network sandbox. The checkpoint file itself was not downloaded; the cache was not accessed or modified by the probes.

## Endpoint

- Repository: `stable-diffusion-v1-5/stable-diffusion-inpainting`
- Revision: `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`
- File: `text_encoder/pytorch_model.fp16.bin`
- Tooling: project `.venv` Python 3.13.3 with Python standard-library `urllib`, `socket`, and `ssl`; no dependency changes.
- Timestamp: 2026-11-18 07:39 UTC.

## Results

| Layer / request | Result |
|---|---|
| Sandboxed HEAD to `huggingface.co` | Failed before receiving an HTTP response: `URLError`, `[WinError 10061] No connection could be made because the target machine actively refused it`. No DNS error was reported. This is consistent with the restricted request path refusing the connection; it does not establish an endpoint or file failure. |
| Hub HEAD, no redirect following | **HTTP 302**. Redirect destination hostname: `us.aws.cdn.hf.co`. `x-linked-size: 246187076`; `x-repo-commit` matched the requested revision; `accept-ranges: bytes`; response content length was 1,179 bytes (the redirect response body metadata). |
| Followed HEAD at CDN | **HTTP 200** from `us.aws.cdn.hf.co`. `content-length: 246187076`, `content-type: application/octet-stream`, `accept-ranges: bytes`. |
| CDN DNS | **PASS**. `us.aws.cdn.hf.co` resolved to IPv4 addresses. |
| CDN TCP/TLS | **PASS**. TCP port 443 connected; TLS 1.3 negotiated with `TLS_AES_256_GCM_SHA384`. |
| Ranged GET `bytes=0-1023` | **HTTP 206**, `content-length: 1024`, `accept-ranges: bytes`; exactly 1,024 bytes read. **PASS.** No more than 1 KiB of file content was requested/read. |
| Authentication | No 401/403 response. The Hub returned its normal redirect; the signed redirect URL and query parameters were deliberately not recorded. |

## Interpretation

The earlier `WinError 10061` was limited to the sandboxed network route. With the permitted external request path, DNS/TCP/TLS to the CDN and actual ranged file transfer all succeeded. There is no evidence here of a DNS, TLS, CDN, HTTP, or authentication failure for the missing file endpoint. The reported `x-linked-size` gives the full file size, but the full file was not fetched.

All output omitted redirect URL query parameters, credentials, and tokens. No Hugging Face cache, project dependency, source, dataset, or checkpoint was modified. No model inference or generation was run. Stop for review.
