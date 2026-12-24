# OpenAI wire byte commitments

Wire byte commitments use SHA-256 over the HTTP entity bytes at
the named observation point. They exclude the HTTP status line, headers,
transfer chunk lengths, transfer chunk delimiters, and trailers. They include
JSON whitespace and field order. An SSE response includes every encoded SSE
field, line delimiter, event delimiter, and terminal event, including `[DONE]`
where that endpoint emits it.

The lifecycle events carry them: `request_received` as `request_wire_digest`,
`backend_selected` as `effective_request_wire_digest`, and `exchange_finished`
as `response_wire_commitment`. The `terminal` envelope on the
`openai.exchange.v1` channel has none; its `response_digest` covers the parsed
answer, not the bytes sent.

The original request commitment covers the received entity before JSON parsing
or core transformations. The effective request commitment covers the serialized
entity supplied to the selected backend. A typed backend call must explicitly
identify its serialization observation point because it has no HTTP request
bytes of its own. It must not describe a canonical JSON hash as the received
request byte hash.

The final response commitment covers bytes offered at final HTTP emission in
the typed frontend and bytes accepted by the downstream writer in raw TCP/QUIC
ingress. It does not prove that the peer received or persisted those bytes.
Events distinguish these boundaries with `emission_boundary: "http_body_poll"`
or `emission_boundary: "socket_write_accept"`. The typed commitment becomes
complete when its last HTTP body frame is handed to the transport, even if the
transport subsequently drops that frame. It therefore cannot establish a
socket delivery prefix. A gateway's raw final client tap independently records
the bytes its downstream writer accepted. Neither boundary proves remote
execution or client receipt.
HTTP transport chunk boundaries do not change the commitment. SSE frame bytes
do. A compression or response-rewrite layer must precede the final tap if its
output is the promised observation point.

`incomplete` is `null` only after the entire entity reaches its natural end.
Cancellation, transport error, timeout, and invalid framing preserve the hash
and length of the observed prefix and identify why it ended early. A successful
execution outcome must not imply complete evidence. `side_stream_complete`
becomes false if the bounded, ordered observer queue overflows or disconnects,
even when the host's constant-space SHA-256 computation reaches the end. The
observer cannot edit response bytes, and queue pressure never stalls streaming.

## When a response is whole

A backend that stops early can still close its HTTP framing properly:
llama.cpp does when it shuts down. The host therefore also looks for the end
the protocol names, but only where every supported backend sends one:

| Client request | The backend's answer is whole after | A backend error is |
| --- | --- | --- |
| `/v1/chat/completions`, `/v1/completions`, streamed | `data: [DONE]` | a `data:` frame with `error`, with or without `[DONE]` after it |
| `/v1/messages`, streamed (relayed from a chat stream) | `data: [DONE]`, which the client gets as `message_stop` | the same frame, which the client gets as `event: error` |
| `/v1/responses`, streamed (relayed from a chat stream) | a finish reason, then `data: [DONE]` or the end of the framing; the client gets `response.completed` or `response.incomplete` | the same frame, or `data: [DONE]` without a finish reason; the client gets `response.failed` |
| any other stream (speech, transcription, NDJSON) | the end of the HTTP framing; `[DONE]` isn't expected | for SSE, an `error` frame or `event: error` |
| any body that isn't a stream | the end of the HTTP framing | its HTTP status |

What `exchange_finished` then reports:

| How the answer ended | `execution_outcome` | `incomplete` |
| --- | --- | --- |
| whole | `completed` | `null` |
| a backend error, then the end of the framing | `backend_error`; for a status, `request_invalid` (4xx) or `timed_out` (504) | `null` |
| cut: the framing or the connection broke, or the end above never came | `transport_error` | `transport_error` |
| a backend error, then a cut | `transport_error` | `transport_error` |
| the client left | `client_cancelled` | `cancelled` |

A `/v1/responses` stream is read no further than the backend's error, so a cut
after it isn't seen and the outcome is `backend_error`. Nor is a cut seen in an
error body over 256 KiB that the host replaces with its own
`upstream_error_too_large` error: that replacement is whole, and plugins here and
on the next node get it reported as a whole answer with its HTTP status.

If nothing of a cut answer has reached the client yet, the host can ask another
target instead. The client's framing alone doesn't say that the answer is whole:
the host can still end a cut stream properly, and it gives a cut error body the
length of what arrived. Another mesh node gets a chat stream or error body that
broke off without its proper end, so that its plugins learn of the cut too,
except for a replaced error body. An error whose header lines end in bare line
feeds can be passed on as it came: its length then isn't corrected, and the next
node can report it as whole.

## Ordered observer delivery

Exact original, effective, and response entities travel on negotiated,
bidirectional local side streams with `receipt_protocol: "sha256-v1"`.
The host half-closes the payload writer at EOF. The plugin hashes the received
payload, then returns one JSON line containing `sha256` and `byte_count`.
The host bounds that receipt to 512 bytes, verifies both fields, and waits for
the receipt before sending the corresponding lifecycle event. A write success
alone does not establish complete observer delivery.

Each plugin has independent delivery evidence. A disconnected observer does
not stop delivery of later frames to a healthy observer. Terminal commitments
report the recipient's own receipt status. Revoking a grant cancels its active
callbacks and side streams, including queued bytes.

`max_in_flight` limits persistent response subscriptions as well as callback
concurrency. Each response subscription has an exact `max_queue_bytes` budget,
including an active write, so total queued response payload per plugin is
bounded by their product. For each plugin, request delivery and its admission
callback share the shorter of the declared and granted deadlines. Response
stream setup starts a separate phase with a fresh budget for each plugin.
Required delivery or capacity failures prevent backend dispatch. Best-effort
failures mark evidence unavailable while inference continues.

Response annotations are namespaced by their author plugin. Lifecycle delivery
includes only the recipient's own annotation namespace, preventing a plugin
with body access from exposing prompt contents through annotations to other
observers. The metadata grant authorizes additions; it does not hide core
lifecycle descriptors or grant another plugin access to those additions.

A live grant reduction preserves the distinction between removal and an
unsatisfied required declaration. Removing the grant or the requested endpoint
deactivates that subscription. Keeping an endpoint and phase subscribed while
removing required body or metadata permission prevents backend dispatch and
reports `permissions_unavailable`; the host sends that plugin neither lifecycle
callbacks nor entity side streams. Restoring the required permissions permits
later exchanges without reinstalling the plugin.

## Published test vectors

These UTF-8 vectors use LF `\n`, with no BOM. The Rust tests use independently
calculated SHA-256 values and exercise all fragment sizes. The shell commands
below can reproduce them without a MeshLLM host or a plugin.

The request bytes are exactly 35 bytes, including the final LF.

```text
{ "model": "tiny", "stream":true }
```

```sh
printf '{ "model": "tiny", "stream":true }\n' | shasum -a 256
```

SHA-256 is `61b54b4afd933a3dad0f1854e1ee723d92e10e0289a84d14079fefe34b99921e`.

The SSE transcript is exactly the following bytes, including two LF bytes after
each data line. The last blank line is part of the entity.

```text
data: {"id":"x","choices":[{"delta":{"content":"hi"}}]}

data: [DONE]

```

```sh
printf 'data: {"id":"x","choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n' | shasum -a 256
```

SHA-256 is `2774745745fc204699d02f6f2d032c205fd17caf18070316bcfbbb16956f66fd`.
Hashing just `hi`, canonical JSON chunks, or reconstructed assistant output does
not produce this commitment.

The raw ingress framing test separately encodes `data: hi\n\n` using two HTTP
transfer chunks with an extension and a trailer. It proves that transfer
framing is excluded at every possible input fragmentation size. Fixed-length
tests exclude bytes read past the declared entity length and sensitive headers.
Malformed or truncated transfer framing produces explicit incomplete evidence.
