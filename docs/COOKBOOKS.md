# Use an SDK with Ballast

```text
SDK → HTTP on 127.0.0.1 → ballast client-proxy → TLS 1.3 + HPKE → ballast serve
```

Start with an HPKE-enabled server, its CA certificate and a grant for the
model. The proxy owns the grant. Give the SDK only the local bearer token.
The proxy buffers streaming output until it verifies the receipt.

## Start the proxy

In a private directory, put the CA in `ca.pem` and the signed grant in
`grant.oags`. Use regular files owned by your user. Generate the token once.

```sh
umask 077
openssl rand -hex 32 > client.token
chmod 600 client.token grant.oags
ballast client-proxy --listen 127.0.0.1:8787 \
  --upstream-url https://127.0.0.1:8443 --ca-cert ca.pem \
  --client-auth-token-file client.token --grant-file grant.oags --require-hpke
```

For a confidential server set `--min-tier` and supply its vendor roots,
revocation material and `--policy-file`. See `ballast client-proxy --help`.
Use a second terminal in the same directory. Set the model to an ID in your grant.

```sh
export BALLAST_MODEL=meta-llama-3-8b
export BALLAST_URL=http://127.0.0.1:8787/v1
export BALLAST_TOKEN="$(cat client.token)"
```

## OpenAI Python SDK

Install with `python -m pip install openai`.

```python
import os
from openai import OpenAI

client = OpenAI(base_url=os.environ["BALLAST_URL"], api_key=os.environ["BALLAST_TOKEN"])
reply = client.chat.completions.create(
    model=os.environ["BALLAST_MODEL"],
    messages=[{"role": "user", "content": "What is a tide?"}],
)
print(reply.choices[0].message.content)
```

## OpenAI TypeScript SDK

Run the TypeScript examples on the server with `npx tsx example.mts`.
Install with `npm install openai tsx`.

```ts
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8787/v1", apiKey: process.env.BALLAST_TOKEN! });
const stream = await client.chat.completions.create({
  model: process.env.BALLAST_MODEL!, stream: true,
  messages: [{ role: "user", content: "What is a tide?" }],
});
for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta.content ?? "");
```

## LangChain

Install with `python -m pip install langchain-openai`.

```python
import os
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model=os.environ["BALLAST_MODEL"], base_url=os.environ["BALLAST_URL"],
                   api_key=os.environ["BALLAST_TOKEN"], use_responses_api=False)
print(model.invoke("What is a tide?").content)
```

## Vercel AI SDK

Install with `npm install ai @ai-sdk/openai-compatible tsx`.

```ts
import { generateText } from "ai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";

const local = createOpenAICompatible({
  name: "ballast", baseURL: "http://127.0.0.1:8787/v1", apiKey: process.env.BALLAST_TOKEN!,
});
const result = await generateText({ model: local(process.env.BALLAST_MODEL!), prompt: "What is a tide?" });
console.log(result.text);
```

## MCP agent tool

Install with `python -m pip install 'mcp[cli]' openai`. Save this as `tool.py`.
Configure the agent to launch `python tool.py` over stdio with the three
`BALLAST_*` variables above. The tool uses the proxy for inference. The agent
controls tool invocation. Reserve stdout for MCP messages.

```python
import os
from mcp.server.fastmcp import FastMCP
from openai import OpenAI

mcp = FastMCP("ballast")
client = OpenAI(base_url=os.environ["BALLAST_URL"], api_key=os.environ["BALLAST_TOKEN"])

@mcp.tool()
def ask_model(question: str) -> str:
    """Ask the model allowed by the local Ballast grant."""
    reply = client.chat.completions.create(
        model=os.environ["BALLAST_MODEL"], messages=[{"role": "user", "content": question}]
    )
    return reply.choices[0].message.content or ""

if __name__ == "__main__":
    mcp.run(transport="stdio")
```
