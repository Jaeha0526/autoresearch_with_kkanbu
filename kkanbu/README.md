# kkanbu — the taste oracle

[kkanbu](https://github.com/Jaeha0526/kkanbu) is an MCP server that holds a
researcher's taste as a typed knowledge graph and answers questions in the
researcher's voice, grounded in the retrieved subgraph. In the paper's
with-kkanbu arm it is the only component permitted to make subjective
judgements; four subagents consult it at the direction-setting hand-offs.

This folder contains everything needed to reproduce the oracle side of the
loop: install instructions and the exact profile snapshot the run used.

## Install

kkanbu is published on PyPI. With Claude Code:

```bash
claude mcp add --scope user kkanbu -- uvx kkanbu
```

Or register it manually in your `.mcp.json`:

```json
{
  "mcpServers": {
    "kkanbu": {
      "command": "uvx",
      "args": ["kkanbu"],
      "env": { "ANTHROPIC_API_KEY": "sk-ant-..." }
    }
  }
}
```

Requires Python 3.11+ and an [Anthropic API key](https://console.anthropic.com/).
To install from source instead, clone https://github.com/Jaeha0526/kkanbu and
`pip install -e .`.

## Set up the `scientist` profile

`scientist_profile_snapshot.db` is the frozen profile the with-kkanbu arm ran
against: 54 nodes / 79 edges, snapshotted before the run and never updated by
it. Profiles live under `~/.kkanbu/profiles/<username>/knowledge.db`, so:

```bash
mkdir -p ~/.kkanbu/profiles/scientist
cp scientist_profile_snapshot.db ~/.kkanbu/profiles/scientist/knowledge.db
```

Then, from any MCP client with kkanbu registered:

```
kkanbu_of_who(action="login", username="scientist")
kkanbu_answer(question="...", learn=False)
```

## Keep the profile frozen

Always pass `learn=False` on `kkanbu_answer` calls made by automated agents.
The server default is `learn=True`, which lets answers write back into the
graph — that is the contamination path the run's mandate guards against
(see `autoresearch_round5a/program.md` §6). If you want a mutable personal
profile, create a separate username rather than unfreezing `scientist`.

## How the loop consults it

The four querying subagents and their prompts are under
`autoresearch_round5a/subagents/`; every consult is logged on disk by the
loop. The profile's construction (elicitation tools, schema, persona seam)
is described in Appendix A of the paper.
