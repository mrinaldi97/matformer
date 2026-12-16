---
title: MCP & Agents
collapse_sections: false
---

# The MCP server
Matformer provides a comprehensive MCP server that can allow agentic harnesses to fully use Matformer by issuing commands to the server. Compared with other solution, such as having agents directly editing and executing python scripts, the MCP server allow for less friction and more controlled usage when the user prefers to use LLMs to design, execute and control training runs, tasks and even interpretability experiment or other kind of analysis.
To launch the MCP, you can use the following command:

```bash
    ./matformer_mcp                      # Streamable HTTP on 127.0.0.1:3000/mcp
    ./matformer_mcp --port 1234              # Custom port
    ./matformer_mcp --stdio                  # MCP stdio transport (Claude/Cursor/etc.)
    ./matformer_mcp --tunnel                 # Cloudflare tunnel + safe Bearer token
    ./matformer_mcp --persistent-memory      # Persist agent memory under $MATFORMER_ASSETS
    ./matformer_mcp --persist-logs           # Persist request logs under $MATFORMER_ASSETS/logs/mcp.log
    ./matformer_mcp --disable-log            # Disable live formatted shell logging
    ./matformer_mcp --standalone '<json>'    # Fast one-shot tool call (reuses local MCP if up)
    ./matformer_mcp --no-welcome-prompt      # Omit agents.md welcome instructions
"""
```

The MCP provides access to all Matformer's [tools/commands | commands] as well as the ability to configure or connect to a server (you can launch the MCP on your personal computer and the agent can forward the job to a GPU server or HPC cluster), easily inspect the [[components/registry | registry]], create the correct YAML files, launch and use [[tools/wizards | wizards]], monitor and manage jobs as well as inspecting the documentation and the repository itself. The MCP is designed to avoid as much as possible context filling with long prompts and instead privileges a fast interactive discover tailored to the agent's needs.

# Agents files and skills
Matformer is provided with an "AGENT.md" file in its root as well as structured markdown files with instruction and promps in the "agent" folder.
Because agents can be used for different scopes, those are divided into specific folders so that the agent is invited to discover the markdown files interactively instead of ingesting long and unuseful context. The main AGENT.md file contain general indication about the library as well as the location of those additional markdown files. Scopes are permeable, in the sense that the agents is invited, if it needs more information, to gather information also from folders not directly related with its primary goal (ex. look at the framework's architecture itself to correctly perform an experiment). Thus, you don't actually need to read the following documentation if you just want to experiment with agents: provided they are decent enough, they will discover everything automatically starting from the root's AGENTS.md file.
In order to avoid duplication, most "skills" file are very short and they only provide those technical details that can be useful for LLMs to better understand the framework and avoid wasteful reads. Most skill files, however, directly link at the (human) documentation.
The agents will be invited to use, either by launching it or by communicating with it standalone, the MCP server directly in the AGENTS.md file.
Scopes are divided into three main possibilities plus one extra category:

## Scope I: "Use"
This folder contains instruction about how to use the library for common use cases, such as training a model, performing inference ([[MatformerTask | tasks]]) and doing simple interpretability experiments. This is the folder agents will use to help the user to perform simple and repetitive actions, most of them are already doable using wizards.

## Scope II: "Experiment"
This more advanced section is devoted to help users who needs to implement experimental architectures or complex interpretability studies into Matformer. Because many LLMs have the awful tendency of ignoring the codebase and starting straight to provide thousands of code lines, breaking any DRY principle and reinventing the wheel every time, this section contains the prompt used to instruct the model about how to exploit what's already available inside Matformer and that must not be re-created from scratch everytime. Agents, for example, are invited to correctly use the "[[Plugins]]" system instead of monkey-patching the library, as well as correctly integrating [[learning signals]], additional loss functions and more...

## Scope III: "Develop"
This is definitely the most complicate section. As stated in the [[intro/matformer | introduction]], Matformer tries to be a DRY, modular and elegant library. Unfortunately, this result is often not reachable using agents without providing strict instructions and performing additional checks. There are golden rules that are designed to keep Matformer readable and maintenaible, the same kind of rule that agents routinely violated when we first tested agentic development to expand the features of Matformer. Agents privilege local, fast modification without caring if this breaks some architectural principle or causes a massive code duplication: instead of thinking in narrow terms, in developing Matformer it is important to always have a global view.  This folder contains detailed summaries of the architecture, as well as all the constraint that must be respected during development, such as the absence of repetition, the respect of "separation of concerns" and avoiding "lazy" python hacks instead of expanding the library to naturally accomodate the extension.
For example, a non-instructed agent may implement hard computations inside the CommandSet instead of expanding the core component, or fail to use an advanced feature already existing inside Matformer (ex. specifying the entry and exit layer in a transformer directly as an argument of the forward pass) and resort to weird hacks (defining an Exception to exit a transformer early and writing hundreds of LOCs to catch it).
The files contained here tries to arginate some agents' tendencies that are not in agreement with Matformer style as well as providing view and summaries of the full repo to minimize token waste. It also instruct the agents about the relevant test to execute after each modification. To develop Matformer, however, a strict human supervision is always needed, to avoid rapidly turning the codebase in pure AI slop.

## Scope IV: "Compatibility with existent models"
Those are instruction directed to a common flow that is usually very well handled by agents and tiresome for humans: ensure the compatibility in Matformer of an existing model, for example one present in the Hugginface's hub or provided by the user. Thanks to the already available primitives, in most cases it is just matter of carefully writing an [[loading/checkpoint-holder | adapter YAML file]] defining the architecture, the maps of weight and eventually the einx transformation required over those weights. In more difficult cases, instead, it is necessary to extend the library cleanly to support the new model minimizing the LOCs and ensuring a natural integration, for which the agents is then pointed to Scope III.
