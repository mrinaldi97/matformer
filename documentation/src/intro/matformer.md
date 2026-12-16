---
title: About Matformer
---

# About Matformer

Matformer is a library designed to train, finetune and execute state-of-the-art [[components/transformer | transformer models]].

Unlike common implementations, such as HuggingFace's transformers or Nvidia's Megatron, it is designed from scratch with simplicity and modularity in mind but without renouncing to all the possible improvements necessary to make transformers' training more efficient.

As the research goes on, several novelties are introduced in the libraries. However, this often leads to an explosion of their complexity, where new functions are introduced abruptely in the codebase, for example by introducing many conditional branches or by repeating many times entire part of the code, breaking the DRY principles.

The goal of Matformer is to produce a very compact and clear code, with the smallest possible amount of repetition. Matformer tries to hard-code as few elements as possible: it is easily extensible with [[components/plugins | additional modules]] that allows important modification to the models' definitions without altering the core parts of the library. Matformer adopts as much as possible a strict **design pattern**: we try never to repeat the same code twice and, if two components A and B are too similar, it is preferred to make a more abstract component C that can serve the needs of both A and B.

Several components are recycled across the codebase and the use of the [[MatformerRegistry | registry]] means that most of the components are totally modular, allowing for substitutions without having to touch the core code.

Matformers' core is so easy to read that it is ready to be used also for didactical purposes: teachers are given with the possibility to present to their student an easy to understand codebase and guide them in the understanding of how a modern [[components/transformer | transformer model]] works.

Matformer's main focus is on elegancy and readability of the code, an aspect often ignored in the world of codebases for deep-learning models' training.

This allows a twofold use of Matformer: on the one hand, it is a library ready for the development of models with many different possible configurations ecompassing the most common scenario adopted in 2025 for training models; on the other hand, it is a library designed from the Academia to the Academia: this means that it gives to researchers from all over the world an easily hackable transformer implementation ready to embrace many possible experimental scenarios.

If, let's say, a particular [[components/registry#add-a-custom-implementation | custom module]] has to be added or modifed with respect to the base Transformer design, it is not necessary to alter even a single row of code of the library itself, but the module can be easily imported and used through the [[components/configuration | configuration files]]. Matformer will also take care to pack the custom code in the models'repository ready to be uploaded in platforms such as [[loading/huggingface | HuggingFace]].

This doesn't come at expenses of speed: it is very important to exploit as much as possible the capabilities of the hardware when training complex models such as transformers. That's why Matformer already contains the code necessary to maximize training's performances, such as [[registry:attention.normal | FlashAttention]], [[components/tensors | sequence packing]] and high-performance fused kernels.

Altough now available only for text, its modularity allows extension to multimodality scenario. This is one of the top priorities in the library's development.

# Roadmap and current state of the library

* Model parallelism is not implemented.
* Multimodal support is in development.
* The GUI is being developed and is not documented in detail. The server is described in [[tools/server | Server]]; its command interface is generated in [[tools/commands | Commands]].
* Documentation, comments, docstrings and tests are being reworked

# AI Statement

When the development of Matformer started, back in 2024, free chatbots were used only for the boring parts: a bit of refactoring, generation of important but not-so-deep boilerplate and so on. Matformer is the fruit of a mainly human work: even though LLMs were always used to speed development up, each line of code was revised often several times by humans. In particular, LLMs were often found not capable to correctly implement the wanted feature in the library or, most commonly, they suggested a "working" implementation, but in design patterns that were not conforming with the ones adopted by the library: the produced code was too verbose, repetitive and usually it lacked any modularity.

We feel important to dedicate a section to this in the documentation because we feel that releasing a software in the year 2027 often may raise suspect that the entire codebase is "vibecoded", which definitely is not the case for Matformer and such an adjective would be offensive to what, in the end, has been a couple of years of development, testing and debugging, mainly human driven. Pure "vibecoding" expecially using Open source models or free chatbots was proven to be, at least for our prompting capacities, not capable of being up to the task and the resulting code would have been not only very hard to read and follow but also less efficient and more buggy-ish. Matformer was always written with a full control over the code.

In the latest months before the release (approximately starting in October 2026), agents were tested to speed up development and add new features. Mostly Qwen 3.8 Flash Next, Deepseek 4.1 Flash and Gemini 4 Neon were used. The results are not bad, in the sense that we are actually very grateful to the agents' work as they allowed for the insertion of a plenitude of features in really no time.

This has however led to a pollute of the codebase: by navigating the code, you will see some files that are clearly fully AI generated and they don't (yet) follow the library's design patterns. However, agents without severe supervision were used only for side aspects of the library, such as the server system, the GUI, advanced logging features and so on. The real "core" of the library, that is, the neural network implementation and the training code, was never left to LLMs (but they audited it many times, finding no issues), in particular in its more delicate parts.
