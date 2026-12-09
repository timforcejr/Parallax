# AI usage

This project was built with heavy use of AI coding agents. This note says how, at a high level.

## Tools

- **Claude Code** (Anthropic), run as a team of agent roles: a coordinator, a planner that writes each task with its pass
  rule fixed in advance, coders, runners that launch and monitor jobs, a reviewer that re-checks results, an author that
  drafts the write-up, and a researcher for literature and sources. Models: Claude Opus, Claude Sonnet and Claude Fable.
- **Codex** (OpenAI) was used as a second agent for one block of planning, coding, running and review work, for some later
  coding, and for the first draft of the website's base design.

## What AI did

AI agents wrote most of the code and tests, ran the experiments, reviewed results, drafted documentation and report text,
and built the website. In the project's development history, most commits were made by agent roles.

## What the project team did

The project team set the research question and the pass rules for each analysis, chose directions, supplied and checked the
Hindi and Chinese data and examples, reviewed and approved results, and made every decision on what to publish and when.

## How output was checked

- Reported numbers come from recorded runs with input hashes, never from a model's memory.
- A separate reviewer agent re-checked results before they were recorded.
- Automated tests and publish scanners run before release.
- A person approved every push to this repository.

## Where AI-written text may remain

Example sentences were drafted by an LLM and reviewed by native speakers; three Hindi examples were contributed by a native
speaker. Code comments, documentation and parts of the report were AI-drafted and edited by the project team.

## Limits

AI output can contain errors. The project team is responsible for everything published here.
