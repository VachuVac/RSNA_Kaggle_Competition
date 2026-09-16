# Research: repository structure for agentic coding with Claude Code

Date: 2026-09-16. Scope: solo ML/Kaggle project (medical imaging, PyTorch, Docker, ~5 week deadline).
Sources are primary only: official Claude Code docs, the AGENTS.md spec site and repo, Matt Pocock's
`skills` repo (cloned at commit `959a8e9`, 2026-09-15) and his aihero.dev docs pages, Anthropic engineering
posts, HumanLayer's ACE repo (commit `f2bc7ae`) and its `.claude/commands` prompts, Cookiecutter Data Science.
Where a claim is my opinion rather than a sourced fact it is marked **[opinion]**.

## Summary

- CLAUDE.md is advisory context, not enforcement: "Claude treats them as context, not enforced configuration"; use hooks or `permissions.deny` for anything that must never happen. ([memory](https://code.claude.com/docs/en/memory))
- Target under 200 lines per CLAUDE.md; "Longer files consume more context and reduce adherence." Keep facts and always-on rules there; move procedures to skills and area-specific rules to `.claude/rules/` with `paths:` frontmatter or nested CLAUDE.md. ([memory](https://code.claude.com/docs/en/memory), [best-practices](https://code.claude.com/docs/en/best-practices))
- Root and ancestor CLAUDE.md files load at launch; subdirectory CLAUDE.md files load lazily when Claude reads files there; `@path` imports load at launch (max 4 hops) and do not save context. ([memory](https://code.claude.com/docs/en/memory))
- Claude Code does not read AGENTS.md natively: "Claude Code reads `CLAUDE.md`, not `AGENTS.md`." The documented pattern is a CLAUDE.md containing `@AGENTS.md`; on Windows use the import, not a symlink. ([memory](https://code.claude.com/docs/en/memory#agents-md))
- `.claude/settings.json` (committed) holds permissions and hooks; `.claude/settings.local.json` is per-machine and gitignored; `Read(...)` deny rules keep generated/large data out of context. ([settings](https://code.claude.com/docs/en/settings), [large-codebases](https://code.claude.com/docs/en/large-codebases))
- Matt Pocock's skills assume: root `CONTEXT.md` (glossary only), `docs/adr/NNNN-slug.md` (1-3 sentence ADRs, created lazily), `docs/agents/*.md` (per-repo config for the skills), optional `.scratch/<feature>/` local issue tracker; his own repo makes `AGENTS.md` a symlink to `CLAUDE.md`. ([domain-modeling](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/SKILL.md), [setup skill](https://github.com/mattpocock/skills/blob/main/skills/engineering/setup-matt-pocock-skills/SKILL.md))
- His `writing-for-agents` skill frames every CLAUDE.md line as "context load" paid every turn; disclose reference behind pointers, prune no-ops, prefer positive phrasing, keep a single source of truth and do not restate what the environment (configs, `--help`) already says. ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md))
- HumanLayer's research/plan/implement flow keeps context "in the 40%-60% range" and writes research and plan Markdown files (`thoughts/shared/research/`, `thoughts/shared/plans/`) with dated filenames; plans separate automated from manual success criteria and list "What We're NOT Doing". ([ace-fca](https://github.com/humanlayer/advanced-context-engineering-for-coding-agents/blob/main/ace-fca.md), [create_plan](https://github.com/humanlayer/humanlayer/blob/main/.claude/commands/create_plan.md))
- Anthropic's context-engineering post recommends just-in-time retrieval by lightweight identifiers (file paths), structured note-taking outside the context window, and subagents that return "1,000-2,000 tokens" summaries. ([effective-context-engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents))
- No primary source exists on Claude Code specifically for Kaggle/ML research repos. Applicable primary facts: the Read tool returns whole `.ipynb` files including outputs (refuses > 100 MB), Cookiecutter Data Science's opinions (data immutable, `data/` gitignored, notebooks for exploration only), and Claude Code's log-filtering hook example. ([tools-reference](https://code.claude.com/docs/en/tools-reference), [CCDS opinions](https://cookiecutter-data-science.drivendata.org/opinions/), [costs](https://code.claude.com/docs/en/costs))

## 1. Claude Code official guidance

### What CLAUDE.md is for

- "CLAUDE.md files are markdown files that give Claude persistent instructions for a project, your personal workflow, or your entire organization." Loaded at the start of every session. ([memory](https://code.claude.com/docs/en/memory#claude-md-files))
- Add to it when "Claude makes the same mistake a second time", "A code review catches something Claude should have known", "You type the same correction ... that you typed last session", or "A new teammate would need the same context". ([memory](https://code.claude.com/docs/en/memory#when-to-add-to-claude-md))
- "Keep it to facts Claude should hold in every session: build commands, conventions, project layout, 'always do X' rules. If an entry is a multi-step procedure or only matters for one part of the codebase, move it to a skill or a path-scoped rule instead." ([memory](https://code.claude.com/docs/en/memory#when-to-add-to-claude-md))
- Include / exclude table from the best-practices page: include "Bash commands Claude can't guess", "Code style rules that differ from defaults", "Testing instructions and preferred test runners", "Repository etiquette", "Architectural decisions specific to your project", "Developer environment quirks (required env vars)", "Common gotchas". Exclude "Anything Claude can figure out by reading code", "Detailed API documentation", "Information that changes frequently", "File-by-file descriptions of the codebase", "Self-evident practices like 'write clean code'". ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md))
- Test for each line: "Would removing this cause Claude to make mistakes?" If not, cut it. "Bloated CLAUDE.md files cause Claude to ignore your actual instructions!" Emphasis ("IMPORTANT") only on one line at a time. `/doctor` proposes trims of content derivable from the codebase (directory layouts, dependency lists, architecture overviews). ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md), [memory](https://code.claude.com/docs/en/memory#my-claude-md-is-too-large))
- Enforcement boundary: "Claude treats them as context, not enforced configuration. To block an action regardless of what Claude decides, use a PreToolUse hook instead." CLAUDE.md content "is delivered as a user message after the system prompt". ([memory](https://code.claude.com/docs/en/memory#claude-md-vs-auto-memory), [troubleshooting](https://code.claude.com/docs/en/memory#claude-isnt-following-my-claude-md))
- Size: "target under 200 lines per CLAUDE.md file"; files over 4 MiB are skipped entirely. Use headers and bullets; make instructions concrete ("Run `npm test` before committing" not "Test your changes"). Conflicting rules across files: "Claude may pick one arbitrarily." ([memory](https://code.claude.com/docs/en/memory#write-effective-instructions))
- Block-level HTML comments are stripped before injection, so maintainer notes cost no tokens. ([memory](https://code.claude.com/docs/en/memory#how-claude-md-files-load))
- Compaction: project-root CLAUDE.md is re-read from disk after `/compact`; nested files and path-scoped rules reload only when their files are touched again. You can add "When compacting, always preserve ..." instructions to CLAUDE.md. ([memory](https://code.claude.com/docs/en/memory#instructions-seem-lost-after-compact), [best-practices](https://code.claude.com/docs/en/best-practices#manage-context-aggressively))

### Where it lives and how it loads

| Scope | Location | Shared with |
|---|---|---|
| Managed policy | `C:\Program Files\ClaudeCode\CLAUDE.md` (Windows) | all users on machine |
| User | `~/.claude/CLAUDE.md` | you, all projects |
| Project | `./CLAUDE.md` or `./.claude/CLAUDE.md` | via source control |
| Local | `./CLAUDE.local.md` (add to `.gitignore`) | you, this project |

Source: [memory](https://code.claude.com/docs/en/memory#choose-where-to-put-claude-md-files).

- Load order: "Claude Code loads `CLAUDE.md` and `CLAUDE.local.md` from your current working directory and every directory above it." All are concatenated, ordered from filesystem root down, with `CLAUDE.local.md` appended after `CLAUDE.md` at each level. ([memory](https://code.claude.com/docs/en/memory#how-claude-md-files-load))
- Subdirectories: "Instead of loading them at launch, they are included when Claude reads files in those subdirectories." ([memory](https://code.claude.com/docs/en/memory#how-claude-md-files-load))
- Recommended two-level split for larger trees: root file for rules that apply everywhere, per-subdirectory file for that area's stack; both committed. ([large-codebases](https://code.claude.com/docs/en/large-codebases#layer-claude-md-files-by-directory))
- `.claude/rules/*.md`: discovered recursively; rules without `paths:` load at launch with the same priority as `.claude/CLAUDE.md`; rules with `paths:` globs load only when Claude reads matching files. `~/.claude/rules/` is the user-level equivalent, loaded before project rules. ([memory](https://code.claude.com/docs/en/memory#organize-rules-with-claude-rules))
- Per-directory CLAUDE.md vs path-scoped rule: the former is versioned next to the code and owned by that directory; the latter centralises everything in `.claude/rules/` and suits rules that apply to scattered paths. ([large-codebases](https://code.claude.com/docs/en/large-codebases#choose-between-per-directory-claude-md-and-path-scoped-rules))
- `claudeMdExcludes` (any settings layer) skips CLAUDE.md/rules files by absolute-path glob. ([memory](https://code.claude.com/docs/en/memory#exclude-specific-claude-md-files))
- Verify what loaded: `/context` lists Memory files; `/memory` opens them. ([memory](https://code.claude.com/docs/en/memory#view-and-edit-with-memory))

### `@` imports

- Syntax `@path/to/import`; relative paths resolve relative to the importing file; recursive imports allowed to "a maximum depth of four hops". Imports inside backticks or code fences are not expanded. ([memory](https://code.claude.com/docs/en/memory#import-additional-files))
- Imported files "are expanded and loaded into context at launch", so imports help organisation but "doesn't reduce context". ([memory](https://code.claude.com/docs/en/memory#my-claude-md-is-too-large))
- Imports resolving outside the working directory (e.g. `@~/.claude/my-project-instructions.md`) trigger a one-time approval dialog. ([memory](https://code.claude.com/docs/en/memory#import-additional-files))

### `/init`

- "Run `/init` to generate a starting CLAUDE.md automatically ... If a CLAUDE.md already exists, `/init` suggests improvements rather than overwriting it." It also reads Cursor and Copilot rule files. With `CLAUDE_CODE_NEW_INIT=1` it becomes interactive (CLAUDE.md, skills, hooks), also reads `AGENTS.md`, and can create a gitignored `CLAUDE.local.md`. ([memory](https://code.claude.com/docs/en/memory#set-up-a-project-claude-md), [AGENTS.md section](https://code.claude.com/docs/en/memory#agents-md))

### `.claude/settings.json`

- Files and precedence (high to low): managed, `claude --settings`, `.claude/settings.local.json`, `.claude/settings.json`, `~/.claude/settings.json`. List keys such as `permissions.allow` merge across layers. ([settings](https://code.claude.com/docs/en/settings))
- "Commit `.claude/settings.json` so everyone who clones the repository gets the same permissions, hooks, telemetry, and plugins." `.claude/settings.local.json` is "Personal overrides for one project"; Claude Code adds it to your global git excludes when it writes it, "if you create the file by hand, add it to `.gitignore` yourself". ([settings](https://code.claude.com/docs/en/settings))
- Settings are strict JSON (no comments, no trailing commas); a `$schema` line (`https://json.schemastore.org/claude-code-settings.json`) gives editor validation. Example from the docs:

```json
{
  "$schema": "https://json.schemastore.org/claude-code-settings.json",
  "permissions": {
    "allow": ["Bash(npm run lint)", "Bash(npm run test *)"],
    "deny": ["Read(./.env)", "Read(./.env.*)"]
  }
}
```
([settings](https://code.claude.com/docs/en/settings))

- `permissions.allow` rules from a committed project file apply only after the folder is trusted; `deny` and `ask` apply immediately. `permissions.defaultMode` values `auto`/`bypassPermissions` do not take effect from project or local files. ([settings](https://code.claude.com/docs/en/settings))
- `Read` deny rules keep generated/vendored content out of context. Recommended pattern ends `/**/*` so directories can still be listed: `"Read(./**/dist/**/*)"`. Deny rules cover built-in file tools and recognised Bash file commands (`cat`, `head`, `grep`, `find`) but "don't cover subprocesses that open files themselves". Content searches respect `.gitignore` by default. ([large-codebases](https://code.claude.com/docs/en/large-codebases#block-reads-of-generated-and-vendored-code))
- Hooks: configured under a `hooks` key in the same files; "Unlike CLAUDE.md instructions which are advisory, hooks are deterministic". Events include `PreToolUse`, `PostToolUse`, `Stop`, `SessionStart` (with a `compact` matcher to re-inject context after compaction), `Notification`, `ConfigChange`. Locations: `~/.claude/settings.json` (all projects), `.claude/settings.json` (committed), `.claude/settings.local.json`. ([hooks-guide](https://code.claude.com/docs/en/hooks-guide), [best-practices](https://code.claude.com/docs/en/best-practices#set-up-hooks))
- Example: a `PreToolUse` hook on `Bash` that rewrites `pytest` commands to pipe through `grep -A 5 -E '(FAIL|ERROR|error:)' | head -100`, "reducing context from tens of thousands of tokens to hundreds". ([costs](https://code.claude.com/docs/en/costs#offload-processing-to-hooks-and-skills))

### `.claude/skills/`

- Location: `.claude/skills/<name>/SKILL.md` (project), `~/.claude/skills/` (personal), nested `<subdir>/.claude/skills/`. Frontmatter: `name`, `description` (drives automatic invocation), `disable-model-invocation: true` (only you invoke; use for side effects), `user-invocable: false` (background knowledge), `allowed-tools`, `context: fork` + `agent`, `paths` (auto-load only for matching files). ([skills](https://code.claude.com/docs/en/skills), [large-codebases](https://code.claude.com/docs/en/large-codebases#add-per-directory-skills))
- Progressive disclosure: only descriptions load at startup; full content loads on invocation. Supporting files (`reference.md`, `scripts/`) live beside `SKILL.md`; keep `SKILL.md` under 500 lines. ([skills](https://code.claude.com/docs/en/skills))
- "Create a skill when you keep pasting the same multi-step instructions. When a CLAUDE.md section becomes a procedure rather than a fact, move it to a skill." Rules "load into context every session or when matching files are opened"; skills load only when invoked or judged relevant. ([skills](https://code.claude.com/docs/en/skills), [memory](https://code.claude.com/docs/en/memory#organize-rules-with-claude-rules))
- Dynamic context: `` !`git diff HEAD` `` in a skill body is executed before Claude sees the skill. ([skills](https://code.claude.com/docs/en/skills))

### `.claude/agents/`

- Subagent definitions are Markdown with frontmatter (`name`, `description`, `tools`, `model`, `permissionMode`, `memory`, `maxTurns`, `isolation: worktree`, `omitClaudeMd`). "Store project-specific subagents in `.claude/agents/` and check them into version control." ([sub-agents](https://code.claude.com/docs/en/sub-agents))
- A subagent gets its own system prompt, the task message, all CLAUDE.md levels and rules (unless `omitClaudeMd`), git status, preloaded skills; it does not get conversation history or the main auto memory. Built-in `Explore` and `Plan` skip CLAUDE.md to stay cheap. ([sub-agents](https://code.claude.com/docs/en/sub-agents))
- Use for "Running tests, fetching documentation, or processing log files" so verbose output stays out of the main context; reviewer subagents in a fresh context give an independent check of a diff against a plan file. ([costs](https://code.claude.com/docs/en/costs#delegate-verbose-operations-to-subagents), [best-practices](https://code.claude.com/docs/en/best-practices#add-an-adversarial-review-step))

### Workflow guidance relevant to repo structure

- "Explore first, then plan, then code": plan mode (`Shift+Tab` or `claude --permission-mode plan`), then implement, then commit. Skip planning when "you could describe the diff in one sentence." Plan files survive compaction: "Claude Code re-injects the plan file after each compaction." ([best-practices](https://code.claude.com/docs/en/best-practices#explore-first-then-plan-then-code), [large-codebases](https://code.claude.com/docs/en/large-codebases#scope-and-plan-changes-that-span-packages))
- "Give Claude a way to verify its work": tests, build exit code, a script that diffs output against a fixture. Gate with `/goal`, a `Stop` hook, or a verification subagent. ([best-practices](https://code.claude.com/docs/en/best-practices#give-claude-a-way-to-verify-its-work))
- Spec pattern: have Claude interview you, "write a complete spec to SPEC.md", then "start a fresh session to execute it." ([best-practices](https://code.claude.com/docs/en/best-practices#let-claude-interview-you))
- `/clear` between unrelated tasks; after two failed corrections, clear and rewrite the prompt. ([best-practices](https://code.claude.com/docs/en/best-practices#avoid-common-failure-patterns))
- Auto memory (`~/.claude/projects/<project>/memory/MEMORY.md`, first 200 lines / 25 KB loaded) is Claude's own notes, separate from CLAUDE.md, machine-local. ([memory](https://code.claude.com/docs/en/memory#auto-memory))

## 2. AGENTS.md

- The spec: "a **README for agents**: a dedicated, predictable place to provide the context and instructions to help AI coding agents work on your project." Plain Markdown, no required fields. Popular sections: project overview, build and test commands, code style, testing instructions, security considerations, PR guidelines. Nested files: "Agents automatically read the nearest file in the directory tree, so the closest one takes precedence"; user chat prompts override everything. Adopted by "over 60k open-source projects"; supported by Codex, Jules, Aider, Copilot, Cursor, Zed and others. ([agents.md](https://agents.md/))
- The GitHub repo README repeats the same framing and a sample file with "Dev environment tips", "Testing instructions", "PR instructions"; the README text I fetched does not name Claude Code among supporters nor state a maintainer. ([agentsmd/agents.md](https://github.com/agentsmd/agents.md))
- Claude Code's position: "Claude Code reads `CLAUDE.md`, not `AGENTS.md`. If your repository already uses `AGENTS.md` for other coding agents, create a `CLAUDE.md` that imports it." Documented file:

```markdown
@AGENTS.md

## Claude Code

Use plan mode for changes under `src/billing/`.
```
"A symlink also works ... On Windows, creating a symlink requires Administrator privileges or Developer Mode, so use the `@AGENTS.md` import instead." `/import` (v2.1.213+) can copy AGENTS.md content into CLAUDE.md one time. ([memory](https://code.claude.com/docs/en/memory#agents-md))

- Note the direction of precedence differs: AGENTS.md says the closest file wins; Claude Code concatenates all ancestors and appends closer files last (closer is read last, nothing is overridden). ([agents.md](https://agents.md/), [memory](https://code.claude.com/docs/en/memory#how-claude-md-files-load))

## 3. Matt Pocock's approach

All file references are to `github.com/mattpocock/skills` at commit `959a8e9` unless noted.

### File conventions the skills assume

- **`CONTEXT.md`** at repo root: a glossary and nothing else. "`CONTEXT.md` should be totally devoid of implementation details. Do not treat `CONTEXT.md` as a spec, a scratch pad, or a repository for implementation decisions." Format: `# {Context Name}`, one-line description, `## Language` with `**Term**:` one-to-two-sentence definitions and `_Avoid_:` synonyms; "Only include terms specific to this project's context." Multi-context repos use a root `CONTEXT-MAP.md` instead. Created lazily "when the first term is resolved". ([domain-modeling SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/SKILL.md), [CONTEXT-FORMAT.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/CONTEXT-FORMAT.md))
- **`docs/adr/NNNN-slug.md`**: "An ADR can be a single paragraph. The value is in recording *that* a decision was made and *why*." Offer one only when all three hold: hard to reverse, surprising without context, the result of a real trade-off. Optional `Status`, Considered Options, Consequences. Directory created lazily. ([ADR-FORMAT.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/domain-modeling/ADR-FORMAT.md))
- **`docs/agents/`**: output of `/setup-matt-pocock-skills`: `issue-tracker.md` (always), `domain.md` (always), `triage-labels.md` (only if `triage` is installed), plus an `## Agent skills` block in CLAUDE.md/AGENTS.md pointing at them. `domain.md` tells other skills to read `CONTEXT.md` and `docs/adr/` before exploring, to "proceed silently" if absent, and to "Flag ADR conflicts". ([setup SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/setup-matt-pocock-skills/SKILL.md), [domain.md template](https://github.com/mattpocock/skills/blob/main/skills/engineering/setup-matt-pocock-skills/domain.md), [aihero docs](https://www.aihero.dev/skills-setup-matt-pocock-skills))
- **`.scratch/`** local issue tracker ("good for solo projects or repos without a remote"): `.scratch/<feature-slug>/spec.md`, `.scratch/<feature-slug>/issues/NN-<slug>.md` with `Status:` and `Blocked by:` lines, `map.md` for wayfinder. ([issue-tracker-local.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/setup-matt-pocock-skills/issue-tracker-local.md))
- CLAUDE.md vs AGENTS.md selection: "If `CLAUDE.md` exists, edit it. Else if `AGENTS.md` exists, edit it. If neither exists, ask the user." Known gap for Codex users; workaround is to keep one canonical and make the other a pointer. Preferences go "in your `CLAUDE.md` as plain instructions" because "Config is death." ([setup SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/setup-matt-pocock-skills/SKILL.md), [aihero docs](https://www.aihero.dev/skills-setup-matt-pocock-skills))
- His own repo: `AGENTS.md` is a git symlink (mode 120000) to `CLAUDE.md`; agent-facing reference docs live in `.agents/` (`writing-docs.md`, `invocation.md`, `adr/`) and are reached from CLAUDE.md by relative links; `CONTEXT.md` at root follows the glossary format. ([repo root](https://github.com/mattpocock/skills), [CLAUDE.md](https://github.com/mattpocock/skills/blob/main/CLAUDE.md), [CONTEXT.md](https://github.com/mattpocock/skills/blob/main/CONTEXT.md))

### `writing-for-agents` (how to write CLAUDE.md, skills, any agent doc)

- Context pointer: "a reference held in the agent's context that names some out-of-context material and encodes the condition for reaching it ... a line in `AGENTS.md` naming a doc is the same object." Its wording decides whether the agent reaches the target; "sharpen the wording first, and inline the material only if sharpening fails."
- Two loads: **context load** (every always-loaded line costs every turn) vs **cognitive load** (the human as index). Information hierarchy: in-file steps, in-file reference, disclosed reference behind a pointer. "Branching is the cleanest disclosure test: inline what every branch needs, and push behind a pointer what only some branches reach."
- Pruning: single source of truth; "The environment is a source of truth too (`package.json` scripts, config files, the directory layout, `--help` output), and a document that restates it is a cache"; cache only "the unwritten convention, the reason behind a choice, the gotcha no config confesses". Delete no-ops (instructions the model already obeys). Prefer positive phrasing over negation; "A prohibition earns its place only as a hard guardrail you cannot phrase positively; even then, pair it with the positive target." Steps end on a checkable completion criterion. ([writing-for-agents SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md))
- Docs page FAQ: "`CLAUDE.md` loads into every session unconditionally; material behind a pointer costs only the pointer's own line until it fires. Anything that applies in one context out of ten is paying context load the nine other times." ([aihero writing-for-agents](https://www.aihero.dev/skills-writing-for-agents))

### `research`, `tdd`, `grilling`, `handoff`

- `research`: background agent, "primary sources (official docs, source code, specs, first-party APIs)", one cited Markdown file saved "where the repo already keeps such notes". Docs page: community consensus is "ADRs yes. Everything else archive or delete after done"; "A research file records what was true on the day it was written, so a stale one is worse than none"; nothing auto-loads a past research file, it must be pointed at deliberately. ([research SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/research/SKILL.md), [aihero research](https://www.aihero.dev/skills-research))
- `tdd`: read `CONTEXT.md` so test names match domain vocabulary; test only at "pre-agreed seams" confirmed with the user; vertical slices ("one test → one implementation → repeat"); "Refactoring is not part of the loop." ([tdd SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/SKILL.md))
- `grilling`: interview in rounds over a "design tree"; facts are looked up by subagents, decisions belong to the user; done when the frontier is empty. ([grilling SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/productivity/grilling/SKILL.md))
- `handoff`: compacts a session into a handoff doc saved to the OS temp dir, not the workspace; "Do not duplicate content already captured in other artifacts (specs, plans, ADRs, issues, commits, diffs). Reference them by path." ([handoff SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/productivity/handoff/SKILL.md))
- `implement`: "Use /tdd where possible ... Run typechecking regularly, single test files regularly, and the full test suite once at the end. Once done, use /code-review." ([implement SKILL.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/implement/SKILL.md))

### Other public writing

- "My AGENTS.md file for building plans you actually read": two rules to paste into CLAUDE.md or AGENTS.md: "Make the plan extremely concise. Sacrifice grammar for the sake of concision." and "At the end of each plan, give me a list of unresolved questions to answer, if any." The post uses the two filenames interchangeably. ([aihero post](https://www.aihero.dev/my-agents-md-file-for-building-plans-you-actually-read))
- Not verifiable: his X posts (HTTP 402 on fetch) and the aihero "AI coding dictionary" AGENTS.md entry (404). Nothing from those is cited here.

## 4. Other primary sources on agentic repo structure

### Anthropic

- The engineering post `anthropic.com/engineering/claude-code-best-practices` now returns a 308 redirect to `code.claude.com/docs/en/best-practices`; the docs page is the canonical version and is what section 1 cites. ([redirect observed 2026-09-16](https://www.anthropic.com/engineering/claude-code-best-practices))
- "Effective context engineering for AI agents": context is a finite "attention budget" subject to "context rot"; system prompts should sit at the "right altitude" ("specific enough to guide behavior effectively, yet flexible enough to provide the model with strong heuristics"). Just-in-time retrieval: keep "lightweight identifiers (file paths, stored queries, web links, etc.)" and load on demand; Claude Code is cited as the hybrid: CLAUDE.md dropped into context up front, then "Bash commands like head and tail to analyze large volumes of data without ever loading the full data objects into context." Long-horizon techniques: compaction, "structured note-taking" persisted outside the context window, and sub-agents returning "condensed, distilled summary of its work (often 1,000-2,000 tokens)". ([effective-context-engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents))

### HumanLayer, "Advanced Context Engineering for Coding Agents"

- "frequent intentional compaction": "designing your ENTIRE WORKFLOW around context management, and keeping utilization in the 40%-60% range". Context priorities: correctness, completeness, size, trajectory; worst failures in order: "Incorrect Information, Missing Information, Too much Noise". ([ace-fca.md](https://github.com/humanlayer/advanced-context-engineering-for-coding-agents/blob/main/ace-fca.md))
- Intentional compaction prompt: "Write everything we did so far to progress.md, ensure to note the end goal, the approach we're taking, the steps we've done so far, and the current failure we're working on". Commit messages also work as compaction. ([ace-fca.md](https://github.com/humanlayer/advanced-context-engineering-for-coding-agents/blob/main/ace-fca.md))
- Three-step flow: **Research** (map the codebase; subagents), **Plan** (exact steps, files, "being super precise about the testing / verification steps in each phase"), **Implement** ("For complex work, I'll often compact the current status back into the original plan file after each implementation phase is verified"). Worktrees are only needed for the implement step. Human review of research and plans is the leverage point: "a bad line of research ... could land you with thousands of bad lines of code." ([ace-fca.md](https://github.com/humanlayer/advanced-context-engineering-for-coding-agents/blob/main/ace-fca.md))
- Their prompts encode file conventions: plans at `thoughts/shared/plans/YYYY-MM-DD-ENG-XXXX-description.md` with Overview, Current State, Desired End State, "What We're NOT Doing", phases, and success criteria split into "Automated Verification" (commands) and "Manual Verification"; research at `thoughts/shared/research/YYYY-MM-DD-...md` with frontmatter (`date`, `git_commit`, `branch`, `topic`, `tags`, `status`) and the rule "Document what IS, not what SHOULD BE". ([create_plan.md](https://github.com/humanlayer/humanlayer/blob/main/.claude/commands/create_plan.md), [research_codebase.md](https://github.com/humanlayer/humanlayer/blob/main/.claude/commands/research_codebase.md))

## 5. ML / Kaggle research code with agents

**No primary source addresses Claude Code (or any coding agent) specifically for Kaggle/ML research repositories.** Web search surfaces only secondary blog posts, which are excluded. What follows are (a) primary facts about tool behaviour and (b) primary ML-repo conventions that are agent-agnostic, then clearly labelled opinion.

Facts:

- Notebooks: the Read tool returns `.ipynb` "all cells with their outputs, including code, markdown, and visualizations" and "refuses to read a notebook file over 100 MB". `NotebookEdit` edits one cell at a time by `cell_id`; permission rules use the `Edit(...)` path form, e.g. `Edit(notebooks/**)`. Implication: a notebook with embedded image outputs is loaded whole into context on every read. ([tools-reference](https://code.claude.com/docs/en/tools-reference))
- Large data: content searches respect `.gitignore`; `Read(...)` deny rules block opening checked-in or on-disk paths (`cache/`, `checkpoints/`); a `PreToolUse` hook can rewrite `pytest`/training commands to filter output. Verbose runs belong in subagents. ([large-codebases](https://code.claude.com/docs/en/large-codebases#block-reads-of-generated-and-vendored-code), [costs](https://code.claude.com/docs/en/costs#offload-processing-to-hooks-and-skills))
- Just-in-time retrieval with `head`/`tail` rather than loading data objects is Anthropic's stated pattern for large data. ([effective-context-engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents))
- Cookiecutter Data Science opinions (the de-facto ML repo template, agent-agnostic): "Don't ever edit your raw data"; treat the pipeline as a DAG; "Source code is superior for replicability ... Notebooks enable rapid iteration during exploration, but refactored code belongs in modules"; "By default, the `data/` folder is included in the `.gitignore` file"; secrets in `.env`, excluded from git; pin the environment. ([CCDS opinions](https://cookiecutter-data-science.drivendata.org/opinions/))
- Verification loop: Claude Code's guidance to give Claude "a check it can run" applies directly; in ML that check is a fast smoke test (tiny subset, one step) plus a submission-format validator. ([best-practices](https://code.claude.com/docs/en/best-practices#give-claude-a-way-to-verify-its-work))

**[opinion]** Derived from the above, not from any source about Kaggle:

- Keep logic in `src/<pkg>/` and make notebooks thin (imports + calls), so agents edit `.py` files with Edit/Grep and never need to read notebook outputs. Strip outputs before commit (the Read-tool behaviour makes output-laden notebooks a context cost).
- One YAML config per run; the config plus commit hash is the experiment identity. This is the "environment as source of truth" idea from `writing-for-agents`: CLAUDE.md should point at `configs/` rather than restate hyperparameters.
- One short Markdown note per experiment (`docs/experiments/NNN-slug.md`: config, CV, LB, what changed) is a structured-note-taking artefact in Anthropic's sense; it is what a fresh session reads instead of the training log.
- `.gitignore` the data, cache, checkpoints, submissions and any `*.npy|*.pt|*.dcm`; pair with `Read(...)` deny rules for the same directories so the agent cannot open them even when they exist on disk.
- Pipe training output to a log file and let Claude `tail`/`grep` it; never run a multi-hour training loop in the foreground of a Claude session.

## Recommended structure for this repo (recommendation, not a source)

The repo already follows most of this (root `CLAUDE.md` at 49 lines, `CONTEXT.md`, `docs/adr/`, `docs/PLAN.md`, `.claude/settings.json` with `Read` denies, `.scratch/` gitignored). Proposed target state; items marked (new) do not exist yet.

```
RSNA/
  CLAUDE.md                     # <200 lines: hard rules, two environments, pointers. Keep as is.
  CLAUDE.local.md               # (optional, gitignored) personal notes, e.g. token paths
  CONTEXT.md                    # glossary only (Study / Series / Slice / Finding / Cache)
  README.md                     # for humans
  .gitignore                    # data, cache, checkpoints, submissions, .scratch, *.local.*
  .claude/
    settings.json               # committed: allow list, Read denies, hooks (below)
    settings.local.json         # gitignored: personal allows
    rules/                      # (new) path-scoped rules, e.g.
      inference.md              #   paths: ["src/rsna/infer/**", "notebooks/submission*.ipynb"]
                                #   -> Kaggle constraints (no internet, 9 h, notebook-only)
      preprocess.md             #   paths: ["src/rsna/preprocess/**", "scripts/preprocess*"]
                                #   -> Z: rules, manifest-only path building
    skills/                     # (new) procedures, loaded on demand
      run-experiment/SKILL.md   #   config -> run in container -> write docs/experiments note
      validate-submission/SKILL.md  # check header/rows against sample_submission.csv
      smoke-test/SKILL.md       #   tiny-subset end-to-end check before a long run
    agents/                     # (new, optional)
      log-reader.md             #   read-only subagent: tail/grep training logs, return summary
  docs/
    PLAN.md                     # living plan: state, next steps, unresolved questions
    environment.md              # machine facts (already exists)
    competition/                # rules, sample_submission.csv
    adr/NNNN-slug.md            # 1-3 sentence ADRs, only for hard-to-reverse decisions
    experiments/NNN-slug.md     # one note per run: config, commit, CV, LB, what changed
    research/*.md               # short-lived cited notes (this file); archive when stale
    agents/                     # (new, if /setup-matt-pocock-skills is run) issue-tracker.md, domain.md
    handoffs/                   # (new, optional) progress.md-style compaction notes per session
  configs/                      # one YAML per run; paths.yaml for per-OS paths
  src/rsna/                     # all logic; data / preprocess / models / train / infer
  scripts/                      # thin CLI entrypoints
  tests/                        # fast unit tests + smoke test on synthetic tensors
  notebooks/                    # exploration + Kaggle submission notebook; outputs stripped
  env/windows-prep/, env/docker/
  cache/, checkpoints/, submissions/   # gitignored, Read-denied
  .scratch/                     # gitignored local issue tracker (specs, tickets)
```

Concrete additions to `.claude/settings.json` (recommendation):

```json
{
  "$schema": "https://json.schemastore.org/claude-code-settings.json",
  "permissions": {
    "allow": ["Bash(git status*)", "Bash(git diff*)", "Bash(git log*)",
              "Bash(python -m pytest*)", "Bash(ruff *)"],
    "deny": ["Read(./cache/**/*)", "Read(./checkpoints/**/*)", "Read(./submissions/**/*)",
             "Read(//Z:/**)", "Read(./**/*.npy)", "Read(./**/*.dcm)", "Bash(rm -rf *)"]
  },
  "hooks": {
    "SessionStart": [{"matcher": "compact", "hooks": [{"type": "command",
      "command": "echo 'Re-read CLAUDE.md hard rules and docs/PLAN.md before continuing.'"}]}]
  }
}
```
Rationale: `/**/*` suffix keeps directories listable ([large-codebases](https://code.claude.com/docs/en/large-codebases#block-reads-of-generated-and-vendored-code)); the compact hook re-injects the plan pointer ([hooks-guide](https://code.claude.com/docs/en/hooks-guide)). Consider a `PreToolUse` Bash hook that appends `2>&1 | tail -50` to `python scripts/train*` commands, following the docs' pytest-filter example ([costs](https://code.claude.com/docs/en/costs#offload-processing-to-hooks-and-skills)).

Session workflow (recommendation, from sections 1 and 4): plan mode to research and write a plan into `.scratch/<feature>/spec.md` or `docs/PLAN.md`; fresh session to implement with the plan as the first `@` reference; delegate log reading and test runs to subagents; after each verified phase, compact status back into the plan file; `/clear` between unrelated tasks; ADR only when a decision is hard to reverse and surprising; delete or archive research notes once acted on.

CLAUDE.md maintenance (recommendation): keep it under 200 lines; run `/doctor` for trim proposals; move the "Working conventions" that are procedures (submission validation, pre-run checklist) into the skills above and leave one-line pointers; move Kaggle inference constraints into a path-scoped rule so they load only when inference code is touched.
