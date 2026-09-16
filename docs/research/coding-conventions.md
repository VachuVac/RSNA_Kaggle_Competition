# Research: what a Python coding-conventions document should contain for Claude Code

Date: 2026-09-16. Scope: solo PyTorch research repo (Kaggle medical imaging, ~5 week deadline), agent = Claude Code.
Sources are primary only: Claude Code docs (`code.claude.com/docs`), Anthropic engineering, Matt Pocock's `skills`
(read from the installed plugin cache, `mattpocock-skills` v1.2.3, commit `3cca18b`), PEP 8 / 257 / 484 / 604, the
Google Python Style Guide, Ruff docs (0.16.0), PyTorch 2.14 docs, Lightning style guide (repo `.rst`), Hydra and
OmegaConf docs, pytest docs, John Ousterhout's own `aposd-vs-clean-code` repo. Where a claim is my opinion rather than
a sourced fact it is marked **[opinion]**. Items I could not fetch before the session limit are marked **[not fetched]**.

## Summary

- A conventions file helps only for rules "that differ from defaults"; the docs explicitly exclude "Standard language conventions Claude already knows" and "Self-evident practices like 'write clean code'". Test per line: "Would removing this cause Claude to make mistakes?" ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md))
- Style that must happen every time belongs in a hook, not prose: "Unlike CLAUDE.md instructions which are advisory, hooks are deterministic"; the docs' own example is a `PostToolUse` `Edit|Write` hook running a formatter. "If Claude already does something correctly without the instruction, delete it or convert it to a hook." ([best-practices](https://code.claude.com/docs/en/best-practices#set-up-hooks), [hooks-guide](https://code.claude.com/docs/en/hooks-guide#auto-format-code-after-edits))
- Location: `.claude/rules/*.md` with `paths:` frontmatter load "only when Claude works with matching files"; the docs' own example tree has `rules/code-style.md` and `rules/testing.md`. Keep every file under 200 lines. ([memory](https://code.claude.com/docs/en/memory#organize-rules-with-claude-rules))
- Pocock: every always-loaded line is "context load"; prune "no-ops" (instructions the model already obeys), state the positive target rather than a prohibition, keep a single source of truth, and do not restate what the environment (config files, `--help`) already says. His `retro` stub says CLAUDE.md should be "used incredibly sparingly, usually only for navigation pointers", and coding standards are the reviewer agent's job. ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md), [retro](https://github.com/mattpocock/skills/blob/main/skills/in-progress/retro/SKILL.md))
- Pocock's design vocabulary: deep module = "a lot of behaviour behind a small interface, placed at a clean seam, testable through that interface"; "Accept dependencies, don't create them"; "Return results, don't produce side effects"; "The interface is the test surface"; "One adapter means a hypothetical seam. Two adapters means a real one." ([codebase-design](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/SKILL.md))
- Ruff 0.16.0 enables 413 rules by default (import sorting `I001`, bugbear `B`, `SIM`, `UP`, `RUF`, ...) but not `E501`, `D`, `ANN`, `ERA`, `TD`, `N8xx`; those need `extend-select`. `ruff format` is a Black drop-in and does not sort imports. Anything Ruff enforces need not appear in prose. ([default-rules](https://docs.astral.sh/ruff/default-rules/), [CHANGELOG 0.16.0](https://github.com/astral-sh/ruff/blob/main/CHANGELOG.md), [formatter](https://docs.astral.sh/ruff/formatter/))
- Comments: PEP 8 "Inline comments are unnecessary and in fact distracting if they state the obvious"; Google 3.8.5 "never describe the code. Assume the person reading the code knows Python (though not what you're trying to do) better than you do"; Ousterhout: comments capture "why something is being done, or the overall idea", and "without comments there is no way to have abstraction or modularity". None of them says code should have no comments. ([PEP 8](https://peps.python.org/pep-0008/#inline-comments), [Google](https://google.github.io/styleguide/pyguide.html#385-block-and-inline-comments), [Ousterhout](https://github.com/johnousterhout/aposd-vs-clean-code/blob/main/README.md))
- PyTorch: seed `torch`, `random`, `numpy`; DataLoader workers duplicate non-torch seeds unless `worker_init_fn` reseeds; `cudnn.benchmark = False` + `use_deterministic_algorithms(True)` for determinism; save `state_dict` in a dict with epoch and optimizer; call `model.eval()` before inference. ([randomness](https://docs.pytorch.org/docs/2.14/notes/randomness.html), [data](https://docs.pytorch.org/docs/2.14/data.html), [saving](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html))
- No primary source specifies tensor-shape comment syntax; shape annotations are **[opinion]** derived from Google's "Non-obvious ones get comments at the end of the line" and Ousterhout's "information ... couldn't be represented in the code".

## 1. Claude Code docs and Anthropic on conventions for agents

### Does a conventions file help, and what belongs in it

- CLAUDE.md's stated use is "Coding standards, workflows, project architecture"; add to it when "Claude makes the same mistake a second time" or "A code review catches something Claude should have known about this codebase". Keep it to "facts Claude should hold in every session: build commands, conventions, project layout, 'always do X' rules." ([memory](https://code.claude.com/docs/en/memory#when-to-add-to-claude-md))
- Include / exclude table: include "Code style rules that differ from defaults", "Testing instructions and preferred test runners", "Common gotchas or non-obvious behaviors"; exclude "Standard language conventions Claude already knows", "Anything Claude can figure out by reading code", "Information that changes frequently", "Self-evident practices like 'write clean code'". ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md))
- The docs' own example conventions block is four bullets: "Use ES modules (import/export) syntax, not CommonJS (require)", "Destructure imports when possible", "Be sure to typecheck when you're done making a series of code changes", "Prefer running single tests, and not the whole test suite, for performance". ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md))
- Specificity: "Use 2-space indentation" instead of "Format code properly"; "Run `npm test` before committing" instead of "Test your changes". Conflicting rules: "Claude may pick one arbitrarily." ([memory](https://code.claude.com/docs/en/memory#write-effective-instructions))
- Failure mode: "The over-specified CLAUDE.md ... Claude ignores half of it because important rules get lost in the noise. Fix: Ruthlessly prune. If Claude already does something correctly without the instruction, delete it or convert it to a hook." ([best-practices](https://code.claude.com/docs/en/best-practices#avoid-common-failure-patterns))
- `/doctor` "cuts content Claude can derive from the codebase ... and keeps pitfalls, rationale, and conventions that differ from tool defaults." ([memory](https://code.claude.com/docs/en/memory#my-claude-md-is-too-large))

### Where it should live

- `.claude/rules/`: "Each file should cover one topic, with a descriptive filename like `testing.md` or `api-design.md`." Example tree: `rules/code-style.md`, `rules/testing.md`, `rules/security.md`. "Rules without `paths` frontmatter are loaded at launch with the same priority as `.claude/CLAUDE.md`." Path-scoped rules "trigger when Claude reads files matching the pattern, not on every tool use." ([memory](https://code.claude.com/docs/en/memory#organize-rules-with-claude-rules))
- Size: "target under 200 lines per CLAUDE.md file. Longer files consume more context and reduce adherence. If your instructions are growing large, use path-scoped rules so instructions load only when Claude works with matching files." `@` imports "still load and enter the context window at launch", so they do not save context. ([memory](https://code.claude.com/docs/en/memory#write-effective-instructions))
- Rules vs skills: "Rules load into context every session or when matching files are opened. For task-specific instructions ... use skills instead." ([memory](https://code.claude.com/docs/en/memory#organize-rules-with-claude-rules))
- Path-scoped rules reload after `/compact` only "as Claude reads files they apply to"; the project-root CLAUDE.md is re-read. ([memory](https://code.claude.com/docs/en/memory#instructions-seem-lost-after-compact))

### What to enforce with hooks / linters instead

- "Claude treats them as context, not enforced configuration. To block an action regardless of what Claude decides, use a PreToolUse hook instead." Managed-settings table: "Code style and quality guidelines" go in CLAUDE.md, while blocking goes in settings. ([memory](https://code.claude.com/docs/en/memory#claude-md-vs-auto-memory))
- "If the instruction is something that must run at a specific point, such as before every commit or after each file edit, write it as a hook instead." ([memory](https://code.claude.com/docs/en/memory#claude-isnt-following-my-claude-md))
- Documented auto-format hook: `PostToolUse` with matcher `Edit|Write`, command `jq -r '.tool_input.file_path' | xargs npx prettier --write`. "To reformat a specific file however it changes, including when a Bash command rewrites it, use a FileChanged hook instead." Exit code 2 from a hook blocks and feeds stderr back to Claude on some events. ([hooks-guide](https://code.claude.com/docs/en/hooks-guide#auto-format-code-after-edits))
- Verification: "a linter" is listed among checks Claude can run; a `Stop` hook can gate the turn until a check passes (cap 8 consecutive blocks). ([best-practices](https://code.claude.com/docs/en/best-practices#give-claude-a-way-to-verify-its-work))

### Anthropic context engineering

- "the smallest possible set of high-signal tokens that maximize the likelihood of some desired outcome"; "the minimal set of information that fully outlines your expected behavior"; against "hardcoding complex, brittle logic in their prompts"; "examples are the 'pictures' worth a thousand words" rather than "a laundry list of edge cases". ([effective-context-engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents))

## 2. Matt Pocock's skills

### `codebase-design` (deep modules, seams, testability)

- Aim: "a lot of behaviour behind a small interface, placed at a clean seam, testable through that interface ... leverage for callers, locality for maintainers, and testability for everyone."
- Interface is "everything a caller must know to use the module correctly: the type signature, but also invariants, ordering constraints, error modes, required configuration, and performance characteristics."
- Principles: "Depth is a property of the interface, not the implementation." "The deletion test. Imagine deleting the module. If complexity vanishes, it was a pass-through." "The interface is the test surface." "One adapter means a hypothetical seam. Two adapters means a real one. Don't introduce a seam unless something actually varies across it."
- Testability: "Accept dependencies, don't create them." "Return results, don't produce side effects." "Small surface area. Fewer methods = fewer tests needed."
- Rejected: Ousterhout's depth-as-line-ratio ("rewards padding the implementation").
- `DEEPENING.md`: dependency categories (in-process, local-substitutable, remote-owned, true external); "replace, don't layer" tests; "Tests should survive internal refactors ... If a test has to change when the implementation changes, it's testing past the interface."
- "AI-navigable" appears only in the description and in `improve-codebase-architecture` ("The aim is testability and AI-navigability"); the friction questions there: "Where does understanding one concept require bouncing between many small modules?", "Where have pure functions been extracted just for testability, but the real bugs hide in how they're called (no locality)?" ([codebase-design](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/SKILL.md), [DEEPENING.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/codebase-design/DEEPENING.md), [improve-codebase-architecture](https://github.com/mattpocock/skills/blob/main/skills/engineering/improve-codebase-architecture/SKILL.md))

### `writing-for-agents` (how to phrase conventions)

- "Context load is the cost of always-loaded material on the agent's window ... spending tokens and attention whether or not it fires."
- Leading words: "a compact concept already living in the model's pretraining ... Repeated as a token, never as a sentence"; e.g. "fast, deterministic, low-overhead" → *tight*.
- Negation: "steering by prohibition drags the forbidden behaviour into context and makes it more available ... Prompt the positive: state the target behaviour ('write one-line comments') so the banned one is never spoken. A prohibition earns its place only as a hard guardrail you cannot phrase positively; even then, pair it with the positive target."
- Pruning: "single source of truth"; "The environment is a source of truth too (`package.json` scripts, config files, the directory layout, `--help` output), and a document that restates it is a cache ... Cache what the agent cannot find by looking: the unwritten convention, the reason behind a choice, the gotcha no config confesses."
- No-ops: "an instruction the model already obeys by default pays load to say nothing. The test (does it change behaviour versus the default?) is model-relative ... When a sentence fails, delete the whole sentence." Weak leading words (*be thorough*) are no-ops too.
- Steps end on a "completion criterion" that is "checkable and exhaustive". ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md))

### `tdd` and `code-review` conventions on tests and standards

- "Tests verify behavior through public interfaces, not implementation details. Code can change entirely; tests shouldn't." "Test only at pre-agreed seams." Anti-patterns: implementation-coupled, tautological ("Expected values must come from an independent source of truth: a known-good literal, a worked example, the spec"), horizontal slicing. "One logical assertion per test." "Describes WHAT, not HOW." Test names match `CONTEXT.md` vocabulary. Mock "at system boundaries only: External APIs, Databases (sometimes), Time/randomness, File system (sometimes)"; never "Your own classes/modules". ([tdd](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/SKILL.md), [tests.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/tests.md), [mocking.md](https://github.com/mattpocock/skills/blob/main/skills/engineering/tdd/mocking.md))
- `code-review` reads "Anything in the repo that documents how code should be written, such as `CODING_STANDARDS.md` or `CONTRIBUTING.md`", applies a Fowler smell baseline, and instructs: "skip anything tooling already enforces." ([code-review](https://github.com/mattpocock/skills/blob/main/skills/engineering/code-review/SKILL.md))
- `retro` (stub): "`CLAUDE.md`/`AGENTS.md` ... should be used incredibly sparingly, usually only for navigation pointers"; "the review agent should be responsible for imposing coding standards, not the implementation agent"; look for "No-ops: instructions in steering files that don't modify the agent's behavior." ([retro](https://github.com/mattpocock/skills/blob/main/skills/in-progress/retro/SKILL.md))

## 3. Python style authorities

- PEP 8: "Consistency within a project is more important. Consistency within one module or function is the most important." Line length 79, docstrings/comments 72, "okay to increase the line length limit up to 99 characters" by team agreement. Imports grouped stdlib / third-party / local with blank lines, "Absolute imports are recommended". Naming: modules lowercase, classes CapWords, functions/variables `lowercase_with_underscores`, constants `UPPER_CASE`, `_single_leading_underscore` internal. "Function annotations should use PEP 484 syntax". ([PEP 8](https://peps.python.org/pep-0008/))
- PEP 257: "All modules should normally have docstrings, and all functions and classes exported by a module should also have docstrings." One-liner is "a phrase ending in a period" that "prescribes the function or method's effect as a command", and "should NOT be a 'signature' reiterating the function/method parameters." Multi-line: summary, blank line, then arguments, return values, side effects, exceptions, restrictions. ([PEP 257](https://peps.python.org/pep-0257/))
- PEP 484: "Python will remain a dynamically typed language, and the authors have no desire to ever make type hints mandatory, even by convention." Nothing about array shapes. PEP 604: `X | Y` for `Union`, `int | None` for `Optional`, Python 3.10+. ([PEP 484](https://peps.python.org/pep-0484/), [PEP 604](https://peps.python.org/pep-0604/))
- Google guide: 3.8.3 "A docstring is mandatory for every function that has one or more of the following properties: being part of the public API, nontrivial size, non-obvious logic"; "A docstring should give enough information to write a call to the function without reading the function's code ... generally not its implementation details"; descriptive or imperative style "consistent within a file". 3.8.2 "Files should start with a docstring describing the contents and usage of the module." 3.8.2.1 "Test modules do not require module level docstrings ... A docstring that only repeats class or method name should be omitted." 2.21 "You are strongly encouraged to enable Python type analysis when updating code. When adding or modifying public APIs, include type annotations"; "You are not required to annotate all the functions in a module. At least annotate your public APIs ... Annotate code that is hard to understand." 2.5 "Avoid mutable global state ... Module-level constants are permitted and encouraged." 2.2 "Use `import` statements for packages and modules only, not for individual types, classes, or functions." 3.2 "Maximum line length is 80 characters." 3.12 `# TODO: crbug.com/192795 - Investigate cpufreq optimizations.` ([Google pyguide](https://google.github.io/styleguide/pyguide.html))
- Ruff: 0.16.0 (2026-07-23) "enables a much larger set of rules by default (413, up from 59)" and dropped E401/E402/E7xx/E741/F403/F405 from defaults. Default set includes `I001` (import sorting), `B006` (mutable default), `UP007` (`X | Y`), `RUF100`, `SIM`, `PT`, `PTH`, `RET`, `TRY`, `PERF`; **not** included: `E501`, `W505`, `D1xx`/`D2xx`/`D4xx` (except `D419`), `ANN`, `ERA001`, `TD002/TD003`, `T201`, `N802`, `PLR2004`, `PLR0913`, `TID252`, `NPY002`. `lint.pydocstyle.convention = "google"` disables incompatible D rules. `ruff format` is "a drop-in replacement for Black", ">99.9% of lines are formatted identically", "does not sort imports" (run `ruff check --select I --fix` first). Defaults `line-length = 88`, `quote-style = "double"`; only "safe" fixes apply by default. Default-set changes bump the minor version. ([default-rules](https://docs.astral.sh/ruff/default-rules/), [CHANGELOG](https://github.com/astral-sh/ruff/blob/main/CHANGELOG.md), [rules](https://docs.astral.sh/ruff/rules/), [settings](https://docs.astral.sh/ruff/settings/), [formatter](https://docs.astral.sh/ruff/formatter/), [linter](https://docs.astral.sh/ruff/linter/), [versioning](https://docs.astral.sh/ruff/versioning/))

Consequence: line length, import order and grouping, quote style, indentation, naming (with `N`), docstring presence and format (with `D` + convention), annotation presence (with `ANN`), commented-out code (`ERA`), TODO format (`TD`), `print` (`T20`), mutable defaults and most bug-prone idioms are all machine-enforced once selected, so none of them needs a sentence in the conventions file.

## 4. PyTorch / ML research conventions from the authorities themselves

- Reproducibility: "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms." Seed all three RNGs (`torch.manual_seed`, `random.seed`, `np.random.seed`). `torch.use_deterministic_algorithms(True)` makes PyTorch "use deterministic algorithms instead of nondeterministic ones where available"; `torch.backends.cudnn.benchmark = False` "causes cuDNN to deterministically select an algorithm, possibly at the cost of reduced performance." DataLoader: pass `worker_init_fn=seed_worker` and `generator=g` (documented `seed_worker` reseeds numpy and random from `torch.initial_seed() % 2**32`). `CUBLAS_WORKSPACE_CONFIG` **[not verified in fetched text]**. ([randomness](https://docs.pytorch.org/docs/2.14/notes/randomness.html))
- `torch.utils.data`: map-style dataset "implements the `__getitem__()` and `__len__()` protocols". "By default, each worker will have its PyTorch seed set to `base_seed + worker_id`" but "seeds for other libraries may be duplicated upon initializing workers". Windows: spawn is default, so "Wrap most of you main script's code within `if __name__ == '__main__':`" and declare `collate_fn`, `worker_init_fn`, dataset code "as top level definitions". `pin_memory=True` "enables faster data transfer to CUDA-enabled GPUs." ([data](https://docs.pytorch.org/docs/2.14/data.html))
- Checkpoints: "Saving the model's `state_dict` ... is the recommended method"; ".pt or .pth"; general checkpoint is a dict with `epoch`, `model_state_dict`, `optimizer_state_dict`, `loss`; "you must call `model.eval()` ... before running inference"; use `map_location` across devices. ([saving_loading_models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html))
- Lightning style guide (first-party, in the repo): goal "readability and reproducibility"; "A Lightning module should be self-contained ... 'Can someone drop this file into a Trainer without knowing anything about the internals?'"; init takes typed hyperparameters with defaults ("they know the value type, and the model has a sensible default"); "use forward for inference/predictions and keeping training_step independent"; DataModule decouples "data-related hooks from the LightningModule". ([style_guide.rst](https://github.com/Lightning-AI/pytorch-lightning/blob/master/docs/source-pytorch/starter/style_guide.rst))
- Hydra: "Hierarchical configuration composable from multiple sources", "Configuration can be specified or overridden from the command line", `@hydra.main(config_path, config_name)` with `DictConfig`, `python my_app.py db.user=root`. OmegaConf: `OmegaConf.load`, `merge(base, model, optimizer, dataset)`, `from_cli`, structured (dataclass) configs give "static and runtime type safety", `"???"` marks mandatory values, `to_yaml` for dumping. ([hydra intro](https://hydra.cc/docs/intro/), [omegaconf usage](https://omegaconf.readthedocs.io/en/latest/usage.html))
- pytest: discovery `test_*.py` / `*_test.py`, `test`-prefixed functions, `Test`-prefixed classes "without an `__init__` method"; "Putting tests into an extra directory outside your actual application code ... (often a good idea)"; `src` layout "strongly suggested"; "For new projects, we recommend to use `importlib`" import mode; fixture scopes `function` (default), `class`, `module`, `package`, `session`. ([goodpractices](https://docs.pytest.org/en/stable/explanation/goodpractices.html), [fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html))

No primary source among these prescribes tensor-shape comments, a naming scheme for tensors, or "config-driven runs" as a rule; Hydra/OmegaConf and Lightning describe their mechanisms, from which the convention follows **[opinion]**.

## 5. Comments and documentation policy

Cited facts:

- PEP 8: "Comments that contradict the code are worse than no comments." "Use inline comments sparingly." "Inline comments are unnecessary and in fact distracting if they state the obvious." Bad `x = x + 1  # Increment x`; good `x = x + 1  # Compensate for border`. ([PEP 8](https://peps.python.org/pep-0008/#comments))
- Google 3.8.5: "The final place to have comments is in tricky parts of the code. If you're going to have to explain it at the next code review, you should comment it now. Complicated operations get a few lines of comments before the operations commence. Non-obvious ones get comments at the end of the line." "never describe the code. Assume the person reading the code knows Python (though not what you're trying to do) better than you do." 3.8.3: implementation details "not relevant to the caller are better expressed as comments alongside the code than within the function's docstring." ([Google pyguide](https://google.github.io/styleguide/pyguide.html#385-block-and-inline-comments))
- PEP 257 puts interface facts (arguments, return, side effects, exceptions, restrictions) in the docstring, and forbids docstrings that restate the signature. ([PEP 257](https://peps.python.org/pep-0257/))
- Ousterhout (his own words in the Clean Code debate): "I believe that missing comments are a much greater cause of lost productivity than erroneous or unhelpful comments"; "Simply put, without comments there is no way to have abstraction or modularity"; "It should be possible to use a method without reading its code. The way we achieve this is by writing a header comment that describes the method's interface"; comments carry "qualitative information such as why something is being done, or the overall idea of something"; on "Comments are always failures": "This stigmatizes writing comments." ([aposd-vs-clean-code](https://github.com/johnousterhout/aposd-vs-clean-code/blob/main/README.md)). His book page and red-flag list (e.g. "Comment Repeats Code") **[not fetched]**; not cited.

Reading of the above **[opinion]**: the authorities agree on two things: (1) interface knowledge (what a caller must know) goes in the docstring, and (2) an implementation comment is justified only by information the code cannot show: intent, a constraint, a non-obvious consequence. Nobody says "no comments". The current CLAUDE.md rule ("a comment earns its place only for a *why* the code cannot show") matches Google 3.8.5 and Ousterhout; it under-specifies docstrings, where PEP 257 and Google want the interface documented.

Tensor shapes and units **[opinion]**: a tensor's shape, dtype range (uint8 vs float in [0,1]) and layout (`B, S, H, W`) are exactly "information that was in the mind of the designer but couldn't be represented in the code" in a language whose type system (PEP 484) has no shape types. Google's "Non-obvious ones get comments at the end of the line" gives the form: a trailing `# (B, S, H, W) uint8` on the line that creates or reshapes the tensor, and the shape contract of a module in its docstring. This is the one place where a *what*-comment is not a restatement, because the code does not state it.

## 6. What NOT to put in the conventions doc

- Anything Ruff enforces once selected (section 3): line length, import order, quotes, naming, docstring presence and section format, missing annotations, commented-out code, TODO format, `print`, mutable defaults, `Optional[]` vs `| None`. Pocock's reviewer skill says the same: "skip anything tooling already enforces." ([code-review](https://github.com/mattpocock/skills/blob/main/skills/engineering/code-review/SKILL.md))
- No-ops: "Standard language conventions Claude already knows", "Self-evident practices like 'write clean code'" ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md)); "an instruction the model already obeys by default pays load to say nothing" ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md)). Candidates in this repo **[opinion]**: "use type hints", "write docstrings", "use pathlib", "follow PEP 8", "use f-strings", "no wildcard imports": Claude does these by default and Ruff catches the rest.
- Things that go stale: "Information that changes frequently", "File-by-file descriptions of the codebase", "Detailed API documentation (link to docs instead)" ([best-practices](https://code.claude.com/docs/en/best-practices#write-an-effective-claude-md)); anything the environment already states (`pyproject.toml`, `configs/*.yaml`, `--help`) is "a cache" ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md)). So: no hyperparameter values, no list of Ruff rules, no directory listing, no dependency versions.
- Prohibitions phrased as prohibitions, except hard guardrails, and then paired with the positive target ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md)).
- Duplicates of rules already in CLAUDE.md, `.claude/rules/inference.md` or `.claude/rules/preprocess.md`: "if two rules contradict each other, Claude may pick one arbitrarily" ([memory](https://code.claude.com/docs/en/memory#write-effective-instructions)), and duplication "inflates a meaning's prominence" ([writing-for-agents](https://github.com/mattpocock/skills/blob/main/skills/productivity/writing-for-agents/SKILL.md)).
- File length: every rules file under 200 lines ([memory](https://code.claude.com/docs/en/memory#write-effective-instructions)); Pocock's `SKILL.md` limit is 500 lines and his `retro` stub allows `CODING_STANDARDS.md` up to 1,000 lines only because it is read at review time, not implementation time ([retro](https://github.com/mattpocock/skills/blob/main/skills/in-progress/retro/SKILL.md)).

## Recommended conventions files for this repo (recommendation, not a source)

### (a) Name and location

Four path-routed files in `.claude/rules/`, each with `paths:` frontmatter, no rule stated in more than one file, none over ~25 lines. Rationale (cited): path-scoped rules load only when matching files are read ([memory](https://code.claude.com/docs/en/memory#organize-rules-with-claude-rules)); the docs' own example uses `rules/code-style.md` and `rules/testing.md`; "Each file should cover one topic." The existing `inference.md` and `preprocess.md` stay as they are (environment constraints, not style); the new files add nothing that is already there.

| File | `paths:` | Topic |
|---|---|---|
| `.claude/rules/python.md` | `src/**/*.py`, `scripts/**/*.py` | module shape, docstrings vs comments, typing, imports across the two environments |
| `.claude/rules/tests.md` | `tests/**` | what a test asserts, fixtures, speed |
| `.claude/rules/configs.md` | `configs/**`, `scripts/train*`, `docs/experiments/**` | experiment identity, config as the only knob |
| `.claude/rules/torch.md` | `src/rsna/models/**`, `src/rsna/train/**`, `src/rsna/infer/**`, `src/rsna/data/dataset.py` | seeding, determinism, shapes, checkpoints, device |

Move (do not copy) the "Code explains itself ..." bullet from CLAUDE.md "Working conventions" into `python.md`, leaving a one-line pointer, so it has a single source of truth. The experiment-id bullet moves to `configs.md` the same way. **[opinion]**, grounded in `writing-for-agents` single-source-of-truth and in the fact that these rules only matter when code or configs are being edited.

Which items below are cited: marked (C) with the section that cites the source; the rest are (R) recommendation.

### (b) Draft contents

`.claude/rules/python.md`

```markdown
---
paths:
  - "src/**/*.py"
  - "scripts/**/*.py"
---
# Python in src/ and scripts/

- Deep modules: one owning module per concern (index in CLAUDE.md), few public
  functions, complexity inside. Accept dependencies as arguments and return
  results; callers wire I/O. (C: §2 codebase-design)
- Module docstring, one paragraph: what this module owns and how it fits. (C: §3 Google 3.8.2)
- Public function docstring says what a caller must know to call it without
  reading the body: units, tensor shapes, side effects, what it raises. Skip
  docstrings on private helpers whose name says it all. (C: §3 PEP 257, Google 3.8.3)
- A comment carries only what the code cannot show: the reason for a
  non-obvious choice, a constraint with its ADR or CLAUDE.md rule number, a
  gotcha. Delete comments that restate the code or narrate history. (C: §5)
- Type-annotate public signatures with builtin generics and `X | None`;
  annotate tensors as `torch.Tensor` and put the shape in the docstring or a
  trailing `# (B, S, H, W)` comment where the tensor is created or reshaped. (C/R: §3, §5)
- `data/` and `preprocess/` import torch inside functions; a module-level
  `import torch` there breaks the Prep Env. (C: CLAUDE.md "Two environments")
- Module-level constants are fine; mutable module-level state is not. Pass
  state explicitly. (C: §3 Google 2.5)
- Use `logging`, not `print`, in library code; scripts may print summaries. (R)
- Paths are `pathlib.Path` from `rsna.config`, never string literals. (C: CLAUDE.md)
- `ruff check --fix` and `ruff format` run on save via hook; fix what they
  report instead of adding `# noqa`. (C: §1 hooks)
```

`.claude/rules/tests.md`

```markdown
---
paths:
  - "tests/**"
---
# Tests

- Test at the public interface of the owning module; assert on returned
  values, not on internals or call order. (C: §2 tdd)
- Expected values are independent literals or hand-worked examples, never a
  recomputation of the code under test. (C: §2 tdd)
- Names use CONTEXT.md words: `test_series_paths_come_from_manifest`, not
  `test_helper_2`. One behaviour per test. (C: §2 tdd)
- Inputs are small synthetic tensors or `tmp_path` fixtures built in
  `tests/conftest.py`; a test never touches Raw Data, Cache or `Z:`. Whole
  suite under 60 s on CPU. (C/R: §4 pytest, CLAUDE.md)
- Mark tests needing CUDA or the Cache with `@pytest.mark.slow`; the default
  run deselects them (`-m "not slow"` in pyproject). (R)
- Test module docstrings and per-test docstrings are optional; a docstring that
  repeats the test name is deleted. (C: §3 Google 3.8.2.1)
- Run a single file while iterating; the full suite once before commit. (C: §1 best-practices example)
```

`.claude/rules/configs.md`

```markdown
---
paths:
  - "configs/**"
  - "scripts/train*"
  - "docs/experiments/**"
---
# Experiments and configs

- An experiment is `NNN-slug`; the same id names `configs/exp/NNN-slug.yaml`,
  `docs/experiments/NNN-slug.md` and `checkpoints/NNN-slug/`. `000` is the
  data audit. (C: CLAUDE.md, moved here)
- Every knob a run reads comes from the config: seed, fold, resolution,
  model, optimizer, epochs, paths profile. A run is reproducible from
  commit hash + config file; nothing is read from environment variables or
  hard-coded in the script. (C/R: §4 Hydra/OmegaConf, Lightning "self-contained")
- Configs compose: `configs/exp/NNN.yaml` sets only what differs from
  `configs/base.yaml`; the merged config is dumped next to the checkpoint. (R, mechanism: §4 OmegaConf.merge/to_yaml)
- Missing required values are `???`, so a typo fails at load, not at epoch 3. (C: §4 OmegaConf)
- Before a multi-hour run: smoke-test the config with `--limit 8 --epochs 1`,
  checkpoint every epoch, and open the experiment note with config, commit,
  and the question the run answers. (C: CLAUDE.md, moved here; R for flags)
- The experiment note records CV per fold, LB if submitted, and what changed
  vs. the parent experiment, in that order. (R)
```

`.claude/rules/torch.md`

```markdown
---
paths:
  - "src/rsna/models/**"
  - "src/rsna/train/**"
  - "src/rsna/infer/**"
  - "src/rsna/data/dataset.py"
---
# PyTorch code

- Seed once at run start via `rsna.train.seed_everything(cfg.seed)`: torch,
  random, numpy, and `torch.Generator` for DataLoader shuffling; DataLoader
  gets `worker_init_fn=seed_worker` so numpy in workers is not duplicated. (C: §4 randomness, data)
- Determinism is a config flag: `deterministic: true` sets
  `use_deterministic_algorithms(True)` and `cudnn.benchmark = False`; default
  off for speed, on for debugging a metric. (C: §4 randomness; R for flag)
- Tensor layout is `(B, S, H, W)` for a Study batch (S = Slices), channels
  last only inside encoders that need it; state the layout on every tensor
  that enters or leaves a public function. (R; form from §5)
- Dataset `__getitem__` returns uint8 from the Cache; normalisation to float
  happens in one place, the model's first layer or a named transform. (R, ties to preprocess.md)
- Checkpoint is a dict: `epoch`, `model_state_dict`, `optimizer_state_dict`,
  `scheduler_state_dict`, `cfg`, `cv_auc`; load with `map_location` and call
  `model.eval()` before any prediction. (C: §4 saving/loading)
- Device comes from the caller (`model.to(device)`); modules never call
  `.cuda()` on themselves. (C: §2 "accept dependencies"; R)
- Windows Prep Env: DataLoader code is importable at top level and the entry
  point is under `if __name__ == "__main__":`. (C: §4 data, Windows)
- Metric is macro AUC over 12 Findings computed on out-of-fold predictions;
  log it per fold and averaged. (C: CLAUDE.md)
```

### (c) Tooling that enforces what the files need not say

`pyproject.toml` additions (R; rule meanings from §3):

```toml
[tool.ruff]
line-length = 110                       # already set
target-version = "py311"
src = ["src", "tests", "scripts"]       # already set

[tool.ruff.lint]
extend-select = ["E501", "W505", "D", "ANN", "ERA", "TD", "T20", "N", "PL", "NPY", "PD", "TID252"]
ignore = ["D105", "D107", "ANN401", "PLR0913", "PLR2004", "TD003"]
# D105/D107: magic methods and __init__ need no docstring; PLR0913: ML signatures
# have many knobs; PLR2004: magic numbers are config values; TD003: no issue tracker.

[tool.ruff.lint.pydocstyle]
convention = "google"

[tool.ruff.lint.pycodestyle]
max-doc-length = 100

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["D", "ANN", "PLR"]
"scripts/**" = ["T20"]
"notebooks/**" = ["ALL"]

[tool.ruff.format]
docstring-code-format = true

[tool.pytest.ini_options]
testpaths = ["tests"]                   # already set
addopts = "-m 'not slow' -q --import-mode=importlib"
markers = ["slow: needs CUDA or the Cache"]
```

Claude Code hook, `.claude/settings.json` (C: §1 hooks-guide pattern, adapted from `prettier` to `ruff`; `jq` must be on PATH or replace with a small Python script):

```json
"PostToolUse": [{
  "matcher": "Edit|Write",
  "hooks": [{ "type": "command",
    "command": "f=$(jq -r '.tool_input.file_path'); case \"$f\" in *.py) ruff check --fix -q \"$f\"; ruff format -q \"$f\";; esac" }]
}]
```

pre-commit (R; hook repos not fetched this session, verify revs before use): `astral-sh/ruff-pre-commit` with `ruff` (`--fix`) and `ruff-format`; `kynan/nbstripout` for notebooks; a local hook running `python -m pytest -q` on `tests/test_index.py` only (fast, keeps the CLAUDE.md index honest).

What this makes unnecessary in prose: line length, import order, quotes, naming, docstring presence and Google section layout, annotations on public functions, commented-out code, TODO author, `print` in library code, `Optional[]`, mutable defaults, relative imports, legacy `np.random`. The four rules files above therefore contain only rules that change what Claude would otherwise do.
