<PARSED TEXT FOR PAGE: 1 / 31>
NeuraTrace: open-source MVP build
plan
 Dec 13, 2026 · ​Jenom



What we are building
NeuraTrace is an open-source tool that shows a PyTorch model while you write it:
the module tree, parameter counts and the tensor shape between layers, refreshed each
time you save the file. It runs on your machine, needs no weights and no GPU, and
collapses big models so you open only the parts you care about.

The problem. Shape mistakes and unreadable large models are common, and existing
tools each cover only half of it.

   In a study of Stack Overflow posts and GitHub fixes, "unaligned tensor" (shape
   mismatch) was the root cause of 28% of Torch bugs, 16% of TensorFlow bugs and 12%
   of Keras bugs.
   Google built Model Explorer because conventional visualizers fail on large graphs. Its
   own example, MobileBERT, has almost 2,000 nodes.
   torchvista traces a forward pass inside a notebook from a sample input, and it does
   not yet collapse repeated blocks. Model Explorer reads exported model files.
   We found no tool that combines live source code, large-model collapsing and shape
   flow. That is a search result, not proof that none exists.

The MVP in one list

   PyTorch only.
   Input: a Python file plus a function that builds the model, or a Hugging Face model
   name (config only, no weights).
   The model is built on the meta device, so no weights load.
   Shows the module tree, parameter counts, and the input and output shape of every
   module.
   Collapsed by default. Repeated blocks appear once as "x N". Click to expand.
   Re-runs on save, keeps the last good view, and pins errors to the module and source
   line.
   Click a node to open its source line in your editor.




                                                                                         1 / 31
<PARSED TEXT FOR PAGE: 2 / 31>
Not in the MVP: weights or runtime statistics, training, editing, writing changes back to
code, Keras, cloud hosting, accounts, drag-and-drop model building, GPU support.

Who it is for. Students and engineers who write PyTorch models, or who must understand
someone else's, including Hugging Face models.

How to use this document. Work through the phases in order. Each phase lists
deliverables, acceptance checks and prompts for Claude Code. Do not start a phase until
the previous phase's checks pass.


Decisions and open questions
Eight decisions are fixed for the MVP, and five questions need an answer before or during
Phase 0.


 Decision        Choice                                Why

 Licence         Apache-2.0 (proposed)                 Permissive, with a patent grant.
                                                       PyTorch itself is BSD-style.

 Framework       PyTorch first                         Most large open models are
                                                       PyTorch-based. TensorFlow entered
                                                       maintenance mode with 2.22 in
                                                       December 2026. Keras 3 comes
                                                       later.

 Where it runs   Local only, bound to 127.0.0.1        A 24B model is about 48 GB in bf16
                                                       (my arithmetic), too big to upload.
                                                       Running user code locally is also
                                                       safer.

 Core            PyTorch meta device                   Tensors carry shape and dtype only,
 technique                                             so nothing is allocated.

 What is         Module hierarchy plus execution       Module hooks give shapes per
 drawn           order                                 module, not edges. True dataflow
                                                       edges come later via torch.export.

 Isolation       Every run in a subprocess with a      User code can crash or loop forever.
                 timeout

 UI              React, TypeScript and Vite, served    One codebase that can later sit in a
                 by a local FastAPI app                VS Code panel or a desktop shell.




                                                                                              2 / 31
<PARSED TEXT FOR PAGE: 3 / 31>
 Decision             Choice                                         Why

 Schema               Pydantic models in Python are the              TypeScript types are generated
                      source of truth                                from them so the two cannot drift.


Open questions

  1. Name. Check that "NeuraTrace" is free on PyPI and GitHub before scaffolding.
     Rename now if it is not.
  2. How the tool finds the model. Proposal: neuratrace serve path/to/file.py:build_model ,
     where build_model takes no arguments and returns an nn.Module . Auto-discovery
     can come later.
  3. Example input. Proposal: a flag such as --input "x:float32[1,3,224,224]" , or an
     EXAMPLE_INPUT dict in the file. Hugging Face models default to
     input_ids:int64[1,128] .
  4. Minimum versions. Proposal: Python 3.10+ and PyTorch 2.x. Let CI show which
     PyTorch versions actually pass the fixtures.
  5. Editor link. Default to vscode://file/<path>:<line> and make it configurable.


Architecture
A save in your editor starts one run of your model code in a separate process on the meta
device, and the result travels through a local server to the browser.




data flow from save to viewer · 6 steps, 1 loop back to the editor




                                                                                                          3 / 31
<PARSED TEXT FOR PAGE: 4 / 31>
Every save spawns a fresh runner process, so stale imports never carry over. The server
never imports your code.

Components

     Watcher: watches the model file and the local files it imports, waits 300 ms after the
     last change, and kills any run still in flight.
     Runner: loads the file, builds the model on the meta device, records the tree, shapes,
     warnings and any error, and prints one JSON document.
     Server: a local FastAPI app that serves the UI, keeps the last good result and pushes
     updates over a WebSocket.
     Viewer: a React app that renders a collapsed tree and expands only what you open.

Result format. The values below are illustrative. The pydantic models in
src/neuratrace/schema.py define the real schema and generate the TypeScript types.

 {
     "schema_version": "0.1",
     "status": "ok",
     "loaded_files": ["model.py"],
     "root": {
       "id": "",
       "class": "MiniGPT",
       "param_count": 1204480,
       "in_shapes": [{"dtype": "int64", "shape": [1, 16]}],
       "out_shapes": [{"dtype": "float32", "shape": [1, 16, 256]}],
       "exec_index": 0,
       "source": {"file": "model.py", "line": 41},
       "children": [
         {
           "id": "blocks",
           "class": "ModuleList",
           "param_count": 1000000,
           "rolled": {"count": 4, "first": "blocks.0", "last": "blocks.3"},
           "own_params": [],
           "children": []
         }
       ]
     },
     "warnings": [
       {"kind": "broadcast", "file": "model.py", "line": 63, "message": "(N,)




                                                                                              4 / 31
<PARSED TEXT FOR PAGE: 5 / 31>
 with (N,1) gives (N,N)"}
   ],
   "error": null
 }


When a run fails, status becomes error and error carries the failing module path, file,
line, exception type and message. Any shapes recorded before the failure stay in the
result.

Three kinds of state, kept apart. The module structure changes when you edit code.
Shapes change with the example input. Errors and warnings change with every run. Later
stages add a fourth kind, runtime values, and it gets its own storage path, never inside this
JSON.


Working with Claude Code
Give Claude Code one small task at a time, a check it can run, and a short CLAUDE.md,
then read the evidence it returns. The habits below follow Anthropic's own Claude Code
best practices.

Workflow rules

 1. Save this document in the repo as docs/BUILD_PLAN.md . In a session, type
    @docs/BUILD_PLAN.md to include it.
 2. One task per session. Run /clear between unrelated tasks so the next one does not
    carry the last one's history.
 3. Always give a pass/fail check: a test file, the linter, a build, or a screenshot. Ask for
    evidence, meaning the command it ran and its output. "All tests pass" alone tells you
    little.
 4. Name the files, describe the symptom, and say what "done" looks like. Specific
    prompts save a round of corrections.
 5. After two failed corrections, run /clear and write a better prompt. A third correction
    mostly adds to a conversation that already holds two failed attempts.
 6. Commit after every passing task. Read each diff yourself, because you own the
    project.
 7. Before merging a phase, run /code-review , which reviews the diff in a fresh
    subagent that has not seen your conversation.




                                                                                                5 / 31
<PARSED TEXT FOR PAGE: 6 / 31>
 8. When you are unsure what a task should do, ask: Interview me until you could
    write the spec, then write it to SPEC.md . Then start a fresh session to build
    from that file.
 9. A rule that must never be broken, such as "the server binds only to 127.0.0.1", belongs
    in a test or a hook, not only in CLAUDE.md. CLAUDE.md is guidance that Claude may
    decide does not apply.

CLAUDE.md for this project

Keep it short: only what Claude cannot work out from the code, such as commands, traps
and decisions. The docs suggest staying under about 200 lines. Run /init for a starting
version, then cut. Save this at the repo root:

 # Commands
 - Install: uv sync && pnpm -C web install
 - Python tests: uv run pytest -q   (one file: uv run pytest
 tests/test_tree.py -q)
 - Lint and types: uv run ruff check . && uv run mypy src
 - Web tests: pnpm -C web test --run
 - Web typecheck: pnpm -C web exec tsc --noEmit
 - Regenerate TypeScript types from the schema: uv run python
 scripts/gen_types.py


 # Conventions
 - Pydantic models in src/neuratrace/schema.py are the source of truth. Never hand-
 edit web/src/generated/.
 - User code runs only in a subprocess (neuratrace.runner) with a timeout. Never
 import user files in the server process.
 - Everything must work on CPU with no weights. Build models under
 torch.device("meta").
 - A shape claim needs a differential test: compare meta-device shapes with a
 real CPU run on a small fixture.
 - The server binds to 127.0.0.1 only.


 # Gotchas
 - Meta tensors cannot be moved to CPU or CUDA. Value-dependent ops such as
 item() and nonzero() fail on them.
 - Tied weights: count each parameter once.
 - Hugging Face models may fail a meta forward pass. Report the failure, do
 not crash.


 # Definition of done




                                                                                          6 / 31
<PARSED TEXT FOR PAGE: 7 / 31>
 - Tests, lint and typecheck pass, and their output is pasted in the final
 message.
 - Only the current task's scope. No new features, no new dependencies without
 asking.


Prompt template used in every phase

 Context: Phase <n>, task <n.m> of @docs/BUILD_PLAN.md.
 Goal: <one sentence>.
 Files: <files to create or change>.
 Done when: <commands that must pass>.
 Constraints: only this task's scope; ask before adding a dependency.
 First propose a short plan and wait for my OK. Then write failing tests
 first,
 then the code. Finish by running the commands above and pasting their output.


Commands and features change between Claude Code releases, so confirm them with
/help or the docs if one does not behave as described here.



Phase 0: repo, tooling and test models
Phase 0 ends with an empty but fully wired repo where one command runs every test and
CI runs them on each push. Rough effort: 1 to 2 days (my estimate, not data).

Deliverables

   The repo layout below, with CLAUDE.md from the previous section and this document
   at docs/BUILD_PLAN.md .
   Python tooling: uv, pytest, ruff, mypy. Web tooling: pnpm, Vite, React, TypeScript,
   Vitest, Playwright.
   A set of fixture models that every later phase is tested against.
   A GitHub Actions workflow that runs both test suites.




                                                                                         7 / 31
<PARSED TEXT FOR PAGE: 8 / 31>
 NeuraTrace/
   CLAUDE.md README.md         LICENSE     pyproject.toml
   docs/BUILD_PLAN.md
   scripts/gen_types.py                   # pydantic schema -> TypeScript types
   src/neuratrace/
     cli.py       schema.py
        runner/    loader.py tree.py rolling.py shapes.py errors.py main.py
        server/    app.py watcher.py ws.py
     web_dist/                            # built UI, gitignored
   tests/
        fixtures/models/*.py              # the models below
        fixtures/expected/*.json          # golden shapes from a real CPU run
     test_*.py
   web/
        src/generated/     src/components/    src/state/
        e2e/
   examples/
   .github/workflows/ci.yml


Fixture models (each is a small file with a build() function):


 File                  What it contains                        Used to test

 mlp.py                Three Linear layers with ReLU           Basic tree and shapes

 cnn_skip.py           Small CNN with a residual add           Branching forward pass

 mini_gpt.py           Hand-written GPT with 4 identical       Repeated-block rolling
                       blocks

 bug_shape.py          Linear(10, 20) followed by Linear(30,   Error pinned to a module and
                       5)                                      line

 bug_broadcast.py      A (N,) tensor added to a (N,1) tensor   Silent broadcast warning

 bug_dynamic.py          .nonzero() on a tensor inside         Graceful failure on the meta
                       forward                                 device

 bug_syntax.py         A syntax error                          Last-good-state handling

 bug_loop.py           An infinite loop in __init__            Subprocess timeout


Acceptance checks




                                                                                              8 / 31
<PARSED TEXT FOR PAGE: 9 / 31>
    uv run pytest -q , uv run ruff check . , uv run mypy src , pnpm -C web test -
   -run and uv run neuratrace --version all succeed.
   A test instantiates every good fixture on CPU and compares it with
   tests/fixtures/expected/*.json , which a committed script generated from a real
   run. Nobody types those values by hand.
   CI is green on a push.

Prompt 0.1: scaffold

 Context: Phase 0, task 0.1 of @docs/BUILD_PLAN.md.
 Goal: scaffold an empty, fully wired monorepo for an open-source tool called
 neuratrace.
 Create: pyproject.toml (src layout, package neuratrace, Python >=3.10; dependencies
 torch, fastapi, uvicorn, watchfiles, pydantic; dev dependencies pytest, ruff,
 mypy), a console script `neuratrace` at neuratrace.cli:main that prints its version, a web/
 app (Vite, React, TypeScript, Vitest, Playwright), the directory layout from
 the plan, an Apache-2.0 LICENSE and a minimal README.
 Done when: uv sync, uv run pytest -q, uv run ruff check ., uv run mypy src,
 pnpm -C web install, pnpm -C web test --run and uv run neuratrace --version all
 succeed, each with one placeholder test.
 Constraints: do not require a CUDA build of torch; document how to install
 the CPU build. No other features.
 First propose a plan and wait for my OK.


Prompt 0.2: fixtures and golden shapes

 Context: Phase 0, task 0.2 of @docs/BUILD_PLAN.md.
 Goal: add the eight fixture models from the table in tests/fixtures/models/,
 each with a no-argument build() function returning an nn.Module (and an
 EXAMPLE_INPUT dict where forward needs one).
 Also write scripts/gen_golden.py. For each good fixture (mlp, cnn_skip,
 mini_gpt) it runs the real model on CPU with a small input and writes, per
 module path, the input and output shapes and the parameter count to
 tests/fixtures/expected/<name>.json.
 Done when: a pytest test loads every good fixture, runs it on CPU, and
 matches the golden JSON; the bug fixtures are only checked to import (or, for
 bug_syntax and bug_loop, to fail as designed).
 Constraints: mini_gpt must have exactly 4 structurally identical blocks. Keep
 every model under 1M parameters. Show me the pytest output at the end.
 First propose a plan and wait for my OK.


Prompt 0.3: continuous integration



                                                                                     9 / 31
<PARSED TEXT FOR PAGE: 10 / 31>
 Context: Phase 0, task 0.3 of @docs/BUILD_PLAN.md.
 Goal: add .github/workflows/ci.yml that runs on push and pull request: a
 Python job (Python 3.10, 3.11 and 3.12; install the CPU build of torch; ruff,
 mypy, pytest) and a web job (pnpm install, tsc, Vitest).
 Done when: the workflow file passes `actionlint` if installed, otherwise
 explain how you validated it. List any step you could not test locally.
 Constraints: cache dependencies; no secrets; no publishing steps yet.




Phase 1: structure on the meta device
Phase 1 delivers a command that takes a model file or a Hugging Face name and prints the
module tree as JSON, with parameter counts and repeated blocks rolled up, without
loading weights. Rough effort: about 1 week (my estimate, not data).

Deliverables

    schema.py : pydantic models for the result (tree node, parameter entry, rolled group,
   error). The JSON shape is in the Architecture section.
    runner/loader.py : imports a user file and calls its factory under
    torch.device("meta") . Falls back to a clear error when the user's code needs real
   data, for example when __init__ loads a checkpoint.
    runner/tree.py : walks named_children() and records class name, dotted path,
   own parameters (name, shape, dtype), total parameter count including descendants,
   and extra_repr() .
    runner/rolling.py : merges consecutive sibling modules with an identical structure
   signature into one group with a count. The signature is the class, the own parameter
   shapes and the signatures of the children, recursively.
   Hugging Face loader: reads only the model config, then builds the model from that
   config on the meta device.
   CLI: neuratrace inspect path/to/file.py:build --json and neuratrace inspect --hf <model-
   name> --json .

Acceptance checks

   For mlp , cnn_skip and mini_gpt , the tree matches the golden JSON from Phase 0:
   same paths, same parameter counts.
    mini_gpt shows its 4 blocks as one group "x 4", and the group expands to the 4 real
   modules.




                                                                                          10 / 31
<PARSED TEXT FOR PAGE: 11 / 31>
   Tied weights are counted once. Add a fixture with tied input and output embeddings
   to prove it.
   A tiny Hugging Face config (for example 2 layers, 64 hidden units) built on the meta
   device has the same parameter count as the same config built on CPU.
   Benchmark: a 24B-class Llama-style config (hidden 5120, 40 layers, intermediate
   32768, 32 attention heads, 8 key-value heads, head dimension 128, vocabulary 131072)
   comes out at about 23.6 billion parameters by my arithmetic. Record the build time
   and the memory growth in the README. Set a pass threshold only after you have
   measured, not before.
    bug_dynamic.py and the checkpoint-loading case fail with a readable message, not a
   stack trace.

Known traps for this phase

   Meta tensors hold no values. Any __init__ that fills or reads values will fail.
   Modules with parameters but no children (custom layers) must still show their own
   parameters.
   Lazy modules such as nn.LazyLinear have unknown shapes until a forward pass.
   Show them as "unresolved" for now.
   Some Hugging Face models need extra arguments or a token for gated repositories.
   Only the config is downloaded, so say so in the error message.

Prompt 1.1: schema and tree builder

 Context: Phase 1, task 1.1 of @docs/BUILD_PLAN.md.
 Goal: define the result schema and build the module tree from an nn.Module.
 Files: src/neuratrace/schema.py, src/neuratrace/runner/tree.py, tests/test_tree.py.
 Done when: for the mlp, cnn_skip and mini_gpt fixtures, tree JSON matches
 tests/fixtures/expected/*.json on paths and parameter counts; a tied-weights
 fixture counts the shared parameter once.
 Constraints: pydantic v2 models only; no rolling yet; do not import the
 server package.
 Write failing tests first. Finish by pasting the pytest output.


Prompt 1.2: rolling repeated blocks




                                                                                          11 / 31
<PARSED TEXT FOR PAGE: 12 / 31>
 Context: Phase 1, task 1.2 of @docs/BUILD_PLAN.md.
 Goal: add runner/rolling.py that groups consecutive sibling modules with an
 identical structure signature (class, own parameter shapes, children
 signatures, recursively) into a RolledGroup with count, first and last index,
 and a representative node. Groups of one are left alone.
 Done when: mini_gpt shows one group of 4; a ModuleList of 3 identical layers
 followed by 1 different layer gives a group of 3 plus a single node; groups
 nest correctly (a block that contains its own repeated sub-blocks).
 Constraints: signature hashing must be deterministic and O(total modules).
 Keep the rolled node's expanded children available so the viewer can expand
 the group.
 Write failing tests first and paste the pytest output.


Prompt 1.3: load a user file on the meta device

 Context: Phase 1, task 1.3 of @docs/BUILD_PLAN.md.
 Goal: runner/loader.py that, given "path/to/file.py:build", imports the file
 with importlib (adding its folder to sys.path), calls the factory inside
 `with torch.device("meta"):`, and returns the module. If the user's code
 raises because it needs real values, return a structured LoaderError with the
 exception text, the file and the line, and a hint that the model may load a
 checkpoint in __init__.
 Done when: tests cover a good fixture, bug_dynamic, a factory that does
 torch.load, a missing factory name, and a missing file.
 Constraints: this code runs only inside the runner subprocess, never in the
 server process. Do not execute anything at import time except the user's own
 module code.
 Write failing tests first and paste the pytest output.


Prompt 1.4: Hugging Face from config




                                                                                12 / 31
<PARSED TEXT FOR PAGE: 13 / 31>
 Context: Phase 1, task 1.4 of @docs/BUILD_PLAN.md.
 Goal: runner/hf.py that takes a Hugging Face model name, downloads only its
 config (AutoConfig), builds the matching architecture with
 AutoModel.from_config (or AutoModelForCausalLM where the config says so)
 under `torch.device("meta")`, and returns the module. transformers is an
 optional extra: `pip install neuratrace[hf]`.
 Done when: a test with a tiny hand-written GPT-2 config matches the parameter
 count of the same config built on CPU; a network test, marked
 @pytest.mark.network and skipped by default, builds `gpt2` and prints its
 parameter count.
 Constraints: never download weights. If the import or the download fails,
 return a readable error.
 Write failing tests first and paste the pytest output.


Prompt 1.5: command line and size benchmark

 Context: Phase 1, task 1.5 of @docs/BUILD_PLAN.md.
 Goal: add `neuratrace inspect <file.py:factory | --hf NAME> [--json]` that runs
 loader, tree and rolling in a subprocess and prints the result; add
 scripts/bench_meta.py that builds a 24B-class Llama-style config (hidden
 5120, 40 layers, intermediate 32768, 32 heads, 8 KV heads, head_dim 128,
 vocab 131072) on the meta device and prints parameter count, wall time and
 peak resident memory.
 Done when: the benchmark runs on this machine and prints the three numbers;
 tell me the parameter count and whether it is near 23.6 billion. If a config
 option is rejected by the installed transformers version, adapt it and say
 what you changed.
 Constraints: no weights downloaded or allocated.




Phase 2: shape flow and error pinning
Phase 2 adds the input and output shape of every module, and turns a shape failure into
"this module, this line" instead of a stack trace. Rough effort: 1 to 2 weeks (my estimate,
not data).

The MVP draws hierarchy plus execution order, not true dataflow edges. Module hooks
report the shapes entering and leaving each module, but not which module feeds which.
Skip connections are therefore not drawn yet. Dataflow edges, via torch.export , are a
later upgrade.

Deliverables



                                                                                              13 / 31
<PARSED TEXT FOR PAGE: 14 / 31>
   Input spec parser: x:float32[8,3,224,224] , several inputs, and keyword inputs.
   Also an EXAMPLE_INPUT dict read from the user's file. Hugging Face defaults to
   input_ids:int64[1,128] .
    runner/shapes.py : builds meta tensors from the spec and runs the forward pass
   under torch.no_grad() . It registers a forward pre-hook and a forward hook on every
   module ( with_kwargs=True ) and records input and output shapes and dtypes. It
   handles tensors, tuples, dicts and Hugging Face output objects.
   An execution index per module, and a call count for modules that run more than once.
   The viewer shows the first call and the count.
    runner/errors.py : keeps a stack of the modules currently executing. If the forward
   pass raises, the top of that stack is the failing module. The traceback is filtered to the
   last frame in the user's own files, not PyTorch internals.
   Broadcast warning (Phase 2b): a TorchDispatchMode that watches binary
   elementwise operations and flags the classic (N,) with (N, 1) giving (N, N) case,
   with the user's source line. Treat it as a warning, not an error.

Acceptance checks

   Differential test: for every good fixture, the meta-device shapes and dtypes at every
   module equal the golden shapes from the real CPU run.
    bug_shape.py : the error is pinned to the second Linear module and the correct line in
   the fixture file. Assert the module path and line, not PyTorch's message text, which
   changes between versions.
    bug_broadcast.py : exactly one warning, on the right line. The three good fixtures
   produce no warnings.
    bug_dynamic.py : reports a readable "value-dependent operation on the meta device"
   message.
   A tiny Hugging Face GPT-2 config runs a meta forward pass with input_ids and gets
   shapes on every module. Failures on other architectures are reported, not crashes.
   Record the meta forward time for mini_gpt in the README.

Known traps for this phase

   A broader broadcast rule gives false positives. For example, (B, T, 1) * (1, 1, D)
   is normal in scaling and rotary code. Keep the rule narrow and configurable.
   A module called twice (shared layers) has two shape records. Do not overwrite the
   first.




                                                                                           14 / 31
<PARSED TEXT FOR PAGE: 15 / 31>
   Functional operations between modules, such as torch.cat inside forward , are
   invisible to module hooks. Only the dispatch mode or the error path sees them.
   Hugging Face forward often needs attention_mask or keyword arguments. Let the
   input spec carry them.

Prompt 2.1: input spec and shape recorder

 Context: Phase 2, task 2.1 of @docs/BUILD_PLAN.md.
 Goal: parse input specs like "x:float32[8,3,224,224]" (several inputs,
 keyword inputs, an EXAMPLE_INPUT dict in the user file) into meta tensors,
 run the module's forward pass under torch.no_grad() on them, and record input
 and output shapes and dtypes for every module using forward pre-hooks and
 forward hooks with kwargs. Support tensors, tuples, lists, dicts and objects
 that subclass OrderedDict (Hugging Face outputs). Record an execution index
 and a call count per module.
 Files: src/neuratrace/runner/shapes.py, tests/test_shapes.py.
 Done when: for mlp, cnn_skip and mini_gpt the recorded shapes and dtypes
 equal tests/fixtures/expected/*.json at every module path, and a shared
 module called twice keeps both records.
 Constraints: no network, no weights, hooks must be removed after the run even
 if forward raises.
 Write failing tests first and paste the pytest output.


Prompt 2.2: pin errors to a module and a line

 Context: Phase 2, task 2.2 of @docs/BUILD_PLAN.md.
 Goal: when the forward pass raises, return an ErrorInfo with the exception
 type and message, the dotted path of the innermost module that was executing
 (use a stack maintained by the pre-hook and hook), and the last traceback
 frame that belongs to the user's files (exclude site-packages and torch
 internals). The partial shape records gathered before the failure must still
 be returned.
 Files: src/neuratrace/runner/errors.py, tests/test_errors.py.
 Done when: bug_shape.py reports the second Linear's path and the line number
 of its definition or call in the fixture; bug_dynamic.py reports a readable
 value-dependent-operation message; assert module path and line, not the
 exception text.
 Constraints: never let an exception escape the runner; always return a JSON-
 serialisable result.
 Write failing tests first and paste the pytest output.


Prompt 2.3: broadcast warning




                                                                                    15 / 31
<PARSED TEXT FOR PAGE: 16 / 31>
 Context: Phase 2, task 2.3 of @docs/BUILD_PLAN.md.
 Goal: add an optional TorchDispatchMode (check the exact import path against
 the installed PyTorch and tell me what you used) that watches binary
 elementwise ops on meta tensors and emits a Warning when one operand has
 shape (N,) and the other (N, 1), producing (N, N). Each warning carries the
 user's file and line from the Python stack. De-duplicate by line.
 Files: src/neuratrace/runner/broadcast.py, tests/test_broadcast.py.
 Done when: bug_broadcast.py yields exactly one warning on the right line;
 mlp, cnn_skip and mini_gpt yield none; an attention-mask style broadcast
 (B,1,T,T) with (B,H,T,T) yields none.
 Constraints: the check must be off unless enabled by a flag, and must add no
 more than a few percent to the meta forward time (measure and report).
 Write failing tests first and paste the pytest output.


Prompt 2.4: differential test across all fixtures and Hugging Face

 Context: Phase 2, task 2.4 of @docs/BUILD_PLAN.md.
 Goal: one parametrised test that runs every good fixture twice (real CPU run
 versus meta run) and asserts identical shapes and dtypes at every module. Add
 a tiny Hugging Face GPT-2 config test (2 layers, 64 hidden, input_ids
 int64[1,16]) that does the same, plus a test that an unsupported architecture
 returns a structured error and not a crash.
 Done when: the full suite passes; list any module where meta and CPU
 legitimately differ, with the reason.
 Paste the pytest output.




Phase 3: the viewer
Phase 3 builds the browser UI that opens a model collapsed and lets you expand only what
you need, using saved JSON from Phases 1 and 2 before any live connection exists. Rough
effort: 1 to 2 weeks (my estimate, not data).

The viewer is a nested, expandable outline of cards in execution order, not a node-and-
wire graph. A graph library such as React Flow earns its place only once dataflow edges
exist, so leave it out for now. Model Explorer shows the right idea to copy: it computes
layout only when you open a layer, and it handles very large graphs with WebGL. A
collapsed tree of a few dozen cards needs neither.

Deliverables

    TypeScript types generated from the pydantic schema ( scripts/gen_types.py ),
    written to web/src/generated/ .


                                                                                           16 / 31
<PARSED TEXT FOR PAGE: 17 / 31>
   A store (Zustand or a reducer) holding the loaded result, the set of expanded node
   ids, the selected node and the search text.
   A card for each module showing class, name, parameter count, a bar for its share of its
   parent's parameters, and input and output shapes.
   Collapsed by default to depth one. A rolled group shows one representative card with
   an "x N" badge. Expanding the group shows all N cards, each expandable on its own.
   A detail panel for the selected node: dotted path, own parameters (name, shape,
   dtype), totals, shapes, warnings and, later, the source link.
   An error banner. The failing module is outlined in red and its ancestors are expanded
   automatically.
   Search by name or class, which expands the ancestors of every match.
   A rendering budget: no more than about 300 DOM nodes at once. Long expanded
   groups (for example 80 layers) use windowed rendering.

Acceptance checks

   Static JSON from neuratrace inspect for mini_gpt renders with the 4 blocks shown as one
   "x 4" card. Expanding it shows 4 cards.
   The JSON for the 24B-class config from Phase 1 loads, and its first paint stays under
   the DOM budget. Playwright counts the nodes and the test fails above the limit.
   Vitest covers the store: expand, collapse, expand group, search expanding ancestors,
   and error auto-expansion.
   Playwright screenshots exist for three states: collapsed mini_gpt , one block
   expanded, and the error state for bug_shape . Claude Code reads the screenshots
   and states what it sees.
   The production build copies into src/neuratrace/web_dist/ .

Design rules

   Colour carries one meaning at a time. Use a single accent for the selected node and
   red only for the failing module.
   A change in shape between two sibling cards is not an error, because parent code may
   reshape in between. Show it as a neutral label.
   Never draw more than the visible levels. Hidden children are not rendered.

Prompt 3.1: types and fixture loading




                                                                                           17 / 31
<PARSED TEXT FOR PAGE: 18 / 31>
 Context: Phase 3, task 3.1 of @docs/BUILD_PLAN.md.
 Goal: generate TypeScript types from the pydantic models in src/neuratrace/schema.py
 with scripts/gen_types.py (pydantic model_json_schema, then json-schema-to-
 typescript), write them to web/src/generated/, and add web/src/fixtures/ with
 JSON produced by `neuratrace inspect` for mlp, mini_gpt, bug_shape and the 24B-class
 config.
 Done when: `uv run python scripts/gen_types.py` is idempotent, `pnpm -C web
 exec tsc --noEmit` passes, and a Vitest test loads each fixture through the
 generated types.
 Constraints: never hand-edit generated files; add a CI check that
 regenerating produces no diff.
 Paste the command output at the end.


Prompt 3.2: the collapsed tree

 Context: Phase 3, task 3.2 of @docs/BUILD_PLAN.md.
 Goal: build the outline view. Cards in execution order; depth one by default;
 each card shows class, name, parameter count, a bar for share of the parent's
 parameters, and input and output shapes; rolled groups show a single
 representative card with an "x N" badge that expands to N cards; every card
 expands to its children. Keep state in a small store with unit tests.
 Files: web/src/state/store.ts, web/src/components/Card.tsx,
 web/src/components/Outline.tsx, tests next to each.
 Done when: Vitest passes for expand, collapse, group expand and collapse-all;
 the mini_gpt fixture renders 4 blocks as one "x 4" card.
 Constraints: no graph library; render only visible levels; use window-style
 virtualisation for any list longer than 50 cards; keyboard support (arrow
 keys expand and collapse, Enter selects).
 Paste the test output.


Prompt 3.3: detail panel, search and error banner




                                                                               18 / 31
<PARSED TEXT FOR PAGE: 19 / 31>
 Context: Phase 3, task 3.3 of @docs/BUILD_PLAN.md.
 Goal: add a right-hand detail panel for the selected node (dotted path,
 class, own parameters table with shape and dtype, total parameters, input and
 output shapes, warnings), a search box that expands the ancestors of every
 match, and an error banner for ErrorInfo that outlines the failing module in
 red and auto-expands its ancestors.
 Done when: Vitest covers search-expands-ancestors and error auto-expansion
 using the bug_shape fixture.
 Constraints: red only for the failing module; the selection accent is a
 different colour; the panel must not shift the outline's layout.
 Paste the test output.


Prompt 3.4: visual checks and the render budget

 Context: Phase 3, task 3.4 of @docs/BUILD_PLAN.md.
 Goal: add Playwright tests that serve the built app with the fixtures and (1)
 take screenshots of collapsed mini_gpt, one expanded block, and the bug_shape
 error state; (2) load the 24B-class fixture and assert fewer than 300 DOM
 nodes under the outline root on first paint.
 Done when: both tests pass. Open each screenshot, tell me what you see, and
 list anything misaligned, cut off or unreadable. Fix what you find and re-
 run.
 Constraints: screenshots live in web/e2e/screenshots/ and are not asserted
 pixel-for-pixel.




Phase 4: live connection to your code
Phase 4 makes neuratrace serve file.py:build open the viewer and refresh it a second or two
after every save, keeping the last good view when a save is broken. Rough effort: about 1
week (my estimate, not data).

Deliverables

    server/app.py : a FastAPI app that serves the built UI, exposes GET /api/state , and
    pushes running , result and error messages over a WebSocket. It binds to
    127.0.0.1 and rejects requests whose Host or Origin header is not local, which
    blocks DNS-rebinding attacks against a server that runs your code.
    runner/main.py : the subprocess entry point. It takes the file, factory, input spec and
    timeout, runs Phases 1 and 2, and prints one JSON object to stdout. It also reports the
    list of local files it imported. The working directory is the model file's folder.




                                                                                         19 / 31
<PARSED TEXT FOR PAGE: 20 / 31>
    server/watcher.py : uses watchfiles on the model file and the local files it
   imported. Saves are debounced by 300 ms. A new save cancels the run in flight by
   killing its process.
   A small state machine: idle, running, ok, error, timeout. The server always keeps the
   last good result. After a failed run the UI shows that result dimmed, with the error
   banner on top and any partial shapes the failed run produced.
   Source mapping: while the factory runs, wrap nn.Module.__init__ so each new
   module records the first stack frame outside PyTorch. That gives the file and line
   where you wrote self.fc = nn.Linear(...) . Fall back to the class definition via
    inspect.getsourcelines .
   Editor links: clicking a node opens vscode://file/<path>:<line> by default. A flag,
   for example --editor-url "vscode://file/{path}:{line}" , changes the template
   for other editors.
   CLI: neuratrace serve file.py:build --input "x:float32[1,3,224,224]" --port 8765 -
   -timeout 20 --open .

Acceptance checks

   Changing a layer size in a fixture file updates the browser. Record the median latency
   over 10 edits for mlp and mini_gpt in the README. Aim for under 2 seconds on an
   ordinary laptop, and report the real numbers.
   A syntax error keeps the last good tree on screen, dimmed, with a banner showing the
   file and line. Fixing the file recovers the view.
    bug_loop.py is killed at the timeout and the banner says so.
   Five saves within one second produce one final result and leave no stray processes
   behind. The test checks the process list.
   A request with a non-local Host header is refused.
   The editor-link builder is unit tested, including Windows paths such as C:/Users/... .
   A Playwright end-to-end test copies a fixture to a temp folder, starts the server, edits
   the file, and asserts that the text on the page changes.

Known traps for this phase

   Always run the user's code in a fresh subprocess. Reloading modules inside a long-
   lived process leaves stale imports.
   Windows differs from Linux in file-watch events, process killing and path formats.
   Add windows-latest to the CI matrix once this phase works.




                                                                                           20 / 31
<PARSED TEXT FOR PAGE: 21 / 31>
   User code may print a lot or read relative paths. Capture stdout and stderr, and run
   with the model file's folder as the working directory.
   This tool executes the code in the file you give it. Say so in the README, and never
   expose the server beyond localhost.

Prompt 4.1: runner protocol

 Context: Phase 4, task 4.1 of @docs/BUILD_PLAN.md.
 Goal: implement runner/main.py as `python -m neuratrace.runner.main --file F --
 factory NAME --input SPEC --timeout S`. It runs the Phase 1 loader, tree and
 rolling and the Phase 2 shape recorder and error pinning, then prints exactly
 one JSON document (the schema's Result: tree, shapes, warnings, optional
 ErrorInfo, loaded_files) to stdout. Everything else goes to stderr. The exit
 code is 0 even for model errors, which are part of the result.
 Done when: tests run it as a real subprocess on every fixture and validate
 stdout against the pydantic schema; bug_syntax returns a structured error;
 bug_loop is killed by a parent-side timeout helper that you also write and
 test.
 Constraints: never import the server package here.
 Write failing tests first and paste the pytest output.


Prompt 4.2: server and WebSocket

 Context: Phase 4, task 4.2 of @docs/BUILD_PLAN.md.
 Goal: server/app.py with FastAPI: serve src/neuratrace/web_dist at /, GET /api/state
 returning the current status and last good result, and a /ws WebSocket that
 pushes {type: running|result|error} messages. Bind to 127.0.0.1. Add
 middleware that returns 403 when the Host or Origin header is not localhost,
 127.0.0.1 or [::1] with the served port.
 Done when: tests with the FastAPI test client cover state, websocket
 messages, and the 403 on a forged Host header.
 Constraints: no code from the user's model file may be imported in this
 process.
 Write failing tests first and paste the pytest output.


Prompt 4.3: watcher, cancellation and the state machine




                                                                                          21 / 31
<PARSED TEXT FOR PAGE: 22 / 31>
 Context: Phase 4, task 4.3 of @docs/BUILD_PLAN.md.
 Goal: server/watcher.py using watchfiles to watch the model file and the
 local files reported in loaded_files; 300 ms debounce; a new change kills the
 in-flight runner process and starts a new run. Implement the state machine
 idle, running, ok, error, timeout, and keep the last good result.
 Done when: tests with a temp copy of a fixture show (1) an edit produces a
 new result, (2) a syntax error keeps the last good result and sets error, (3)
 five rapid edits produce one final result and no leftover processes, (4)
 bug_loop ends in timeout.
 Constraints: do not busy-wait; the watcher must stop cleanly on shutdown.
 Write failing tests first and paste the pytest output.


Prompt 4.4: source mapping and editor links

 Context: Phase 4, task 4.4 of @docs/BUILD_PLAN.md.
 Goal: record, for every module, the file and line where it was created: while
 the factory runs, wrap nn.Module.__init__ to capture the first stack frame
 outside torch and site-packages-excluded paths when the module belongs to the
 user's code (for Hugging Face models, accept frames inside transformers).
 Fall back to inspect.getsourcelines on the class. Add a `source` field to the
 schema, and an editor URL builder with a configurable template that handles
 Windows drive-letter paths. In the viewer, clicking the file:line in the
 detail panel opens the link.
 Done when: for mlp and mini_gpt every non-root module has a source line that
 points at the right line in the fixture (assert it for at least five
 modules); URL builder tests pass for POSIX and Windows paths.
 Constraints: restore nn.Module.__init__ even if the factory raises.
 Write failing tests first and paste the output.


Prompt 4.5: end-to-end live test

 Context: Phase 4, task 4.5 of @docs/BUILD_PLAN.md.
 Goal: a Playwright test that copies tests/fixtures/models/mlp.py to a temp
 folder, starts `neuratrace serve` on a free port against it, opens the page, changes
 a Linear layer's out_features in the file, and asserts that the parameter
 count on the page updates; then writes a syntax error and asserts the banner
 and the dimmed last good view; then fixes it and asserts recovery. Also
 measure and print the time from file write to updated page for 10 edits.
 Done when: the test passes and prints the median and maximum latency. Report
 them honestly, even if above 2 seconds, and say what dominates the time.




                                                                                22 / 31
<PARSED TEXT FOR PAGE: 23 / 31>
Phase 5: packaging and open-source release
Phase 5 ends with version 0.1.0 on PyPI, installable with one command and runnable
without Node installed. Rough effort: 3 to 5 days (my estimate, not data).

Deliverables

   Packaging: pyproject.toml with the Hatchling build backend, the built UI included in
   the wheel from src/neuratrace/web_dist/ , and an optional extra neuratrace[hf] for Hugging Face
   support.
   PyTorch is not pinned. The README tells users to install it first, for example pip
   install torch --index-url https://download.pytorch.org/whl/cpu for the CPU
   build.
   Repository files: Apache-2.0 LICENSE , CONTRIBUTING.md , CODE_OF_CONDUCT.md ,
    SECURITY.md (how to report a vulnerability), issue templates (bug report; "my model
   fails to load"), and a pull request template.
   README: a one-paragraph pitch, a screenshot or short GIF, a quickstart of five
   commands or fewer, the input contract, an honest limitations list, a security note that
   the tool runs the code in the file you give it, and the roadmap from this document.
   Docs in docs/ : quickstart, input contract, limitations, architecture.
   Examples in examples/ : mlp , mini_gpt and a Hugging Face example.
   CI additions: build the UI, build the wheel, install it into a clean virtual environment and
   smoke-test neuratrace serve . Add Windows and macOS to the test matrix.
   Release workflow: publish to TestPyPI first, then PyPI, using trusted publishing
   (GitHub Actions with OpenID Connect, no stored tokens). Tag v0.1.0 and write a
   short CHANGELOG.md .
   No telemetry. State that in the README.

Acceptance checks

   In a fresh virtual environment with no Node installed, pip install of the built wheel
   followed by neuratrace serve examples/mlp.py:build serves the UI.
   CI is green on Linux and Windows at minimum.
   Someone who has never seen the project follows the README cold and reaches a
   working view in under 10 minutes. A classmate is enough.
   A TestPyPI install works before the real release.

Your own checklist (not for Claude Code)




                                                                                            23 / 31
<PARSED TEXT FOR PAGE: 24 / 31>
   Create PyPI and TestPyPI accounts with two-factor authentication, and add the
   GitHub repository as a trusted publisher.
   Confirm the package name is free on PyPI and GitHub, and the licence file is in place.
   Read the final wheel's file list yourself before publishing.

Prompt 5.1: packaging

 Context: Phase 5, task 5.1 of @docs/BUILD_PLAN.md.
 Goal: make `python -m build` produce a wheel and an sdist that contain the
 built web UI (src/neuratrace/web_dist) so users need no Node. Use Hatchling, add the
 optional extra [hf] for transformers, and add a CI job that builds the UI,
 builds the wheel, installs it in a clean venv without Node, and smoke-tests
 `neuratrace serve examples/mlp.py:build` by fetching /api/state.
 Done when: the job passes locally in a clean venv (show the commands and
 output), and `unzip -l dist/*.whl` lists web_dist/index.html.
 Constraints: do not pin torch; do not include tests or fixtures in the wheel.


Prompt 5.2: README and docs

 Context: Phase 5, task 5.2 of @docs/BUILD_PLAN.md.
 Goal: write README.md and docs/{quickstart,input-
 contract,limitations,architecture}.md. The README needs a one-paragraph
 pitch, a quickstart of at most five commands, the input contract
 (file:factory, input spec, EXAMPLE_INPUT), what works, what does not (meta-
 device limits, value-dependent ops, no dataflow edges, PyTorch only), a
 security note that the tool executes the code in the file you give it, and
 the roadmap.
 Done when: every command in the docs has been run by you in a clean
 environment and works; list each command and its result. Mark anything you
 could not run.
 Constraints: plain language; no claims that are not backed by a test or a
 measurement in this repo; no badges for services we do not use.


Prompt 5.3: release workflow




                                                                                        24 / 31
<PARSED TEXT FOR PAGE: 25 / 31>
 Context: Phase 5, task 5.3 of @docs/BUILD_PLAN.md.
 Goal: add .github/workflows/release.yml that, on a tag matching v*, builds
 the UI and the wheel, publishes to TestPyPI, waits for manual approval
 through an environment, then publishes to PyPI. Use PyPI trusted publishing
 (OIDC), with no API tokens in secrets. Add CHANGELOG.md with a 0.1.0 entry.
 Done when: the workflow validates with actionlint if installed; explain which
 steps cannot be tested without a real tag and what I must configure on PyPI
 and GitHub (environments, trusted publisher fields).
 Constraints: no secrets in the repository.




Phase 6: validation with real users
Phase 6 answers one question with evidence: does the tool make people find shape bugs
and understand large models faster than their usual workflow, enough to justify building
editing next? Rough effort: about 2 weeks including recruiting (my estimate, not data).

Study design

Run 5 to 10 people through three tasks, each once with the tool and once without.
Without means their normal workflow: print statements, torchinfo , a debugger. Use two
equivalent model variants (A and B) per task and alternate which variant gets the tool, so
learning effects cancel out.


 Task               Model                      What the participant        Measure
                                               must do

 1. Shape bug       A model of about 15        Name the failing module     Time to locate;
                    modules with a seeded      and the cause               correct or not
                    mismatch deep inside

 2. Silent          A model whose loss uses    Find the line that causes   Time to locate;
 broadcast          (N,) against (N,1)         the wrong shape             correct or not

 3. Understand a    A GPT-2-sized              Say which module has        Time; number of
 big model          transformer built from     the most parameters,        correct answers
                    its Hugging Face config    how many repeated
                                               blocks there are, and
                                               what shape enters the
                                               final layer




                                                                                             25 / 31
<PARSED TEXT FOR PAGE: 26 / 31>
Also ask each participant to bring one model of their own. Record whether it loads.
Failures here are the most valuable data you will collect.

One week later, ask two questions: "Have you opened it again?" and "What stopped you?"

Criteria, written before you test

These thresholds are my suggestions. Change them now if you disagree, and then do not
change them after seeing results.

    Success: median time to locate drops by at least 30% on at least 2 of the 3 tasks.
    Success: at least half of the participants' own models load, or fail with a message they
    can act on.
    Success: at least half say they would keep it open while working, and at least 2 come
    back unprompted within a week.

Decisions the results trigger


 Result                                          What to do

 No speed gain on tasks 1 and 2                  Drop code editing from the roadmap. The
                                                 live shape view is not paying for itself.

 Gains only on task 3                            Reposition as a model explorer for reading
                                                 and teaching. Skip write-back to code.

 More than half of own models fail to load       Fix robustness before anything else.

 People ask what the values and gradients        Build the runtime-statistics probe next.
 are doing


With 5 to 10 people this is direction, not statistics. Stars on GitHub are a weak signal.
Issues and pull requests from strangers are a stronger one.

Prompt 6.1: study materials




                                                                                              26 / 31
<PARSED TEXT FOR PAGE: 27 / 31>
 Context: Phase 6 of @docs/BUILD_PLAN.md.
 Goal: create a study/ folder with (1) for each of the three tasks in the
 plan, two equivalent model variants A and B (same structure and difficulty,
 different sizes and names) as runnable .py files with a build() function; (2)
 an answer key listing the correct module, line and cause for tasks 1 and 2
 and the correct answers for task 3; (3) a one-page participant instruction
 sheet; (4) a CSV template to log participant id, task, variant, condition
 (tool or no tool), seconds to answer, correct yes or no, and notes; (5) a
 counterbalancing table that assigns variants and conditions for 8
 participants.
 Done when: every variant imports and its seeded bug fails as described (show
 the output), and `neuratrace serve` loads each one.
 Constraints: no hints in the file names or comments; keep each model under 5M
 parameters except task 3, which uses a Hugging Face GPT-2 config.




After the MVP
Each later stage starts only when Phase 6 results or real user requests call for it, in
roughly this order.


 Order    Capability             Start only if                 Notes

 1        Runtime statistics     Testers ask what values       Module hooks record abs min
          probe                  and gradients are doing       and max, mean, standard
                                                               deviation, norms, NaN and inf
                                                               counts and headroom against
                                                               the dtype limit, drawn as
                                                               colour on the tree. A flight
                                                               recorder keeps the last N
                                                               steps and dumps them when
                                                               something trips. Hugging
                                                               Face's overflow detector
                                                               prints such a dump as plain
                                                               text for the last 21 frames.
                                                               torchexplorer does not log in
                                                               eval mode and mostly fails on
                                                               Hugging Face transformers.
                                                               Comgra lists anomaly
                                                               detection as future work.




                                                                                               27 / 31
<PARSED TEXT FOR PAGE: 28 / 31>
Order   Capability         Start only if                Notes

2       Trace diff         The probe exists             Compare two traces: fp32
                                                        against bf16, before against
                                                        after a fix, a model against its
                                                        quantized or converted copy.

3       Checkpoint         People want to look inside   Safetensors supports lazy
        browser            weights                      loading of single tensors and
                                                        is zero-copy on CPU, so
                                                        heatmaps and statistics of one
                                                        matrix need no full model load.

4       Patch layer with   Browsing weights is used     Edits live as deltas over
        preview                                         untouched base files.
                                                        "Proposed" applies a delta
                                                        temporarily and compares
                                                        outputs on a test set. "Actual"
                                                        saves a delta file. A LoRA
                                                        adapter is the same kind of
                                                        object. Editing research warns
                                                        that sequential edits
                                                        eventually collapse the model:
                                                        ROME-style editing failed
                                                        between about 100 and 1,000
                                                        edits in one study, and MEMIT
                                                        after roughly 1,400 on GPT-J.
                                                        Show side effects, not only
                                                        the intended change.

5       Code write-back    Testers want to edit from    Rewrite only literal
                           the viewer                   constructor arguments, for
                                                        example nn.Linear(512,
                                                        1024) , with a syntax-tree tool
                                                        such as libcst. After a size
                                                        change, offer to fix the
                                                        downstream lines that now
                                                        break. Refuse and jump to the
                                                        line when a value comes from
                                                        a config, loop or helper.




                                                                                           28 / 31
<PARSED TEXT FOR PAGE: 29 / 31>
 Order   Capability           Start only if              Notes

 6       Dataflow edges       Skip connections matter    Use torch.export where it
                              to users                   succeeds and fall back to the
                                                         hierarchy view where it does
                                                         not. Model Explorer already
                                                         accepts PyTorch exported
                                                         programs.

 7       Keras 3 adapter      Users ask for it           Keras 3 runs on JAX, PyTorch
                                                         and TensorFlow, which
                                                         matters because TensorFlow
                                                         entered maintenance mode in
                                                         December 2026.

 8       Notebook bridge      Training from a notebook   Build on NNsight rather than
                              is wanted                  writing new hooks. It turns an
                                                         experiment into a serialized
                                                         intervention graph that can
                                                         run where the model lives.

 9       VS Code panel and    Daily use is confirmed     Host the same web UI in a VS
         desktop shell                                   Code webview and in a Tauri
                                                         or Electron window.


Undefined item: reconstruction experiments. Decide what this means before scoping it.
Candidates are rebuilding a layer from a low-rank or quantized approximation and
measuring the damage, training a sparse autoencoder or transcoder to reconstruct
activations, or removing a layer and re-growing it.


Risks and responses
The biggest risks are weak demand and scope growth, not technology. Phases 0 to 2
already produce a useful command-line tool, so you can stop there with something worth
keeping.




                                                                                          29 / 31
<PARSED TEXT FOR PAGE: 30 / 31>
Risk                    Why it matters                   Response

Meta-device gaps        Value-dependent operations       Report a readable error. Add a
                        such as nonzero() and            fallback that builds small
                         item() fail, and some Hugging   models on CPU with a tiny
                        Face architectures or custom     batch. Keep a public
                        operations may not run on        compatibility list of tested
                        meta tensors                     architectures.

Running user code       The tool executes the file you   Subprocess with a timeout,
                        give it                          localhost binding, Host and
                                                         Origin checks, and a plain
                                                         warning in the README

PyTorch version drift   Meta behaviour and dispatch-     CI matrix across PyTorch
                        mode APIs change between         versions. Keep the dispatch-
                        releases                         mode warnings optional.

Competition             torchvista exists, and Google    Differentiate on the live code
                        could add live views to Model    link, rolled large models and,
                        Explorer                         later, runtime statistics. Search
                                                         the landscape again before
                                                         launch.

Weak demand             The comparable debugging         Phase 6 is a gate. Build no
                        tools I found are free open-     editing before it passes.
                        source projects

Scope creep             The original vision is large     The non-goals list, one task per
                                                         session, and "no new features"
                                                         in CLAUDE.md

Plausible but wrong     Claude Code can write code       Tests first, differential tests
generated code          that looks right and is not      against real CPU runs, reading
                                                         every diff, and /code-review
                                                         before each merge

Viewer slowness on      Thousands of modules             DOM budget test and
huge models             expanded at once                 windowed rendering from
                                                         Phase 3

Name clash              The name may already be          Check in Phase 0, before
                        taken on PyPI or GitHub          anything is published




                                                                                           30 / 31
<PARSED TEXT FOR PAGE: 31 / 31>
 Risk                      Why it matters                   Response

 Solo time                 The project competes with        Phases are one to two weeks
                           study, work and other projects   each, and every phase ends in
                                                            something usable




Sources
Pages opened while preparing this plan. Sizes and memory figures marked "my
arithmetic" in the text are calculations, not quotations.

    Model Explorer: graph visualization for large model development (Google Research)
    Model Explorer on GitHub
    PyTorch meta device documentation
    torchvista: interactive PyTorch visualization for notebooks
    nnviz-live on PyPI
    torchexplorer on GitHub
    Comgra: a tool for analyzing and debugging neural networks
    Hugging Face Transformers debugging guide
    A Comprehensive Study on Deep Learning Bug Characteristics
    Silent Bugs in Deep Learning Frameworks: Keras and TensorFlow
    Taxonomy of Real Faults in Deep Learning Systems
    PrototypeML: a neural network integrated design and development environment
    NNsight and NDIF
    Model Editing at Scale leads to Gradual and Catastrophic Forgetting
    safetensors README
    Google ends TensorFlow development (Techzine)
    Best practices for Claude Code




                                                                                            31 / 31
