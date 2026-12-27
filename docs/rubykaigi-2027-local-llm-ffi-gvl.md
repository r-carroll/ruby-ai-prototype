# RubyKaigi 2027 CFP: Local LLM Inference in Ruby via `llama.cpp`

**Idea #2 — Local LLM Inference in Ruby via `llama.cpp`, GVL Release, Streaming Callbacks, and Surviving ABI Mismatches**

This document is a complete, public-safe write-up for a 30-minute RubyKaigi 2027 talk. It is grounded in the files already in this repository: the Sentiment Omikuji app, the hand-written ONNX Runtime FFI binding, the Japanese BERT tokenizer, and the recorded segfault / ABI notes. Mentions of other Ruby applications stay generic.

- Conference: [RubyKaigi 2027](https://rubykaigi.org/2027/), 14–16 April 2027, Miyazaki, Japan
- CFP: [https://cfp.rubykaigi.org/events/2027/](https://cfp.rubykaigi.org/events/2027/)
- CFP closes: **17 January 2027, 23:59 JST** (17 January 2027, 9:59 AM ET)
- Format: in-person, 30-minute talk, English recommended
- Target ship date for gem + numbers + crash repro: a few days before the CFP close

RubyKaigi is a technical conference about the Ruby language, its implementations, libraries, and ecosystem. The talk is about FFI/Fiddle, C extensions, GVL release, callback safety, `TypedData` lifetime, GC compaction, and ABI crash forensics. Local LLM inference is the workload that makes those problems unavoidable.

---

## Table of contents

1. [CFP proposal draft](#1-cfp-proposal-draft)
2. [Ground-truth connection to this repository](#2-ground-truth-connection-to-this-repository)
3. [Technical architecture and design](#3-technical-architecture-and-design)
4. [Benchmark and reproduction plan](#4-benchmark-and-reproduction-plan)
5. [Realistic 2-week build plan](#5-realistic-2-week-build-plan)
6. [30-minute talk outline](#6-30-minute-talk-outline)
7. [What you get beyond RubyKaigi](#7-what-you-get-beyond-rubykaigi)
8. [Appendix: public source map](#8-appendix-public-source-map)

---

## 1. CFP proposal draft

### 1.1 Title options

Pick one primary title for the form. Keep the others as backups if a reviewer asks for a sharper angle.

1. **Calling `llama.cpp` from Ruby without freezing the VM: GVL release, streaming callbacks, and ABI crash forensics**
2. **The segfault was the easy part: binding `llama.cpp` in Ruby with Fiddle, `rb_thread_call_without_gvl`, and struct-layout probes**
3. **Ruby threads, native token loops, and a SIGSEGV that looked like a correct binding**

Recommended primary title: option 1. It names the three technical pillars reviewers can score, and it does not sound like a product demo.

### 1.2 Abstract (CFP-length)

Existing Ruby bindings for `llama.cpp` already generate text. This talk is about the Ruby runtime problems those bindings still leave on the table.

`llama.cpp` spends tens to hundreds of milliseconds inside native code for every decode step. If that call holds the GVL, every other Ruby thread in the process stalls: Puma workers, Solid Queue threads, a heartbeat that should still print while tokens stream. Releasing the GVL with `rb_thread_call_without_gvl` (or Fiddle’s `need_gvl: false`) is necessary and insufficient. Token streaming wants to call back into Ruby. Native callbacks, `Fiddle::Closure`, and `llama.cpp`’s `abort_callback` / `progress_callback` all have GVL and thread-identity rules. Calling Ruby from a ggml worker thread without those rules is undefined behavior.

The second half of the talk is crash forensics. This repository already contains a hand-written ONNX Runtime FFI binding that loads `OrtGetApiBase`, walks a function-pointer table, and then dies with Signal 11. The notes record an ABI / shared-library mismatch. `llama.cpp` is a harder version of the same class of bug: `llama_model_params` and `llama_context_params` are passed and returned **by value**, `llama_batch` is a by-value struct of pointers, boolean fields are packed specifically “to avoid misalignment during copy-by-value,” and the public C API is moving (`llama_decode` is already marked deprecated in current `llama.h`). A binding that is “code-complete” against yesterday’s header can still jump into the wrong bytes.

The talk shows a minimal Fiddle prototype, a small C extension that owns lifetime with `TypedData`, a GVL-safe streaming design (Ruby-side token loop plus a native ring buffer, with callbacks used only where they are safe), and a reproducible ABI mismatch that is diagnosed with `sizeof` probes, `lldb`, and library-identity checks. Benchmarks compare tokens/sec against native `llama-cli`, measure Ruby thread latency with and without GVL release, and report RSS overhead.

### 1.3 Detailed description / pitch

#### Why this is a RubyKaigi talk

RubyKaigi reviewers have already seen wrappers. `llama_cpp` (C extension), `rllama` (ruby-ffi), and smaller weekend bindings can load a GGUF file and emit text. A proposal that stops at “I called `llama_decode` from Ruby” will not clear the bar.

The proposal is accepted or rejected on Ruby internals:

| RubyKaigi topic | How this talk uses it |
| --- | --- |
| Fiddle / FFI | Minimal binding against `libllama`, including by-value structs and function-pointer callbacks |
| C extensions | `TypedData`, dfree/dsize/dcompact, explicit GVL release around decode |
| GVL | `rb_thread_call_without_gvl` during `llama_decode`; measured thread stall when the GVL is held |
| Callbacks | `Fiddle::Closure` reacquires the GVL; ggml threads are not Ruby threads; abort callbacks must not touch the Ruby heap |
| Memory safety | Native model/context lifetime vs GC, compaction, keep-alive of `MemoryPointer` buffers |
| ABI debugging | Struct size/offset probes, by-value vs pointer mistakes, mismatched `libllama` vs headers, SIGSEGV reproduction |

The Sentiment Omikuji prototype in this repository is the origin story, and it stays a supporting exhibit. The app already runs local BERT inference through the `onnxruntime` gem, tokenizes Japanese with MeCab / WordPiece, and generates fortunes with a Markov chain because a robust in-process generative path was not yet in place. An earlier manual FFI path against ONNX Runtime is preserved in `ruby/app/lib/onnx_runtime_manual.rb` and `ruby/FFI_APPROACH_NOTES.md`. That path segfaulted. The talk uses that crash as the first forensic case, then repeats the method on `llama.cpp`.

#### Differentiation from “I wrapped `llama.cpp`”

State this explicitly in the CFP details field:

- **Existing bindings already exist.** The talk surveys `llama_cpp`, `rllama`, and smaller wrappers only long enough to show what they optimize for (API coverage, install convenience) and what a RubyKaigi talk still needs to measure (GVL hold time, callback thread identity, ABI pin).
- **The generation loop is a teaching instrument.** A Ruby-side loop (`tokenize` → `decode` → `sampler_sample` → `token_to_piece`) makes GVL boundaries visible. A single native `generate()` black box hides them.
- **Streaming is a concurrency problem.** Yielding a Ruby block after each token is easy if decode held the GVL the whole time. The interesting design is: release the GVL for decode, reacquire it to yield, and never let a native worker thread call `rb_yield`.
- **The crash is part of the content.** The ONNX Runtime notes in this repo already describe a Signal 11 during API-base initialization. The talk reproduces a controlled `llama.cpp` ABI mismatch (wrong `sizeof(llama_context_params)`, by-value struct passed as a pointer, or a `libllama` built from a different commit than the headers) and walks the diagnosis.
- **The deliverable is evidence.** Reviewers should see a public gem or prototype, a crash repro script, and benchmark tables, submitted with the CFP or linked from it.

#### What the audience will be able to do afterward

- Decide when Fiddle is enough and when a C extension is required for a native library with by-value structs.
- Release the GVL around a long native call and prove that other Ruby threads kept running.
- Stream results from native code without calling Ruby APIs off the GVL.
- Wrap native pointers in `TypedData` so GC and compaction cannot free a live `llama_context`.
- Diagnose a native binding crash that “should have worked” because the Ruby source looked correct.

#### Scope the talk will refuse

- Model quality, prompt engineering, or “Ruby can do AI too.”
- GPU offload, multi-GPU split, speculative decoding, or server-mode `llama.cpp`.
- Replacing Puma, Solid Queue, or the Markov fortune generator in the demo app.
- A claim that this gem should displace existing `llama.cpp` Ruby bindings. The gem is a laboratory for the runtime questions.

### 1.4 Suggested CFP form fields

RubyKaigi CFP forms typically ask for title, abstract, details, and speaker information. Paste from the sections above. If a “pitch to reviewers” box exists, use this:

> This is a Ruby internals talk that happens to use `llama.cpp` as the native library. The core material is GVL release around CPU-bound native work, safe streaming across the C/Ruby boundary, `TypedData` lifetime, and ABI mismatch forensics. The crash narrative is grounded in a public ONNX Runtime FFI binding in `r-carroll/ruby-ai-prototype` that already segfaulted during initialization. Existing `llama.cpp` Ruby gems are acknowledged; the contribution is the measurement and the failure analysis.

Speaker constraints from the official CFP:

- Talks are 30 minutes.
- English is recommended; Japanese is allowed, with simultaneous interpretation.
- Speakers must attend in person in Miyazaki. Remote and pre-recorded talks are not offered.
- Submission requires a GitHub and/or Twitter account.
- Accepted talks must follow the Anti-Harassment Policy.
- Accepted speakers receive conference and party admission. All applicants can buy a Super Early Bird ticket.

### 1.5 Submission notes

**Deadline.** The CFP closes **17 January 2027 at 23:59 JST** (9:59 AM ET the same calendar day). Treat 16 January as the last comfortable submission day so a form or network failure still leaves a retry window.

**Submit early.** The official CFP text encourages early submission: earlier proposals are more likely to receive reviewer feedback. A practical calendar:

| Date | Action |
| --- | --- |
| 27 Dec 2026 | This write-up lands. CFP is already open (~21 days remaining as of this draft). |
| 4–6 Jan 2027 | First CFP paste: title, abstract, details. Link this document and the public repo. Mark the implementation as in progress if the gem is not tagged yet. |
| 10–12 Jan 2027 | Update the proposal with benchmark numbers, the crash repro URL, and a 30-second demo description. |
| 16 Jan 2027 | Final edit. Confirm in-person attendance, talk language, and that every linked artifact is public. |
| 17 Jan 2027, 23:59 JST | Hard close. |

Early submission without numbers is still useful. Reviewers can comment on whether the GVL/ABI framing is sharp enough. Waiting until 17 January for a perfect gem throws away that feedback window.

**Public artifacts to link**

- This repository, especially `ruby/app/lib/onnx_runtime_manual.rb` and `ruby/FFI_APPROACH_NOTES.md`
- The new gem or prototype (separate public repo or a clearly marked directory added later; this CFP document does not change application code)
- `repro/abi_mismatch.rb` (or equivalent) that crashes on purpose and documents the expected diagnosis
- Benchmark script and a short results table

**Language.** Submit in English unless the speaker is substantially stronger live in Japanese. The technical vocabulary (GVL, ABI, `TypedData`, by-value structs) is easier to keep precise in English for this audience, and the CFP recommends English.

---

## 2. Ground-truth connection to this repository

The crash-forensics arc is already in the tree. The talk should cite these files by path so a reviewer can verify every claim.

### 2.1 Sentiment Omikuji: local inference, then a retreat from native bindings

The root [README.md](../README.md) describes Sentiment Omikuji as a Japanese sentiment web app that combines BERT with a generative model, and it points readers to [`ruby/FFI_APPROACH_NOTES.md`](../ruby/FFI_APPROACH_NOTES.md) for the inference implementation history.

What the running app actually does today:

- [`omikuji_app/config/initializers/model_loader.rb`](../omikuji_app/config/initializers/model_loader.rb) loads an ONNX BERT session through the `onnxruntime` gem and a Hugging Face tokenizer from `tokenizer.json`. Model load is deferred to the Solid Queue worker (`omikuji_app/bin/jobs`) because eager load took on the order of 40 seconds and must not block boot.
- [`omikuji_app/app/services/sentiment_analysis_service.rb`](../omikuji_app/app/services/sentiment_analysis_service.rb) segments Japanese with MeCab, encodes to `input_ids` / `attention_mask`, runs `OnnxRuntime::Model#predict`, and softmaxes the logits.
- [`omikuji_app/app/jobs/fortune_generation_job.rb`](../omikuji_app/app/jobs/fortune_generation_job.rb) runs sentiment, then fortune generation, then broadcasts via Solid Cable.
- [`spec/architecture.md`](../spec/architecture.md) and [`spec/design_overview.md`](../spec/design_overview.md) describe the “ear” as BERT/ONNX and the “voice” as a Markov service. [`spec/roadmap.md`](../spec/roadmap.md) still lists `rinna/japanese-gpt2-small` ONNX as a future engine. The Rails architecture page states the same split: BERT for analysis, Markov for generation.
- [`omikuji_app/config/puma.rb`](../omikuji_app/config/puma.rb) already documents the GVL in operational language: more threads help throughput until the GVL makes extra threads degrade latency. That comment is the production reason a decode loop must not hold the GVL.

The application-level workaround is visible: inference was moved into Solid Queue so the web process stays responsive. That is a correct Rails design. It does not answer the runtime question. A background thread that holds the GVL for a multi-second native call still stalls every other Ruby thread in that process, including the queue supervisor if it shares the process (`SOLID_QUEUE_IN_PUMA`).

### 2.2 The manual ONNX Runtime FFI binding

[`ruby/app/lib/onnx_runtime_manual.rb`](../ruby/app/lib/onnx_runtime_manual.rb) is a complete teaching specimen of a native ML binding written in Ruby:

1. `extend FFI::Library` and `ffi_lib` a `libonnxruntime.dylib` path (default: next to the Ruby file, overridable with `ORT_LIB_PATH`).
2. `attach_function :OrtGetApiBase, [], :pointer`.
3. Read the first pointer of `OrtApiBase`, wrap it as `GetApi(uint32_t) -> OrtApi*`, and request API version 14.
4. Overlay an `FFI::Struct` named `OrtApi` on the returned table.
5. Reach later functions (`CreateCpuMemoryInfo`, `CreateTensorWithDataAsOrtValue`, `GetTensorMutableData`) by **manual byte offset**: `@api_struct_ptr + (index * 8)`.
6. Build INT64 tensors, call `Run`, read two float logits, and `Release*` the native objects.

The comments in that file are already a RubyKaigi slide:

- “This order MUST match `onnxruntime_c_api.h` for the loaded version.”
- The `OrtApi` layout in the Ruby file stops after the early Create/Release entries and notes that there are many more fields.
- “Update these if you get segfaults on different versions!” sits directly above the hardcoded indices 36, 37, and 43.

That is an ABI contract written as comments. If the loaded library’s `OrtApi` table has a different field order, a different pointer width assumption, or a different API version, `get_func(36, ...)` calls whatever happens to live at that offset.

The high-level session code also shows lifetime hazards the `llama.cpp` work will inherit:

- `kept_alive` holds `MemoryPointer` objects so tensor buffers survive `Run`.
- Input name pointers are created with `FFI::MemoryPointer.from_string` and stored in arrays that must stay referenced.
- Output extraction assumes a `[1, 2]` float tensor instead of querying shape, which is acceptable for a prototype and unacceptable for a gem.

The CLI prototype around this binding lives under `ruby/app/`:

- [`ruby/app/lib/japanese_bert_tokenizer.rb`](../ruby/app/lib/japanese_bert_tokenizer.rb) — NFKC normalize, MeCab via `natto`, greedy WordPiece, `[CLS]`/`[SEP]`, pad to 128.
- [`ruby/app/lib/japanese_sentiment_analyzer.rb`](../ruby/app/lib/japanese_sentiment_analyzer.rb) — the later path that uses the packaged `onnxruntime` gem.
- [`ruby/app/Gemfile`](../ruby/app/Gemfile) — `natto`, `onnxruntime`, and `ffi` kept “just in case.”
- [`ruby/app/test/test_onnx_runtime.rb`](../ruby/app/test/test_onnx_runtime.rb) — smoke test against a tiny `AddOne` ONNX model exported by [`ruby/app/test/test_add_export.py`](../ruby/app/test/test_add_export.py).

Tokenizer note that belongs in the talk: BERT needed a Ruby-side tokenizer because the ONNX graph consumes integer tensors. `llama.cpp` owns tokenization in C (`llama_tokenize` / `llama_token_to_piece` on `llama_vocab`). That moves one class of bugs out of Ruby and creates another: token piece buffers, UTF-8 boundaries, and who is allowed to allocate the output `String`.

### 2.3 The recorded segfault / ABI notes

[`ruby/FFI_APPROACH_NOTES.md`](../ruby/FFI_APPROACH_NOTES.md) is the forensic primary source. Status as of January 2026:

- The manual FFI implementation is described as code-complete with respect to the C API bindings: it loads the dylib, finds `OrtGetApiBase`, and defines `OrtApi` structs and function pointers.
- A persistent **Segmentation Fault (Signal 11)** occurred during initialization, specifically when calling `OrtGetApiBase` or accessing the API struct.
- The notes diagnose an **environmental / ABI conflict (“DLL Hell”)**: binary incompatibility between the Ruby process and the downloaded `libonnxruntime` binary.
- Architecture was checked as `arm64`.
- The suspected mechanism is a generic macOS binary linking against system libraries (C++, `libSystem`, and similar) that clash with versions already loaded by the Ruby interpreter or its extensions, including `ffi` itself.
- Symptom: immediate process termination on touching the C API symbols.
- Resume plan recorded in the notes: build ONNX Runtime from source against the same libraries as Ruby, look for a static build, or run in a Linux container with a controlled `LD_LIBRARY_PATH`.
- Outcome: the project switched to the `onnxruntime` gem, which manages the native library.

The talk should treat those notes as a hypothesis that was good enough to ship the app, and then redo the diagnosis with instruments. A correct forensic sequence is:

1. Confirm the crash address (`lldb`, macOS crash report, `dmesg` on Linux).
2. Identify which `libonnxruntime` / `libllama` image is actually mapped (`vmmap`, `/proc/<pid>/maps`, `DYLD_PRINT_LIBRARIES`).
3. Compare that image’s identity to the headers the binding was written against (`llama_version()`, `OrtGetApiBase()->GetVersionString()`, `otool -L` / `ldd`).
4. Check struct layout independently of Ruby: a 20-line C program that prints `sizeof` and `offsetof` for every field the binding uses.
5. Only then blame “DLL Hell,” a wrong function-pointer index, a by-value struct passed as a pointer, or a callback invoked on a non-Ruby thread.

The ONNX notes jumped from “Signal 11 on `OrtGetApiBase`” to “ABI conflict.” That jump may be right. The talk’s job is to show how to prove it, because `llama.cpp` can crash for layout reasons even when the `.so` was built on the same machine five commits later.

### 2.4 Why `llama.cpp` is the right next native library

ONNX Runtime’s C API is a versioned function-pointer table. `llama.cpp`’s C API is a moving set of functions that pass large parameter structs **by value**. Current upstream `include/llama.h` (ggml-org/llama.cpp) is the reference for the prototype. Facts that matter for a Ruby binding:

- `llama_model_default_params(void)` and `llama_context_default_params(void)` **return structs by value**.
- `llama_model_load_from_file(path, llama_model_params params)` and `llama_init_from_model(model, llama_context_params params)` **take those structs by value**.
- `llama_decode(ctx, llama_batch batch)` takes `llama_batch` by value. `llama_batch` is `{ int32_t n_tokens; llama_token *token; float *embd; llama_pos *pos; int32_t *n_seq_id; llama_seq_id **seq_id; int8_t *logits; }`.
- `llama_batch_get_one` returns `llama_batch` by value and is already marked deprecated in current headers, in favor of an extended batch API. A binding that hardcodes today’s helpers will rot.
- `llama_context_params` contains enums, floats, function pointers (`cb_eval`, `abort_callback`), and a trailing block of `bool`s. The header comment says the booleans are kept together “to avoid misalignment during copy-by-value.”
- `llama_model_params` likewise ends with a packed boolean group and a `progress_callback`.
- Decode can be aborted through `abort_callback` / `llama_set_abort_callback`. The header notes that abort currently works only with CPU execution. `llama_decode` returns `2` when aborted.
- Logging is a process-wide callback: `llama_log_set(ggml_log_callback, user_data)`.

Every one of those points is a Ruby FFI footgun. By-value return of a large struct uses a platform ABI rule (hidden sret pointer on many SysV targets) that Fiddle and ruby-ffi must be told about. Passing a `Fiddle::Pointer` where the callee expects the struct bytes in registers or on the stack is an instant crash or silent corruption. Adding one field to `llama_context_params` in a new `llama.cpp` commit changes `sizeof` and every subsequent offset.

### 2.5 Existing `llama.cpp` Ruby bindings (acknowledge, then differentiate)

Public ecosystem, as of this draft:

| Project | Style | Relevance to this talk |
| --- | --- | --- |
| [`yoshoku/llama_cpp.rb`](https://github.com/yoshoku/llama_cpp.rb) (`llama_cpp` gem) | C extension, version-pinned to a `llama.cpp` commit | Shows the cost of tracking a fast C API. Changelog notes a rewrite to thinner bindings because upstream moves quickly. Useful as a comparison target for GVL hold time and streaming, not as a competitor to “replace.” |
| [`docusealco/rllama`](https://github.com/docusealco/rllama) (`rllama` gem) | ruby-ffi, higher-level generate API with a Ruby block for streaming | Streaming is implemented as a Ruby-side loop that yields pieces. That is the safe default this talk also recommends. The open question is whether each `llama_decode` releases the GVL (`blocking: true` in ruby-ffi) and how log callbacks interact with Ruby threads. |
| Smaller wrappers such as `llama-rb` | Thin `predict` API | Demonstrates demand; not a runtime case study. |

ruby-ffi and Fiddle do **not** share the same GVL default:

- **Fiddle::Function** defaults to `need_gvl: false`. The C function runs under `rb_thread_call_without_gvl`. `need_gvl: true` is required if the callee will enter Ruby.
- **ruby-ffi** defaults to holding the GVL. A long native call needs `blocking: true` on `attach_function` to release it. The ONNX manual binding in this repo uses ruby-ffi and does not set `blocking: true` on `Run`. Even a crash-free version of that file would stall other Ruby threads during inference.

That default difference is a slide by itself.

---

## 3. Technical architecture and design

### 3.1 Design goals for the 2-week prototype

The prototype, working name `llama_gvl` or similar, should be small enough to finish and complete enough to demo:

1. Load one CPU GGUF model (a small instruct model, Q4, a few hundred MB to ~2 GB).
2. Tokenize a prompt, run a greedy or temperature decode loop, detokenize pieces.
3. Offer `generate(prompt) { |piece| ... }` with the GVL released during native decode.
4. Keep a second Ruby thread responsive (counter, `Queue`, or HTTP ping) during generation.
5. Provide an abort path that does not call Ruby from a ggml worker.
6. Ship a crash repro that mismatches ABI on purpose and a probe that detects the mismatch before the jump.
7. Pin one `llama.cpp` commit and refuse to load a library whose `sizeof` probes disagree.

Out of scope for the CFP build: GPU, grammar sampling, chat templates beyond a single hardcoded prompt format, embeddings API, Windows, and Rails integration.

### 3.2 Minimal Fiddle vs C extension vs ruby-ffi

Use all three in the talk. Ship one primary path.

#### Fiddle (stdlib) — the teaching path

Fiddle is in the standard library / bundled gems, exposes `need_gvl`, and makes the ABI visible. A minimal decode call looks like this conceptually:

```ruby
require "fiddle"

lib = Fiddle.dlopen(ENV.fetch("LLAMA_LIB"))
llama_decode = Fiddle::Function.new(
  lib["llama_decode"],
  [Fiddle::TYPE_VOIDP, Fiddle::TYPE_VOIDP], # WRONG if llama_batch is by value
  Fiddle::TYPE_INT,
  need_gvl: false
)
```

The comment is the lesson. On current `llama.h`, `llama_decode` takes `struct llama_batch` by value. Declaring the second argument as `TYPE_VOIDP` is an ABI lie. Depending on the platform, the callee then interprets a pointer as `n_tokens` plus the first pointer fields, or reads batch fields from the wrong stack slots.

Fiddle can describe structs (`Fiddle::Importer`, `Fiddle::CStruct`), and it can pass struct pointers. Passing and returning large structs **by value** is the awkward part. The portable approach for the prototype:

- Write a tiny C shim, `llama_gvl_shim.c`, compiled against the pinned `llama.h`.
- The shim exports a boring ABI: pointers, integers, and caller-allocated out-params.
- Ruby Fiddle binds only to the shim.

Example shim surface:

```c
// All structs stay on the C side. Ruby never copies llama_context_params.
int llama_gvl_load(const char *path, int n_gpu_layers, void **model_out);
int llama_gvl_new_context(void *model, int n_ctx, int n_threads, void **ctx_out);
int llama_gvl_decode_one(void *ctx, int32_t token); // releases nothing; Ruby side drops GVL
int llama_gvl_sizeof_context_params(void);
int llama_gvl_sizeof_batch(void);
```

The shim is also the right place to call `llama_context_default_params()` and then set `n_ctx` / `n_threads` in C, where the by-value ABI is the compiler’s problem.

Fiddle remains useful without a shim for pointer-only functions: `llama_backend_init`, `llama_model_free`, `llama_free`, `llama_tokenize` (pointers and integers), `llama_token_to_piece`, `llama_get_logits_ith`.

#### ruby-ffi — the path this repo already used

The ONNX manual binding is ruby-ffi. A `llama.cpp` port in ruby-ffi would feel familiar, and `FFI::Struct` layouts are pleasant. Costs:

- Extra native gem (`ffi`) in the process, which the ONNX notes already listed as part of the loaded-library mix.
- GVL held unless every long call is marked `blocking: true`.
- By-value struct support exists but must be declared exactly; a layout drift still crashes.
- Callbacks (`FFI::Function`) reacquire the GVL, with special handling if the caller is not a Ruby thread.

For the CFP prototype, ruby-ffi is a comparison column in the benchmark table, not the primary implementation. The repo’s history makes that comparison honest.

#### C extension — the production path for lifetime and GVL

A C extension is justified when the binding must:

- Own `llama_model*` / `llama_context*` in `TypedData` with a destructor.
- Call `rb_thread_call_without_gvl` around decode, with an unblock function for `Thread#kill` / timeout.
- Keep Ruby objects alive with `RB_GC_GUARD` while native code reads their buffers.
- Register compaction callbacks so moved Ruby objects do not leave dangling interior pointers.

Sketch:

```c
static void *
nogvl_decode(void *arg)
{
    struct decode_args *a = arg;
    a->rc = llama_gvl_decode_one(a->ctx, a->token);
    return NULL;
}

static VALUE
rb_decode(VALUE self, VALUE token)
{
    struct llama_gvl_context *ctx = get_context(self);
    struct decode_args args = { .ctx = ctx->ctx, .token = NUM2INT(token), .rc = 0 };

    rb_thread_call_without_gvl(nogvl_decode, &args, unblock_decode, ctx);

    if (args.rc != 0)
        rb_raise(rb_eRuntimeError, "llama decode failed: %d", args.rc);
    return Qnil;
}
```

`rb_thread_call_without_gvl` requires that `nogvl_decode` touch no Ruby objects, allocate no Ruby strings, and call no Ruby C API. Token ids and native pointers are prepared while the GVL is held; the native call runs without it; error handling resumes after reacquire.

**Recommendation for the 2-week build:** C shim + C extension as the gem core; a `examples/fiddle_load.rb` that loads the shim (or a pointer-only subset of `libllama`) so the talk can show Fiddle live. Keep a one-file ruby-ffi experiment only if day 11 still has slack.

### 3.3 Releasing the GVL during token generation

A single `llama_decode` of one token on a small CPU model is often milliseconds to tens of milliseconds. A 128-token generation is a long time to hold the GVL. Prompt prefill (`n_tokens` ≫ 1) is worse.

Required behavior:

- Prefill and each decode step run without the GVL.
- Sampling can stay in C (still without the GVL) or return to Ruby between tokens (GVL held, cheap).
- Other Ruby threads must be able to run during decode. The demo is a thread that increments a counter or writes timestamps to a `Queue` every 10 ms.

Fiddle path: `need_gvl: false` on the shim’s `llama_gvl_decode_one`.

C-extension path: `rb_thread_call_without_gvl`.

ruby-ffi path: `blocking: true`.

**Thread-safety caveat.** `llama_context` is not a free-for-all. Two Ruby threads must not decode on the same context concurrently. The GVL being released means a second Ruby thread *can* enter the binding. The context object needs a `Mutex` (Ruby) or an equivalent native lock. Releasing the GVL without that lock creates a data race that looks like a Heisenbug.

**Unblock function.** If the user hits Ctrl-C or `Thread#kill`, Ruby needs a way to interrupt the native wait. `llama.cpp` provides `abort_callback`. The unblock function should set an atomic flag that the abort callback reads. The abort callback must not raise, allocate Ruby objects, or call `rb_funcall`.

```
Ruby thread A                     ggml / llama.cpp
-------------                     ----------------
prepare batch (GVL held)
rb_thread_call_without_gvl  --->  llama_decode
                                  ... CPU work ...
                                  abort_callback?  --> read atomic flag only
reacquire GVL
check rc, sample next token
yield piece to Ruby block
```

### 3.4 Safe token-streaming callbacks

There are three designs. Only two are acceptable.

#### Design A — Ruby-side loop (default, ship this)

```ruby
def generate(prompt, max_tokens:)
  tokens = tokenize(prompt)
  prefill(tokens) # GVL released inside native call
  max_tokens.times do
    token = sample            # native, GVL released
    break if eog?(token)
    piece = token_to_piece(token)
    yield piece if block_given?  # GVL held, safe
    decode_one(token)            # GVL released
  end
end
```

The Ruby block never runs inside native code. UTF-8 assembly (a single Japanese character can span tokens) happens in Ruby between native calls. This is the same shape as `rllama`’s public streaming API, with the GVL released around the native steps.

#### Design B — native ring buffer, Ruby drains it

Use this when native code produces pieces faster than a Ruby loop wants to re-enter, or when a future backend sampler emits tokens from C.

- Native decode thread (or the decode call itself) writes `{token_id, bytes}` into a preallocated ring.
- The writer never calls Ruby.
- A Ruby thread, holding the GVL, pops entries and yields.
- The ring uses atomics or a mutex that does not depend on the GVL.
- Overflow policy is explicit: block the producer, drop, or abort. Silent overwrite is a bug.

This design also works if `llama.cpp` later invokes a C callback from a worker: the callback only enqueues.

#### Design C — `Fiddle::Closure` / C callback into Ruby (demo the hazard, do not ship as default)

`Fiddle::Closure` reacquires the GVL if the current thread does not hold it (`ruby_thread_has_gvl_p` then `rb_thread_call_with_gvl`). That is safe only when the calling thread is allowed to acquire the GVL. A Ruby thread that released the GVL for `llama_decode` and then received a callback on **that same thread** can reacquire. A ggml worker thread created by `llama.cpp` is not a Ruby thread. Entering Ruby from it requires the VM’s rules for non-Ruby threads; getting this wrong crashes or deadlocks.

`llama_log_set` and `progress_callback` are the realistic callback surfaces. Safe policy:

- Log callback writes to a pipe or ring; a Ruby thread reads the pipe.
- Progress callback stores a float in an atomic; Ruby polls if the UI wants a load bar.
- Abort callback reads an atomic flag.
- No callback calls `rb_yield`, `rb_funcall`, or `rb_str_new` unless the implementation has proven the caller is a Ruby thread that can hold the GVL.

The talk should include a short, clearly labeled unsafe demo: a log callback that `puts` from whatever thread `llama.cpp` uses, run under a thread-stress loop. If it survives, explain why that build happened to call logs on the Ruby thread. If it crashes, the crash is the lesson. Do not leave the unsafe callback in the gem’s default path.

### 3.5 Memory lifecycle and GC compaction safety

Native objects outlive any single Ruby call and must not outlive their Ruby wrappers.

**Ownership**

| Native object | Owner | Free |
| --- | --- | --- |
| `llama_model*` | Model `TypedData` | `llama_model_free` in `dfree` |
| `llama_context*` | Context `TypedData`; holds a reference to its Model | `llama_free` in `dfree`, then drop Model ref |
| `llama_sampler*` | Sampler `TypedData` or context-owned | `llama_sampler_free` |
| token / piece buffers | Call-scoped; Ruby `kept_alive` or C stack / `ALLOCV` | end of call |
| callback closures | Process or context; must not be GC’d while registered | unregister, then free |

**Rules carried over from the ONNX manual binding**

- Any `Fiddle::Pointer` / `FFI::MemoryPointer` passed into native code must remain referenced until the native call returns. The ONNX file’s `kept_alive` array is the Ruby-level version of `RB_GC_GUARD`.
- Do not store a raw pointer extracted from a Ruby string (`StringValuePtr`) across a point where GC can run unless the string is guarded. Prefer copying prompt bytes into a native buffer owned by the call.
- `llama_model` must stay alive as long as any `llama_context` created from it. The Ruby Context object keeps the Model object in an instance variable; the C struct also keeps the model pointer, but the Ruby reference is what prevents `dfree` on the model.

**`TypedData` and compaction**

Ruby 3.x can compact the heap. `TypedData` objects can move. Native code must never hold a `VALUE` that it expects to remain at a fixed address unless that `VALUE` is registered. Practical rules for this gem:

- Native structs store C pointers (`llama_context*`), not Ruby `VALUE`s, wherever possible.
- If a callback `user_data` must point at a Ruby object, pin it (`rb_gc_register_address`) for the registration lifetime, or store an integer id in a C table and look the object up on the Ruby side.
- Implement `dcompact` if the wrapper caches pointers into Ruby-owned memory. If all cached pointers are native, `dcompact` can be `NULL`, and the talk should say why.
- `dsize` should report native RSS contributions (`llama` context memory is large) so `GC.stat` / ObjectSpace dumps are meaningful during the memory benchmark.
- Never call `rb_gc()` from a nogvl section.

**Finalizer vs `dfree`.** Prefer `dfree` on `TypedData`. A Ruby `ObjectSpace` finalizer runs later, can be delayed, and is a weaker fit for multi-gigabyte native heaps. Provide an explicit `close` that frees immediately and marks the wrapper closed so a later method call raises instead of using a dangling pointer.

**Process-wide init.** `llama_backend_init` once per process. `llama_log_set` once. Document that two copies of the gem loading two `libllama` images is unsupported.

### 3.6 Reproducing and diagnosing the ABI mismatch segfault

The prototype ships two repros.

#### Repro 1 — replay the ONNX case as a diagnostic checklist

Do not require the original crashing dylib if it is no longer on disk. Do ship a script that prints the identity of whatever ONNX Runtime library the current environment would load, plus the manual binding’s assumptions (API version 14, pointer-table indices 36/37/43, 8-byte slots). The talk can still walk `onnx_runtime_manual.rb` and `FFI_APPROACH_NOTES.md` line by line.

#### Repro 2 — controlled `llama.cpp` mismatch

Build or download **two** `libllama` artifacts from adjacent commits whose `llama_context_params` layout differs, or synthesize the mismatch without waiting for upstream:

1. Compile the shim against commit A headers.
2. At runtime, `dlopen` commit B’s `libllama` (or a deliberately wrong `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH`).
3. Before any decode, run probes:
   - `llama_gvl_sizeof_context_params()` from the shim (commit A)
   - a second probe binary compiled against commit B
   - `llama_version()` if the symbol exists
4. If sizes differ, raise a Ruby exception and refuse to continue.
5. A separate `repro/abi_mismatch_force.rb` skips the probe and calls through the stale layout so the crash can be shown under `lldb` on a disposable process.

Additional mismatch modes worth a unit test that expects a clean error, plus a force-crash flag for the talk:

| Mode | What is wrong | Typical symptom |
| --- | --- | --- |
| Stale struct size | Ruby or shim writes `n_threads` at the old offset | Nonsense thread counts, later crash in ggml |
| By-value vs pointer | Fiddle passes `TYPE_VOIDP` for `llama_batch` | Immediate SIGSEGV or wild `n_tokens` |
| By-value return | `llama_context_default_params` bound as returning a pointer | Crash on first context create |
| Wrong library | `libllama` from Homebrew, headers from a git checkout | Missing symbols or silent layout drift |
| Pointer width / packing | Binding assumes 8-byte packing that the compiler did not use | Field reads return garbage |
| Callback type | Log callback signature disagrees (`enum` vs `int`) | Crash on first log line |

**Diagnosis toolkit to demo**

```bash
# What actually loaded
ruby -e 'puts RbConfig::CONFIG["arch"]; puts RUBY_DESCRIPTION'
# Linux
ldd ./llama_gvl.so
cat /proc/$(pgrep -n ruby)/maps | grep llama
# macOS
otool -L ./llama_gvl.bundle
vmmap $(pgrep -n ruby) | grep -i llama

# Layout truth, independent of Ruby
cc -I/path/to/llama.cpp/include probe_layout.c -o probe_layout && ./probe_layout

# Crash
lldb -o run -o bt -o 'image list' -- ruby repro/abi_mismatch_force.rb
```

`probe_layout.c` prints `sizeof` and `offsetof` for `llama_model_params`, `llama_context_params`, and `llama_batch`. The gem’s boot path compares those numbers to the shim’s compiled-in values. A mismatch is a Ruby exception with both sizes in the message. That is the production fix for the class of bug that killed the ONNX manual binding.

---

## 4. Benchmark and reproduction plan

All numbers in the CFP update should come from one machine description: CPU model, core count, RAM, OS, Ruby version (`omikuji_app` currently pins 3.4.3), `llama.cpp` commit, model name, quantization, `n_ctx`, `n_threads`, and prompt token count. Publish the script with the results.

### 4.1 Tokens/sec vs native `llama-cli`

**Question.** How much overhead does the Ruby boundary add when the GVL is released and sampling stays in C?

**Method.**

1. Build `llama-cli` from the same pinned `llama.cpp` commit as the gem.
2. Use the same GGUF, same `n_ctx`, same thread count, same prompt, greedy decoding, fixed `n_predict` (for example 128).
3. Warm up one run. Measure five runs. Report median tokens/sec for prompt eval and generation separately if the tools expose both.
4. Compare:
   - native `llama-cli`
   - C-extension gem, GVL released, no streaming block
   - C-extension gem, GVL released, empty streaming block
   - Fiddle-to-shim path, same loop
   - optional: ruby-ffi with `blocking: true`

**Success bar for the CFP.** Generation tokens/sec within a small margin of `llama-cli` (single-digit percent if the loop is thin). A large gap means the Ruby loop is doing too much per token (allocations, repeated Fiddle lookups, GVL thrash). Fix the loop before writing the abstract’s performance sentence. Do not claim “as fast as C” without the table.

### 4.2 Ruby thread responsiveness with and without GVL release

**Question.** While generation runs, can another Ruby thread make progress?

**Method.**

```ruby
latencies = []
ticker = Thread.new do
  loop do
    t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    sleep 0.01
    latencies << (Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0)
  end
end

generate(prompt, max_tokens: 128) { |_piece| }

ticker.kill
# report p50 / p99 / max of latencies
```

Run twice:

- **Hold GVL:** Fiddle `need_gvl: true`, or C extension that calls `llama_decode` directly, or ruby-ffi without `blocking: true`.
- **Release GVL:** the shipping path.

**Expected result.** With the GVL held, ticker latency tracks decode time: p99 jumps to tens or hundreds of milliseconds, and a 128-token run produces a handful of ticker samples. With the GVL released, p99 stays near the 10 ms sleep plus scheduling noise, and the sample count matches wall-clock duration.

Also record a Puma-shaped variant if time allows: a tiny Rack app that returns `Time.now` while a background thread generates. This connects to the GVL comment already in `omikuji_app/config/puma.rb`.

### 4.3 RSS / memory overhead

**Question.** What does the Ruby process pay beyond the native model?

**Method.**

1. Record RSS of a bare `ruby` process.
2. Load the gem, no model. Record RSS (binding overhead).
3. Load the GGUF. Record RSS (weights + runtime).
4. Create a context with the benchmark `n_ctx`. Record RSS (KV cache).
5. Generate 128 tokens. Record peak RSS.
6. `close` the context and model, start GC, record RSS again.

Compare peak RSS to `llama-cli` on the same model. Report the Ruby delta separately from the model size so the number is not dominated by a 2 GB GGUF.

Watch for leaks: RSS that climbs across repeated `generate` calls usually means a context, sampler, or `MemoryPointer` that is not freed. The ONNX manual binding’s explicit `ReleaseValue` / `ReleaseMemoryInfo` calls are the checklist.

### 4.4 Clean minimal reproduction of the ABI mismatch crash

**Ship three files:**

1. `probe_layout.c` — prints sizes/offsets from the headers used to build.
2. `repro/abi_mismatch_detect.rb` — loads a mismatched library on purpose, runs the probe, exits nonzero with a readable error, **does not crash**.
3. `repro/abi_mismatch_force.rb` — skips the probe, performs the bad call, expected to SIGSEGV. Document that it must be run under a debugger or in a throwaway process.

The CFP can link the detect script safely. The force script is for the live demo and for reviewers who want to see the crash.

**Pass criteria**

- Detect script never segfaults; it names both layouts.
- Force script crashes on the mismatched pair and does not crash on the matched pair.
- `lldb` backtrace shows the faulting frame in `libllama` or in the shim, with `image list` identifying the loaded path.
- A short `FORENSICS.md` in the gem repo walks the same steps used on the ONNX notes: crash site, mapped library, header identity, layout probe, conclusion.

### 4.5 What not to benchmark

- GPU tokens/sec.
- Model quality or Japanese fluency. The Omikuji Markov voice is a product choice; this talk does not grade fortunes.
- Multi-user throughput of the Rails app. That mixes Solid Queue policy with GVL behavior. Keep the responsiveness test in a small Ruby script.

---

## 5. Realistic 2-week build plan

Calendar assumption: work starts 28 December 2026 and aims to freeze artifacts on 11–12 January 2027, leaving 13–16 January for CFP edits and reviewer-facing cleanup before the 17 January 23:59 JST close.

The CFP can be submitted earlier than the freeze (see §1.5). The build plan exists so the linked gem and numbers are real.

### 5.1 Milestones

| Milestone | Target | Done when |
| --- | --- | --- |
| M0 Pin | Day 1 | `llama.cpp` commit chosen; CPU `libllama` builds; `llama-cli` runs the chosen GGUF |
| M1 Probe | Day 2 | `probe_layout` prints sizes; shim returns the same sizes |
| M2 First tokens | Day 4 | Ruby loads the model and prints a completion, GVL still held |
| M3 GVL | Day 6 | Ticker test shows the stall with GVL held and the recovery with GVL released |
| M4 Stream + abort | Day 8 | Block yields pieces; Ctrl-C / abort flag stops decode; no Ruby calls from callbacks |
| M5 Lifetime | Day 9 | `close` + GC loop does not leak RSS; compaction smoke test passes |
| M6 Crash repro | Day 10 | Detect script errors cleanly; force script crashes only on mismatch |
| M7 Numbers | Day 11 | Tokens/sec, latency, RSS tables filled from the pinned machine |
| M8 Freeze | Day 12 | README, gemspec, repro, results, CFP links frozen |

### 5.2 Day-by-day schedule

**Day 1 — Pin and native baseline (M0)**  
Clone `llama.cpp` at a chosen commit. Build CPU-only shared libraries. Run `llama-cli` on one small GGUF. Record tokens/sec. Write down `sizeof` expectations from `probe_layout.c`. Do not write Ruby yet.

**Day 2 — Shim and layout probe (M1)**  
Implement `llama_gvl_shim.c` with load, context create, tokenize, decode-one, sample, token-to-piece, free. Export size probes. Compile the shim against the same headers as `libllama`. Fail the build if probes disagree with a checked-in expected-size file for this pin.

**Day 3 — Fiddle smoke test**  
`examples/fiddle_generate.rb` dlopens the shim, loads the model, generates 32 tokens, prints text. Keep-alive every buffer. No streaming. No GVL story yet. This file is the talk’s “minimal binding” demo.

**Day 4 — First tokens from a Ruby API (M2)**  
Wrap the Fiddle calls in a small Ruby class: `Model.load`, `Context#generate`. Still GVL-held if that is the accidental default of the first draft; add a comment that Day 5 will measure it. Handle EOG and UTF-8 piece assembly.

**Day 5 — Responsiveness harness**  
Write the ticker thread test. Run it against the Day 4 binding. Capture the stall. This measurement is the “before” slide.

**Day 6 — GVL release (M3)**  
C extension skeleton with `TypedData` for model and context. `rb_thread_call_without_gvl` around decode and prefill. Mutex per context. Re-run the ticker test. Keep the Fiddle example, and set `need_gvl: false` there too so both paths release the GVL.

**Day 7 — Streaming**  
`generate` yields pieces with the GVL held between native calls. Assemble UTF-8 so a multi-byte character is not split across yields if that is easy; otherwise yield bytes and document the encoding. Add a sampler in the shim (greedy first, temperature if cheap).

**Day 8 — Abort and callbacks (M4)**  
Atomic abort flag. Unblock function sets the flag. `llama_set_abort_callback` reads it. Log callback writes to a pipe, not to Ruby. Optional unsafe log demo lives under `repro/`, default off.

**Day 9 — Lifetime, GC, compaction (M5)**  
Explicit `close`. `dfree` order: context before model. Loop load/generate/close 50 times and watch RSS. Run with `GC.stress` and, if available, compaction. Fix any use-after-free. Add `dsize`.

**Day 10 — ABI mismatch repro (M6)**  
Build a second shim or a second `libllama` with a deliberately altered layout (even a local one-field padding change is enough). Detect script. Force script. `lldb` notes. Write the forensic checklist that also cites this repository’s ONNX notes.

**Day 11 — Benchmarks (M7)**  
Tokens/sec vs `llama-cli`, ticker p50/p99, RSS table. Re-run on a quiet machine. Save raw output.

**Day 12 — Freeze (M8)**  
README with install, pin, and “this is a research gem.” License. Tag. Update the CFP draft with links and numbers. Stop adding features.

**Days 13–14 — Buffer and CFP**  
Only bug fixes that affect the demo or the crash repro. Submit or update the CFP. Prepare the 30-minute outline’s live commands on the laptop that will travel to Miyazaki, plus a recorded fallback video for rehearsal (the conference itself does not accept pre-recorded talks).

### 5.3 Scope-cut rules

Cut in this order. Do not cut the GVL measurement or the ABI repro; those are the talk.

1. Drop ruby-ffi comparison timings.
2. Drop temperature sampling; ship greedy only.
3. Drop the Puma/Rack responsiveness variant; keep the ticker thread.
4. Drop Fiddle generation if the shim + C extension already demo Fiddle load and size probes. Keep at least one Fiddle file.
5. Drop compaction if the Ruby build in use makes it awkward; keep `GC.stress` and explicit `close`, and say so.
6. Drop abort-on-Ctrl-C integration; keep the atomic flag and a Ruby `abort!` method.
7. Use a smaller model or fewer threads rather than slipping the freeze date.
8. If Day 6 GVL release is not working, slip streaming, not the ticker measurement. A talk with a measured stall and a measured recovery still works. A talk with streaming and a frozen VM does not.

Never cut:

- Pinned `llama.cpp` commit
- Layout probe that refuses to run on mismatch
- GVL hold vs release ticker numbers
- Public crash repro
- Citation of the ONNX FFI files in this repository

### 5.4 Risks

| Risk | Mitigation |
| --- | --- |
| `llama.cpp` API drift during the two weeks | Pin a commit on Day 1; ignore master |
| By-value ABI consumes the Fiddle-only plan | Shim from Day 2; Fiddle binds the shim |
| Model download too large for the demo laptop | Choose a small Q4 model on Day 1; keep a copy offline |
| GVL release works but context races | Mutex per context before any multi-thread demo |
| Force-crash repro is flaky | Prefer a layout mismatch that reliably faults; if the mismatch only corrupts output, change the force mode to a by-value/pointer lie, which faults more reliably |
| CFP submitted with no numbers | Submit early with the repo evidence; update when M7 lands |

---

## 6. 30-minute talk outline

Total: 30:00. Leave 1–2 minutes of slack inside the last section rather than running over. Live demos are short and pre-started; compilation happens before the talk.

### 6.1 Section breakdown

**0:00–2:00 — Open with the stall, then the crash**  
One sentence of context: Ruby can host native inference, and this repository already tried. Play or run a 15-second demo: a ticker thread printing timestamps, then `generate` starts, timestamps freeze. Cut. Second artifact: the Signal 11 note from `ruby/FFI_APPROACH_NOTES.md`. Promise: by the end, the ticker keeps printing, and the crash has a name.

**2:00–5:00 — What this talk is not**  
Existing `llama.cpp` Ruby bindings. The Omikuji app’s current shape: BERT via the `onnxruntime` gem, Markov fortunes, Solid Queue so the web process stays responsive. Application queues are a valid design. They do not release the GVL inside a native decode. Agenda slide: Fiddle/ABI, GVL, streaming, lifetime, forensics, numbers.

**5:00–10:00 — Binding `llama.cpp` without lying about the ABI**  
Show `llama_decode(..., struct llama_batch batch)` and `llama_context_default_params` returning a struct by value. Show the boolean-packing comment in `llama_context_params`. Contrast with ONNX Runtime’s function-pointer table and the manual offsets in `onnx_runtime_manual.rb` (`index * 8`, “update these if you get segfaults”). Live: `probe_layout` output next to the shim’s size check. Diagram: Ruby → Fiddle → shim → `libllama`, with by-value structs confined to C.

**10:00–15:00 — GVL release during decode**  
Diagram of one token: prepare with GVL, `rb_thread_call_without_gvl`, sample, yield. Fiddle `need_gvl: false` vs ruby-ffi `blocking: true` vs a C extension that forgets to release. Live: ticker with GVL held (timestamps stall), then the same ticker with GVL released (timestamps continue). Mention the per-context mutex: releasing the GVL lets another Ruby thread enter the binding. Mention Puma’s own GVL comment in this repo.

**15:00–19:00 — Streaming without calling Ruby from the wrong thread**  
Design A loop on a slide. Why a Ruby block yield is safe only between native calls. Design B ring buffer. Design C `Fiddle::Closure`: safe reacquire rules, unsafe ggml worker. `abort_callback` as an atomic flag. Live: streamed tokens in a terminal while the ticker still prints. If the unsafe log demo is reliable on the conference machine, show it for 20 seconds; otherwise show the code and the rule.

**19:00–23:00 — Lifetime, `TypedData`, compaction**  
Model/context ownership. `kept_alive` in the ONNX manual binding as the Ruby-level ancestor of `RB_GC_GUARD`. `close` vs waiting for `dfree`. Why a `MemoryPointer` collected during `llama_decode` is a use-after-free. Compaction: native code holds C pointers, not moving `VALUE`s. Slide with the RSS loop: load, generate, close, RSS returns.

**23:00–27:00 — ABI crash forensics**  
Walk the ONNX notes: code-complete binding, Signal 11 on `OrtGetApiBase` / API struct, arm64 confirmed, suspected dylib conflict, switch to the packaged gem. Then the method: mapped library, header identity, layout probe, `lldb` backtrace. Live or screenshot: detect script refuses the mismatched `libllama`; force script faults; `image list` shows which file was loaded. Punch line: a binding can be “correct Ruby” and still jump through the wrong ABI.

**27:00–29:30 — Numbers and what to copy**  
Three-row table: tokens/sec vs `llama-cli`, ticker p99 hold vs release, RSS delta. What to copy into any native gem: pin + probe, nogvl around CPU work, no Ruby in native callbacks, `TypedData` + `close`, crash repro in CI as a detect test.

**29:30–30:00 — Close**  
The Omikuji prototype wanted local generation and hit a native-binding wall. The wall was Ruby runtime work: ABI, GVL, callbacks, lifetime. That work is reusable for any CPU-heavy C library, not only LLMs. Repository URL. Stop.

### 6.2 Key demos

| Demo | Duration | Prep |
| --- | --- | --- |
| Ticker freeze / unfreeze | 60–90 s total across two runs | Model preloaded; two terminals or one script with a flag |
| `probe_layout` vs gem boot check | 30 s | Binaries built |
| Streaming tokens + live ticker | 45 s | Same preload |
| ABI detect (clean error) | 30 s | Mismatched lib on `LD_LIBRARY_PATH` |
| ABI force crash under `lldb` | 45 s, or screenshot if the venue machine is hostile | Disposable process |

Have screenshots and saved terminal logs for every demo. Live native code fails in rooms with odd `DYLD_LIBRARY_PATH` settings.

### 6.3 Key diagrams

1. **Omikuji today:** browser → Rails → Solid Queue → BERT ONNX + Markov. Callout: manual FFI path abandoned after SIGSEGV.
2. **ABI stack:** Ruby binding layout vs shim layout vs `libllama` layout. Mismatch arrows.
3. **By-value `llama_batch`:** pointer passed where bytes were expected.
4. **GVL timeline:** two Ruby threads, decode nogvl, ticker running.
5. **Streaming designs A/B/C** with GVL held/released labels.
6. **Ownership graph:** Ruby Model → Ruby Context → native pointers; GC edges.
7. **Forensic flowchart:** crash → maps → version → `sizeof` → conclusion.

### 6.4 Backup plan if the live model fails

The GVL demo can use a shim function that busy-loops for 200 ms instead of `llama_decode`. The ABI demo can use the force-crash script without a GGUF. The talk remains a Ruby internals talk even if the model file is missing. Say that out loud if you switch; do not pretend the busy-loop is tokens/sec.

---

## 7. What you get beyond RubyKaigi

### 7.1 Skills that transfer

- Reading a C header as an ABI contract: calling convention, by-value structs, packing, deprecation.
- Choosing Fiddle, ruby-ffi, or a C extension from constraints rather than habit.
- Using `rb_thread_call_without_gvl` correctly, including unblock functions and the ban on Ruby API calls in the nogvl section.
- Designing callbacks that never enter Ruby from a foreign thread.
- Wrapping native resources in `TypedData` with deterministic `close`.
- Diagnosing SIGSEGV in a mixed Ruby/native process with maps, symbols, and layout probes.

Those skills apply to database drivers, compression libraries, video codecs, and any other native gem. `llama.cpp` is a demanding teacher because it is CPU-heavy, callback-rich, and ABI-unstable.

### 7.2 A reusable local inference gem for internal tooling

After the CFP build, the same gem can serve internal tools that want local generation without per-token API bills: offline classification helpers, log summarization on a laptop, or a future generative “voice” experiment next to the Omikuji Markov path. Keep that use generic. The gem’s public README should stay about the runtime contract: pinned native library, GVL policy, thread safety, and abort.

The Omikuji Rails app should keep using Solid Queue for long jobs even after a GVL-safe binding exists. GVL release keeps sibling threads alive; it does not make a multi-second generate cheap. Queueing and nogvl solve different problems, and the talk should leave the audience with both.

### 7.3 Talk and writing material for regional Ruby conferences

The 30-minute RubyKaigi cut is dense. The same artifacts support:

- A 45-minute regional talk with more live forensics.
- A blog post series: (1) the ONNX FFI segfault notes, re-diagnosed; (2) GVL release and the ticker benchmark; (3) streaming callback rules; (4) `TypedData` and RSS.
- A workshop that starts from `examples/fiddle_generate.rb` and ends with the layout probe.

Regional CFPs often accept work that RubyKaigi rejects as too applied. The internals core still carries those talks; the Omikuji story makes them easier to follow.

### 7.4 Evidence package checklist

Before the CFP update that includes results, confirm:

- [ ] This document is public in `docs/`
- [ ] ONNX FFI source and ABI notes remain unchanged and linkable
- [ ] Gem or prototype repo is public, with a pinned `llama.cpp` commit
- [ ] Detect repro exits cleanly on mismatch
- [ ] Benchmark script and machine description are published
- [ ] CFP text differentiates from existing wrappers in the first screen of the details field
- [ ] Speaker can attend Miyazaki in person, 14–16 April 2027

---

## 8. Appendix: public source map

| Path | Why the talk cites it |
| --- | --- |
| [`README.md`](../README.md) | Project vision; pointer to FFI notes |
| [`ruby/FFI_APPROACH_NOTES.md`](../ruby/FFI_APPROACH_NOTES.md) | Signal 11, ABI / dylib diagnosis, switch to the packaged gem |
| [`ruby/app/lib/onnx_runtime_manual.rb`](../ruby/app/lib/onnx_runtime_manual.rb) | Hand-written FFI, `OrtApi` layout, manual offsets, keep-alive buffers |
| [`ruby/app/lib/japanese_bert_tokenizer.rb`](../ruby/app/lib/japanese_bert_tokenizer.rb) | Ruby-side MeCab + WordPiece; contrast with `llama_tokenize` |
| [`ruby/app/lib/japanese_sentiment_analyzer.rb`](../ruby/app/lib/japanese_sentiment_analyzer.rb) | Post-crash path using the `onnxruntime` gem |
| [`ruby/app/Gemfile`](../ruby/app/Gemfile) | `ffi` retained beside the packaged runtime |
| [`ruby/app/test/test_onnx_runtime.rb`](../ruby/app/test/test_onnx_runtime.rb) | Smoke test for the packaged gem |
| [`omikuji_app/config/initializers/model_loader.rb`](../omikuji_app/config/initializers/model_loader.rb) | ONNX session load; worker-side eager load |
| [`omikuji_app/app/services/sentiment_analysis_service.rb`](../omikuji_app/app/services/sentiment_analysis_service.rb) | In-process BERT inference |
| [`omikuji_app/app/services/markov_service.rb`](../omikuji_app/app/services/markov_service.rb) | Current generative “voice” |
| [`omikuji_app/config/puma.rb`](../omikuji_app/config/puma.rb) | Operational GVL comment |
| [`omikuji_app/bin/jobs`](../omikuji_app/bin/jobs) | Model load moved off web boot |
| [`spec/architecture.md`](../spec/architecture.md) | Local inference monolith; Solid Queue |
| [`spec/roadmap.md`](../spec/roadmap.md) | GPT-2 ONNX still listed as future work |
| [RubyKaigi 2027 CFP](https://cfp.rubykaigi.org/events/2027/) | Deadline, in-person rule, early-submission advice |
| [`llama.h`](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) | By-value params, `llama_batch`, abort/progress callbacks, API deprecations |

External binding references for the differentiation paragraph: [`yoshoku/llama_cpp.rb`](https://github.com/yoshoku/llama_cpp.rb), [`docusealco/rllama`](https://github.com/docusealco/rllama).

---

*This write-up adds documentation only. It does not change application code, model files, or deployment configuration.*
