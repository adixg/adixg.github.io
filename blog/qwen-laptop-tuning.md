<!-- Editable source for blog/qwen-laptop-tuning.html. -->

# I got a 35B coding model to 50+ tokens/s on an 8 GB laptop GPU

<p class="dek">Measuring where the time actually went: expert formats, P- and E-cores, speculative drafts that help code but not prose, a GPU waiting on Windows, and a lot of ideas that didn't work.</p>
<p class="blog-meta">PROJECT LOG · LLM INFERENCE · LLAMA.CPP / MIXTURE OF EXPERTS / CPU OFFLOAD · 2026-12-10</p>

<nav class="blog-index" aria-label="Article index">
<h2>Index</h2>
<ol>
<li><a href="#constraint">The constraint: 8 GB of VRAM</a></li>
<li><a href="#measuring">How I measured</a></li>
<li><a href="#steps">The speed-up, step by step</a></li>
<li><a href="#reading">Prompt reading: fewer, bigger copies</a></li>
<li><a href="#formats">Expert formats: the CPU was unpacking, not waiting</a></li>
<li><a href="#patch">A small llama.cpp patch for P- and E-cores</a></li>
<li><a href="#ngram">Code edits: short n-gram drafts nearly doubled them</a></li>
<li><a href="#qwen4">The same recipe on Qwen4</a></li>
<li><a href="#windows-paging">The slowdown that was Windows, not the CPU</a></li>
<li><a href="#hot-experts">Hot experts on the GPU, and a bug in my own cache</a></li>
<li><a href="#handoff">The GPU was waiting at every handoff</a></li>
<li><a href="#setups">The five setups I actually use</a></li>
<li><a href="#ablation">Every change, measured together</a></li>
<li><a href="#dead-ends">What didn't work</a></li>
<li><a href="#lessons">What I actually run</a></li>
</ol>
</nav>

I wanted a local coding model I could actually use on my laptop, with Firefox still open. I started at about 11 tokens/s with Qwen3.6-35B-A3B in its first setup and ended at about 50 tokens/s of plain writing and around 80 tokens/s when the model edits code, with prompt reading around 1,300 tokens/s at a 64K context. The part I didn't expect was how often I was looking in the wrong place.

Where it ended up (Balanced power mode, Firefox open):

| Setup | Plain writing | Full-file code edit | Prompt reading | Context |
| --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B (MTP + n-gram drafts) | 50–53 tok/s | 70–78 tok/s | 1,230–1,330 tok/s | 64K |
| Qwen4-35B-A3B | 33–37 tok/s | 65–79 tok/s | 1,000–1,180 tok/s | 64K |
| Qwen4-35B-A3B, hot experts on the GPU | 30–37 tok/s | 97–117 tok/s | 900–1,120 tok/s | 64K |

Code-edit ranges in later tables differ by a few tokens/s.

The plain Qwen4 setup gets about 11% more on code edits from the handoff patch [described below](#handoff), and [the five setups](#setups) I use day to day are listed near the end.

<a id="constraint"></a>

## The constraint: 8 GB of VRAM

Qwen3.6-35B-A3B and Qwen4-35B-A3B are mixture-of-experts models: 35B parameters, but each token only uses 8 of 256 experts per layer (about 3B active). Even at 3 to 4 bits the whole model is far bigger than 8 GB. I keep attention, the shared experts and the output layer on the GPU, and let 35 of the 41 layers keep their experts in RAM (`--n-cpu-moe 35`).

RAM was the second constraint. I keep Firefox open all the time, so with Windows, the browser and the usual apps running, only 10–15 GB of the 24 GB was free before a model loaded, and the CPU experts alone need about 13 GB that can't be paged out. Every setting below had to fit in that budget with the browser open, and several ideas that work on 32 GB machines failed here for exactly that reason.

The cost is the back-and-forth: for each of those 35 layers, the GPU sends the hidden state to the CPU, the CPU runs the 8 chosen experts, and the result comes back. Most of the tuning below is about making that CPU half cheaper.

<a id="measuring"></a>

## How I measured

The laptop has an RTX 4060 with 8 GB of VRAM, an i7-13650HX (6 P-cores, 8 E-cores), and 24 GB of DDR5-4800.

Lenovo Legion laptops have three power modes, switched with Fn+Q: Quiet, Balanced (the default) and Performance. They set how much power the CPU and GPU may draw and how hard the fans run. Unless I say otherwise, the numbers here are in Balanced, the mode I actually use day to day. By the end, Performance mode barely changed the results ([why](#setups)). Run-to-run noise on a laptop was 5–30% depending on temperature, open apps and the power mode, so every change ran as control, candidate, control in the same session, with medians of at least six samples. I computed a bandwidth ceiling first (bytes read per token divided by memory bandwidth, about 75–84 tokens/s with two MTP drafts), and checked quality with KL divergence against the unmodified model plus a needle-in-a-haystack test.

Later I added a code-editing benchmark (rewrite a 234-line Python file with small changes, and edit one function), because speculative drafting moves code edits and plain writing in opposite directions.

<a id="steps"></a>

## The speed-up, step by step

<figure class="blog-figure"><img src="../assets/qwen36-speed-steps.svg?v=2" alt="Bar chart of Qwen3.6-35B-A3B writing speed after each change, from 11 tokens per second in the first setup to 54 with all changes, and 80 on code edits with n-gram drafting"><figcaption>Figure 1: Writing speed after each change on Qwen3.6-35B-A3B (RTX 4060 Laptop, 8 GB).</figcaption></figure>

The biggest jump in my first setup was moving from six threads to all 14 physical cores. Current llama.cpp defaults already use all 14 on this machine, so that particular gain isn't a speedup over the current defaults. I measured the changes against those defaults [below](#ablation). Prompt reading improved separately, through a different set of changes.

<a id="reading"></a>

## Prompt reading: fewer, bigger copies

Coding agents send long prompts: the conversation, the files they opened, tool output. At the start of the tuning, a 12K-token prompt took about 34 seconds to read before the first word came back. Now it takes about 9.

Writing and reading work differently. When the model writes, each token needs only 8 experts per layer, and the CPU computes them where they are. When it reads a prompt, llama.cpp processes hundreds of tokens at once. In my setup, it is faster to copy the CPU-side experts to the GPU and do the work there. Those copies go over PCIe at about 8 GB/s, and in my profile they took about half the reading time. llama.cpp copies the experts once per batch, so a bigger batch means fewer copies for the same prompt.

Raising the batch from llama.cpp's default of 512 tokens to 2,048 took reading from about 350 to about 900 tokens/s. A 3,072-token batch got it to about 1,200, but its working buffers only fit in 8 GB at 64K context after I switched the KV cache to 8 bits. The last step was the private-memory fix from [the Windows section](#windows-paging), which reduced page faults during the copies. The final setup reached about 1,300–1,400 tokens/s. The [ablation below](#ablation) shows a smaller gain from that last step in its measurements.

<figure class="blog-figure"><img src="../assets/qwen36-reading-steps.svg?v=2" alt="Bar chart of Qwen3.6-35B-A3B prompt-reading speed on a 12K-token prompt: about 350 tokens per second with the default 512-token batch, about 900 with a 2,048-token batch, about 1,200 with a 3,072-token batch and an 8-bit KV cache, and about 1,300 to 1,400 with the CPU experts in private memory"><figcaption>Figure 2: Prompt-reading speed after each change on Qwen3.6-35B-A3B. Bars come from separate sessions, each measured against its own control.</figcaption></figure>

Qwen4 followed the same path and reads at about 1,000–1,200 tokens/s with a 4,096-token batch. I also tried a patch that copied the next layer's experts while the GPU computed the current one. It gave +8% with free RAM but −7% with a browser open, so I dropped it.

<a id="formats"></a>

## Expert formats: the CPU was unpacking, not waiting

Writing kept speeding up all the way to 14 threads, which a memory-bound workload wouldn't do. The culprit was the format: Unsloth's smaller GGUFs store experts in `IQ` formats, which decode through lookup tables that are cheap on a GPU and slow on a CPU. Converting only the expert tensors to `Q3_K`/`Q4_K` with `llama-quantize --allow-requantize` and Unsloth's importance matrix gave about +20% on Qwen3.6 and +16% on Qwen4.

The quality cost was small: KL divergence 0.044–0.046 against the original file, 92.5–92.9% of next tokens unchanged, perplexity within 1%, and 6/6 on the needle test at 32K and 60K tokens. I uploaded both converted files to Hugging Face: [Qwen4](https://huggingface.co/nanashix74/Qwen4-35B-A3B-UD-IQ3_XXS-Kquant-experts-GGUF) and [Qwen3.6](https://huggingface.co/nanashix74/Qwen3.6-35B-A3B-UD-IQ4_XS-Kquant-experts-GGUF).

<a id="patch"></a>

## A small llama.cpp patch for P- and E-cores

With 14 threads on a CPU with 6 fast and 8 slow cores, every MoE layer ended with the fast threads waiting. When only one token is being generated, llama.cpp gives each thread a fixed slice of every expert's rows, so the E-core threads always finish last. I wrote a 60-line patch to `ggml_compute_forward_mul_mat_id` that puts all active experts' rows into one shared work queue for small batches, so whichever thread is free takes the next chunk. Each row is still computed by the same function, so the output is bit-identical.

It gave +8–15% writing speed on Qwen3.6 and +6–20% on Qwen4, but only after the expert conversion. With the original `IQ` formats it was 5% slower, because the extra coordination outweighed the per-row work.

<a id="ngram"></a>

## Code edits: short n-gram drafts nearly doubled them

A coding agent spends a lot of time re-typing code it has already read. N-gram drafting exploits that: it proposes the next tokens by copying from earlier in the prompt, and the model checks them in one pass. My first try failed because llama.cpp's defaults draft 48–64 tokens at once, and with experts in RAM every rejected long draft drags in dozens of experts for nothing. Capping drafts at 4–16 tokens fixed it:

```
--spec-type ngram-mod --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16
```

Measured in a separate session from the summary table above.

| Setup (64K context) | Plain writing | Full-file edit | One-function edit |
| --- | --- | --- | --- |
| Qwen3.6, MTP 2 drafts (before) | 45–58 tok/s | 52–60 tok/s | 52–60 tok/s |
| Qwen3.6, MTP 3 drafts + short n-gram | 49–51 tok/s | 73–83 tok/s | 66–81 tok/s |
| Qwen4, no drafting (before) | 29–36 tok/s | 31–38 tok/s | 34–37 tok/s |
| Qwen4, short n-gram | 34–36 tok/s | 69–77 tok/s | 58–64 tok/s |

On fresh text the n-gram drafter rarely finds anything to propose, so plain writing barely moves.

<a id="qwen4"></a>

## The same recipe on Qwen4

I tried the same steps on Qwen4-35B-A3B: expert conversion, the patch, a 3,072-token batch, and short n-gram drafts. That took it from about 28 to 34–36 tokens/s of plain writing and about 70 on code edits at 64K context. On my 30-task coding benchmark (3 attempts each, thinking on), it scored 88.9% against Qwen3.6's 90.0%, roughly the same on that benchmark, but it thinks about 60% less, so it finishes hard tasks about 2.3× sooner.

One thing didn't carry over: Qwen4's built-in MTP draft layer has its own full set of experts, so MTP drafting needs about 1.28 GB of extra VRAM at the large batch size. It only fits at 64K context with three more expert layers on the CPU and a 2,048-token batch, which makes writing after a long context about 15% faster and prompt reading about 20% slower. That became a separate setup for long answers rather than the default.

<a id="windows-paging"></a>

## The slowdown that was Windows, not the CPU

Profiling showed the GPU sitting idle about two thirds of each token, waiting for the CPU experts. One layer's expert work took about 690 microseconds inside the server, yet the same work on the same weights took about 250 in a standalone benchmark, roughly what the RAM allows. Using Nsight Systems traces, a standalone benchmark of one layer's expert work on the real weights, and Windows page-fault counters, I ruled out the kernels, thread count, synchronisation, CPU clocks and the power mode one by one. The cause was memory mapping: Windows kept trimming the model's pages from the server's working set and faulting them back in, 25,000 to 48,000 times a second. One flag, `--load-mode none`, copies the CPU experts into private memory instead. It improved prompt reading on both models, though the size of the gain varied between measurements.

<a id="hot-experts"></a>

## Hot experts on the GPU, and a bug in my own cache

llama.cpp can only put whole layers of experts on the GPU, but a few experts in every layer do most of the work. I recorded which experts Qwen4 used on coding prompts, kept the 1,334 busiest in a 1.9 GB GPU cache, and freed their copies in RAM so the setup still fits beside a browser. Full-file code edits went from 65–79 to 97–117 tokens/s, and plain writing stayed the same. It didn't help Qwen3.6, whose experts are bigger and whose drafting module already takes the spare VRAM.

On the same 30-task benchmark, the hot-expert build scored 78.9% with thinking off and 88.9% with thinking on, against 78.9% and 85.6% for the plain build. I saw no drop on this benchmark.

<figure class="blog-figure"><img src="../assets/qwen4-code-edit-steps.svg?v=2" alt="Bar chart of Qwen4 full-file code-edit speed: about 34 tokens per second for the stock file, about 72 with converted experts, the patch and n-gram drafts, and about 107 with hot experts on the GPU"><figcaption>Figure 3: Full-file code-edit speed on Qwen4-35B-A3B after each change.</figcaption></figure>

Coding agents also switch between conversations: a side request for a title or a helper task pushes the main conversation out of the GPU, and coming back meant re-reading it, about 10 seconds per 10,000 tokens. llama.cpp's answer, a prompt cache in RAM, crashed the server on 24 GB. Two server slots sharing one KV pool fixed it instead: returning now takes 0.4 seconds, for 350 MB of extra VRAM. Qwen3.6 got the same treatment (8.4 seconds down to 0.4) at the cost of one more expert layer on the CPU.

My benchmark passed. Then I turned on the settings I actually use. With two slots or n-gram drafting, several tokens go through the cache at once. When one of them needed an expert that wasn't cached and no spare slot was left, the cache quietly swapped it in and evicted a cached expert, whose copy in RAM I had already freed. Greedy answers changed in 2 of 6 test prompts. The coding benchmark had missed it because it ran with one slot and no drafting. I fixed it by copying an evicted expert back to RAM before reusing its GPU slot. All six answers matched at the same speed.

<a id="handoff"></a>

## The GPU was waiting at every handoff

Even with private memory, the GPU sat idle for part of every token. I thought CUDA graph launches on Windows were costing me about 190 microseconds each. Turns out I was benchmarking the profiler. When I switched Nsight from node-level to graph-level tracing, about two thirds of that time disappeared. The real cost was about 165 microseconds of GPU idle at each of the ~37 places per token where work passes between the GPU and the CPU experts: two small downloads with syncs, the upload of the result, then the launch, all one after another, about 7 ms per token.

A third patch queues the next GPU step behind a tiny "gate" kernel while the CPU experts are still running, and opens the gate with a single 4-byte write when they finish. Full-file code edits got 11% faster on Qwen4 in 4 of 4 runs, with bit-identical answers. It deadlocks against MTP drafting and against the hot-expert cache when both slots are busy, so only the plain Qwen4 setup uses it.

What's left of a token is mostly hardware: about 13 ms of GPU work and 10 ms of CPU experts running close to the RAM's bandwidth. The last ~2 ms is Qwen4 reading rows of an 11 GB n-gram table from the SSD at the start of each token when they aren't cached, which only more free RAM would fix.

<a id="setups"></a>

## The five setups I actually use

Each setup is one command that starts llama-server with its settings (thinking on by default). Only one runs at a time, since each uses nearly all 8 GB of VRAM. Speeds are in Balanced mode with Firefox open and move about ±15% between sessions.

| Command | Model | What it does | Writing / full-file edit / prompt reading (tok/s) | Best for |
| --- | --- | --- | --- | --- |
| `start-qwen` | Qwen3.6-35B-A3B | experts of 36 layers on the CPU, MTP (3 drafts) plus n-gram drafts, two slots | ~50 / 70–80 / ~1,300 | fastest writing and prompt reading |
| `start-qwen-vision` | Qwen3.6-35B-A3B | the same, plus the vision encoder on the CPU, images capped at 512 tokens (+0.9 GB RAM) | same, 11–16 s per screenshot | pasting screenshots and error dialogs |
| `start-qwen4` | Qwen4-35B-A3B | experts of 37 layers on the CPU, n-gram drafts, batch 4096, two slots, the handoff patch | ~33 / 65–80 / ~1,100 | agent work with long prompts, the all-rounder |
| `start-qwen4-hot` | Qwen4-35B-A3B | all experts in RAM plus a 1.9 GB GPU cache of the 1,334 most used experts, n-gram drafts, two slots | ~33 / 95–115 / ~1,000 | editing code |
| `start-qwen4-fast` | Qwen4-35B-A3B | experts of 38 layers on the CPU, MTP (2 drafts) plus n-gram drafts, batch 2048, two slots | ~38 / ~60 / ~850 | long written answers |

On my coding benchmark the two models are about even (90% and 89% with thinking on), but Qwen4 thinks about 60% less, so hard tasks finish about twice as fast. Qwen3.6 writes faster and is the one set up for images. All five use a 64K context.

With Firefox open, `start-qwen` peaks at about 15 GB of RAM in use (24 GB committed, counting the parts of the model file that stay on disk) and 7.4 GB of VRAM. Performance mode no longer changes these numbers much: `start-qwen` wrote at 50 tokens/s and `start-qwen4-hot` edited at 84–119 in both modes. Before the private-memory fix, Performance mode was 15–20% faster, because Windows' paging was CPU work; now the CPU experts run at the speed of the RAM, which the power mode doesn't change.

<a id="ablation"></a>

## Every change, measured together

I also re-ran the changes against current llama.cpp defaults. Each step was measured twice, once in forward order and once in reverse; the bars show the mean. These runs are a separate comparison from the earlier results, and two measurements per step are useful for a comparison but don't capture all the variation a laptop can have.

On Qwen3.6, writing went from 26.4 to 50.8 tokens/s, full-file edits from 26.6 to 74.5, and reading a 12K-token prompt from 376 to 1,287. Using all 14 cores barely changed the result here: the current default already uses them.

<figure class="blog-figure"><img src="../assets/qwen36-ablation.svg?v=2" alt="Qwen3.6 benchmark across nine cumulative steps. Writing rises from 26.4 to 50.8 tokens per second, full-file edits from 26.6 to 74.5, and prompt reading from 376 to 1,287."><figcaption>Figure 4: Qwen3.6 writing, full-file edits, and 12K prompt reading against current defaults.</figcaption></figure>

For Qwen4 writing, I used llama-bench with five repetitions per step. Private memory comes first because memory-mapped runs varied by up to 35%; the final writing result was 39.9 tokens/s against 27.5 at the starting setup.

<figure class="blog-figure"><img src="../assets/qwen4-ablation-writing.svg?v=2" alt="Qwen4 writing benchmark across six cumulative steps, from 27.5 to 39.9 tokens per second."><figcaption>Figure 5: Qwen4 writing speed against current defaults, measured with llama-bench.</figcaption></figure>

For Qwen4 code edits, the handoff setup reached 62.1 tokens/s, and the alternative hot-expert setup reached 80.4, against 27.7 at the start. Prompt reading reached 1,104 tokens/s after the private-memory step, before the later changes; the two final alternatives measured 927 and 866. Reading dipped in one of the two runs at each of the drafting and handoff steps, so I wouldn't draw a firm conclusion about those dips.

<figure class="blog-figure"><img src="../assets/qwen4-ablation-edits-reading.svg?v=2" alt="Qwen4 code-edit and 12K prompt-reading benchmarks across tuning steps. Code edits rise from 27.7 to 62.1 tokens per second with the handoff patch or 80.4 with hot experts. Prompt reading reaches 1,104 before the later steps; the two alternatives measure 927 and 866."><figcaption>Figure 6: Qwen4 code edits and prompt reading. The last two rows are alternative setups.</figcaption></figure>

<a id="dead-ends"></a>

## What didn't work

- **llama.cpp's MoE expert cache in its default, self-updating mode** (`--moe-cache-mib`, 256 MB to 2.5 GB): no gain at any size, and prompt reading got 10–20% slower, because it kept swapping experts in and out. Filling it once from a usage profile and freezing it is what worked (above).
- **"All experts in RAM plus a 2.5 GB GPU cache"**, a popular recipe for 8 GB cards: about half the speed of a plain layer split with 3-bit experts.
- **Higher process priority, MTP draft confidence thresholds, one-token MTP drafts:** no gain or slower.
- **Locking the most-used experts in RAM** (`VirtualLock`, 4–8 GB): halved the disk reads but gave only 5–10%. The real fix was the private-memory flag above.
- **2-bit experts:** about 45 tokens/s of writing, but KL divergence 0.177 and perplexity +6% after converting them to `Q2_K`. Not worth it for coding.
- **PolyStrata**, a llama.cpp alternative that wrote 20–30% faster in my first test: the whole edge was Qwen4's built-in drafting on short code prompts. On prose and after long prompts it ran at about half llama.cpp's speed.
- **The Strata engine**, which beats llama.cpp by 2× on 12–16 GB cards in community reports: it needs about 16 GB of free RAM for its expert arena, so on 24 GB it fell back to reading experts from disk at 9–11 tokens/s.
- **Using 7 of Qwen4's 8 experts per token:** about 15% faster and a KL divergence of only 0.033, but the coding benchmark fell from 79% / 89% to 71% / 77%.
- **Low reasoning effort on Qwen4:** 83% vs 89% on the coding benchmark, for only 18% less time.
- **Hot experts plus MTP drafting:** at 64K nothing fits, and at 32K the cache shrinks to 700 MB and loses to both alternatives.
- **A different 3-bit Qwen4 file**, IST Austria's DAS Lab GGUF made with their GSQ-RCO method, which claims no loss against the full-precision model: about the same on my coding benchmark (82% / 91% against 79% / 89% for my file, within noise on 30 tasks), but full-file edits ran at about 40 tokens/s instead of 63–68, because all its experts are `IQ` formats.
- **Reading Qwen4's n-gram table later in each token:** the gap between tokens is about 2 ms, mostly cold rows of an 11 GB table read from the SSD. Hiding that wait added a handoff and made it 6% slower overall.

<a id="lessons"></a>

## What I actually run

I use plain Qwen4 (`start-qwen4`) for agent work, switch to the hot-expert build (`start-qwen4-hot`) for code edits, and keep Qwen3.6 around for screenshots (`start-qwen-vision`). Firefox is still open.

The converted models are on Hugging Face:

- [Qwen4-35B-A3B, K-quant experts](https://huggingface.co/nanashix74/Qwen4-35B-A3B-UD-IQ3_XXS-Kquant-experts-GGUF)
- [Qwen3.6-35B-A3B, K-quant experts](https://huggingface.co/nanashix74/Qwen3.6-35B-A3B-UD-IQ4_XS-Kquant-experts-GGUF)
