# Learning to Stop

[Eight-page paper](Learning_to_Stop.pdf) · [Figure 1](Figure_1.pdf) · [Poster](Learning_to_Stop_Poster.pdf) · [Original submission](../report/main.pdf)

This directory contains the post-submission extension. The original course report remains in report/.

## Two ways to learn when to answer

![Shared rollouts, PADT and CF-DPO, activation swaps and gated readout](Figure_1.png)

Qwen3-1.7B can reach the correct answer and keep thinking until timeout. Training only on the ending can cause the opposite failure. We probe three checkpoints and use verified drafts to train two separate LoRA adapters.

- **PADT** matches earlier next-token distributions to the frozen model and fits a verified ending.
- **CF-DPO** ranks two continuations of the same prefix. It rewards continuing after an early failure and stopping at the first verified success.

On 100 MATH questions at 2,048 tokens, autonomous strict accuracy averaged 57.3% for PADT and 55.3% for CF-DPO across three training seeds. Direct answering remained stronger on this split. The post-submission experiments trace the failed adapter's internal effect and explore answer readout separately from the decision to submit.

## Gated Writer

The blue path is the existing Qwen3-1.7B solver. Our writer gates the rank-16 LoRA residual in all seven attention and MLP projections per block. We train and read with the same boundary. For a first suffix target at position 6, we reuse the base cache through position 4 and replay position 5 with LoRA on. A caller supplies this boundary. The separate decision experiment uses fixed-cue drafts.

On 30 open development prefixes at token 1,024, adding a gate to the old adapter gave 25 completions and 17 correct answers. Training with the gate restored 30 completions and 20 correct answers, matching the always-on adapter while keeping earlier states unchanged. See [the gate](isolated.py) and [training and cached generation](pilot.py).

## Can a model close its reasoning before it knows the answer?

Qwen3-1.7B wrote 202, reconsidered, and timed out. Training on correct endings alone produced the opposite failure. We reuse that adapter as an activation donor, keeping the input tokens identical across two forward passes.

- **Where does the signal travel?** On a fixed opening ending in Okay plus a newline, swapping the MLP 14 output triggered 34 immediate closes on Hard-100. Restoring the base MLP 16 output left three. The direction reversed on a longer prefix. See [paired counts](path_control.json).
- **What does a close measure?** The next token ranks the thinking delimiter first. A complete answer and a correct answer require separate checks.
- **Which drafts need more work?** At token 1,024, continuing repaired six drafts and lost five on 30 open development traces. The gated writer and the policy that reads a fixed-cue draft are separate experiments.

## Reading and rebuilding

The PDFs are ready to read. In this directory, run `tectonic Learning_to_Stop.tex` to compile the article. The included Figure_1.pdf is sufficient. To regenerate the figure and poster, install ReportLab and pypdf. The default macOS fonts directory is /System/Library/Fonts. On other systems, point FIG_FONT_DIR to a directory containing Helvetica.ttc and a Supplemental subdirectory with Times New Roman.ttf and Times New Roman Italic.ttf. The figure and poster use the supplied Qwen logo and [aggregate measurements](fig1_data.json).

~~~sh
python fig1.py
tectonic Learning_to_Stop.tex
tectonic poster_math.tex
python poster.py
~~~

## Running the experiments

Run the commands below from the repository root with PyTorch, Transformers, PEFT, NumPy and Math-Verify. The hook test uses a tiny random Qwen3 and requires no weights or dataset.

~~~sh
python extension/test_hooks.py
~~~

The remaining commands require local inputs. GPU inference uses a CUDA device with BF16 support. Supply Qwen3-1.7B under models/Qwen3-1.7B and the suffix adapter at runs/padt-a100-135400/suffix3-fit/adapter. With those two checkpoints, try one question without benchmark data.

~~~sh
python extension/intervene.py 'What is 17 times 12?' --layer 16 --component mlp
~~~

For the full study, adapt the local paths in pilot.py (traces, train and main) and grade.py (golds) to your own tokenized rollouts, candidate prompts, verified training data, PADT adapter and references. The scripts check split sizes and training data integrity. Raw traces, benchmark records, model weights and adapters are excluded. Use fresh output directories for generation.

~~~sh
python extension/circuit.py extension/results/circuit
python extension/boundary.py extension/results/boundary
python extension/upstream.py extension/results/upstream
python extension/path_control.py extension/results/path
python extension/check_path.py

python extension/pilot.py runs/reader
python extension/grade.py runs/reader
python extension/branches.py runs/actions
python extension/branch_grade.py runs/actions
python extension/control.py runs/actions
python extension/repair.py runs/actions runs/revised
python extension/branch_grade.py runs/revised
python extension/control.py runs/revised
~~~
